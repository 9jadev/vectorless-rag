"""Pydantic models for the Vectorless RAG tree index and retrieval results.

These classes describe the SHAPE of the data; they do almost no work themselves.

    The saved map:            DocumentIndex -> contains many TreeNode
    LLM reply when indexing:  ParsedTOC -> ParsedChapter -> ParsedSubSection
    LLM replies per question: BookChoice, TreeSearchResult, SufficiencyCheck
"""

# CAREFUL: for the LLM reply classes, docstrings and Field descriptions are sent to
# the LLM as part of the prompt. Use "#" comments for notes meant only for humans.

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field


# One entry on the map: a chapter or a subsection, and the pages it covers.
# It holds no page text. A chapter keeps its subsections in `children`.
class TreeNode(BaseModel):
    """A single node in the hierarchical document index (chapter, section, etc.)."""

    node_id: str = Field(description="Unique hierarchical ID, e.g. '01' or '01.02'")
    title: str = Field(description="Title of the chapter or section")
    start_pdf_page: int = Field(description="1-based start page in the PDF file")
    end_pdf_page: int = Field(description="1-based inclusive end page in the PDF file")
    book_start_page: int | None = Field(
        default=None, description="Printed book start page number, if applicable"
    )
    summary: str = Field(
        default="", description="Short description of what this section covers"
    )
    children: list[TreeNode] = Field(default_factory=list)


# The whole map of ONE book, saved to index/<pdf name>.json. A library is a list of these.
# page_offset exists because printed page 1 is not the first page of the PDF file.
# In the maths book the offset is 14, so printed page 15 is PDF page 29.
class DocumentIndex(BaseModel):
    """Root container saved as JSON for PageIndex-style vectorless retrieval."""

    doc_title: str
    pdf_path: str
    total_pages: int
    page_offset: int = Field(
        description="Offset such that pdf_page = book_page + page_offset"
    )
    summary: str = Field(default="", description="What the whole book covers")
    nodes: list[TreeNode]

    @property
    def book_id(self) -> str:
        """Short unique name for this book: its PDF file name without '.pdf'."""
        return Path(self.pdf_path).stem

    def to_library_entry(self) -> str:
        """Describe the book in a few lines: title, summary and chapter titles only.

        The LLM reads one of these per book when choosing which book to open.
        """
        chapters = "; ".join(node.title for node in self.nodes)
        return f"[{self.book_id}] {self.doc_title}\n  About: {self.summary}\n  Chapters: {chapters}"

    def find_node(self, node_id: str) -> TreeNode | None:
        """Recursively look up a node by its node_id."""
        def _search(items: list[TreeNode]) -> TreeNode | None:
            for item in items:
                if item.node_id == node_id:
                    return item
                found = _search(item.children)
                if found:
                    return found
            return None

        return _search(self.nodes)

    def to_compact_outline(self) -> str:
        """Render a compact text representation of the tree for LLM navigation.

        This text is what the LLM reads to decide where to look.
        """
        lines: list[str] = [f"Document: {self.doc_title} ({self.total_pages} PDF pages)"]

        def _render(items: list[TreeNode], depth: int = 0) -> None:
            indent = "  " * depth
            for node in items:
                page_info = f"PDF p.{node.start_pdf_page}-{node.end_pdf_page}"
                if node.book_start_page is not None:
                    page_info += f", Book p.{node.book_start_page}"
                summary_part = f" — {node.summary}" if node.summary else ""
                lines.append(
                    f"{indent}- [{node.node_id}] {node.title} ({page_info}){summary_part}"
                )
                if node.children:
                    _render(node.children, depth + 1)

        _render(self.nodes)
        return "\n".join(lines)


# --- Structured Output schemas for OpenAI calls ---


# One subsection as the LLM read it from the Table of Contents.
# It only knows the printed start page; indexer.py works out the PDF page range.
class ParsedSubSection(BaseModel):
    title: str
    book_start_page: int
    summary: str = Field(
        default="",
        description="Very brief 5-12 word description of the topic if helpful",
    )


# One chapter as the LLM read it, with its subsections inside.
class ParsedChapter(BaseModel):
    title: str
    book_start_page: int
    summary: str = Field(
        default="",
        description="1-sentence summary of the chapter based on its title/subtopics",
    )
    subsections: list[ParsedSubSection] = Field(default_factory=list)


# The LLM's full reading of the Table of Contents.
# Temporary: indexer.py converts it into a DocumentIndex.
class ParsedTOC(BaseModel):
    doc_title: str = Field(description="Title of the book from its cover, including subject and level")
    doc_summary: str = Field(
        default="", description="1-2 sentences on the subject, level and topics of the book"
    )
    chapters: list[ParsedChapter]


# Book-picking reply: "these are the books I would take off the shelf, and why".
class BookChoice(BaseModel):
    """Structured output returned by the LLM librarian."""

    thinking: str = Field(description="Short reasoning for which books can answer the question.")
    selected_book_ids: list[str] = Field(
        description="1 or 2 book ids copied exactly from the list, or an empty list if no book fits."
    )


# Hop 1 reply: "these are the sections I would open, and why".
class TreeSearchResult(BaseModel):
    """Structured output returned by the LLM tree navigator."""

    thinking: str = Field(
        description="Step-by-step reasoning explaining which chapters/sections are most likely to answer the query."
    )
    selected_node_ids: list[str] = Field(
        description="1 to 4 most relevant node_ids from the tree (prefer leaf subsections when specific, or parent chapters when broad)."
    )


# Hop 2 reply: "are these pages enough? If not, open these sections too".
class SufficiencyCheck(BaseModel):
    """Optional check to decide whether retrieved context is sufficient or needs another hop."""

    is_sufficient: bool
    reason: str
    additional_node_ids: list[str] = Field(
        default_factory=list,
        description="Additional node_ids to fetch if context is insufficient (empty if sufficient).",
    )
