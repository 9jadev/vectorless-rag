"""Reasoning-based Tree Retriever for Vectorless RAG.

Given a user question and the compact hierarchical tree index, the LLM reasons
about *where* in the textbook the answer lives, selects the relevant node IDs,
and fetches the exact PDF pages for those nodes. Optionally runs a second hop
if the initial retrieved pages are not sufficient.

This is the "R" in RAG. Normal RAG finds text by comparing embeddings; here the
LLM picks sections from a table of contents, like a person would.

Start at retrieve_from_library(): it picks the book(s), then calls retrieve() to
pick sections inside each one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from openai import OpenAI

from src.config import Settings, call_structured_llm, get_llm_client
from src.models import BookChoice, DocumentIndex, SufficiencyCheck, TreeNode, TreeSearchResult
from src.pdf_utils import extract_page_range, load_pdf

# Before hop 1: choose which books to open.
LIBRARIAN_SYSTEM_PROMPT = """You are a librarian choosing which textbooks can answer a user's question.
You will receive a list of books, each with an [id], a description and its chapter titles.

Rules:
1. Pick the single best book. Pick 2 only if the question really needs both (e.g. it compares or combines subjects).
2. Copy the ids exactly as written inside the square brackets, without the brackets.
3. If no book covers the question, return an empty list.
"""

# Hop 1 instructions: pick the sections most likely to hold the answer.
NAVIGATOR_SYSTEM_PROMPT = """You are a precise reasoning-based document retriever (PageIndex-style Vectorless RAG).
You will receive a user question and the hierarchical Table of Contents tree of a textbook.

Your job:
1. Think step-by-step about which chapter(s) and subsection(s) are most likely to contain the answer.
2. Select 1 to 4 node_ids from the tree.
   - Prefer specific leaf subsections (e.g. '02.01') when the question is targeted.
   - Select a parent chapter (e.g. '02') only if the question spans the whole chapter or has no matching subsection.
   - If the user asks for exercise answers, also consider the 'Answers' section!
3. Return ONLY valid node_ids that appear in the provided tree.
"""

# Hop 2 instructions: decide whether the loaded pages are enough.
SUFFICIENCY_SYSTEM_PROMPT = """You are checking whether retrieved textbook excerpts are sufficient to answer a user's question.
If the excerpts already contain enough information to answer accurately, set is_sufficient=True and additional_node_ids=[].
If key definitions, worked examples, formulas, or answers are missing and likely live in another section of the tree,
set is_sufficient=False and pick 1 to 2 additional node_ids from the tree that have NOT been fetched yet.
"""


@dataclass
class RetrievedSection:
    """One section the LLM picked: its map entry (node) plus the page text (text)."""
    node: TreeNode
    text: str
    last_page_read: int  # earlier than node.end_pdf_page if the section was cut short


@dataclass
class RetrievalTrace:
    """Everything that happened while searching ONE book for one question.

    `thinking` is the LLM's reason for its picks, `sections` holds the page text, and
    `extra_nodes` lists anything added by the second hop.
    """
    book: DocumentIndex
    thinking: str
    selected_nodes: list[TreeNode]
    sections: list[RetrievedSection]
    hops: int = 1
    sufficiency_note: str = ""
    extra_nodes: list[TreeNode] = field(default_factory=list)

    @property
    def combined_context(self) -> str:
        """Join all loaded sections into one text block to send to the LLM."""
        blocks: list[str] = []
        for sec in self.sections:
            blocks.append(
                f"=== BOOK_ID: {self.book.book_id} | BOOK: {self.book.doc_title} | SECTION [{sec.node.node_id}] {sec.node.title} "
                f"(PDF pp. {sec.node.start_pdf_page}-{sec.last_page_read}) ===\n"
                f"{sec.text}"
            )
        return "\n\n".join(blocks)


@dataclass
class LibraryTrace:
    """The full story of one question: which books were picked, then one trace per book.

    generator.py uses it to write the answer; main.py and app.py use it to show the steps.
    """
    query: str
    book_thinking: str
    book_traces: list[RetrievalTrace]

    @property
    def combined_context(self) -> str:
        """The page text from every book, joined together for the LLM."""
        return "\n\n".join(t.combined_context for t in self.book_traces if t.sections)


def _fetch_nodes_text(
    doc_index: DocumentIndex,
    node_ids: list[str],
    max_pages_per_node: int = 8,
) -> tuple[list[TreeNode], list[RetrievedSection]]:
    """Read the PDF pages for the given node IDs.

    Skips repeated IDs and IDs that are not in the index (LLM mistakes).
    Only the first max_pages_per_node pages of each section are read.
    """
    reader = load_pdf(Path(doc_index.pdf_path))
    nodes: list[TreeNode] = []
    sections: list[RetrievedSection] = []
    seen: set[str] = set()

    for nid in node_ids:
        if nid in seen:
            continue
        node = doc_index.find_node(nid)
        if node is None:
            continue
        seen.add(nid)
        text = extract_page_range(
            reader,
            start_pdf_page=node.start_pdf_page,
            end_pdf_page=node.end_pdf_page,
            page_offset=doc_index.page_offset,
            max_pages=max_pages_per_node,
        )
        nodes.append(node)
        last_page = min(node.end_pdf_page, node.start_pdf_page + max_pages_per_node - 1)
        sections.append(RetrievedSection(node=node, text=text, last_page_read=last_page))

    return nodes, sections


def retrieve(
    query: str,
    doc_index: DocumentIndex,
    settings: Settings,
    client: OpenAI,
    enable_second_hop: bool = True,
    max_pages_per_node: int = 8,
) -> RetrievalTrace:
    """Search ONE book: let the LLM pick sections from its map, then load their pages."""
    outline_text = doc_index.to_compact_outline()

    # Hop 1: Tree Navigation. The LLM sees only the outline, not the book's text.
    search_result = call_structured_llm(
        client=client,
        model=settings.llm_model,
        system_prompt=NAVIGATOR_SYSTEM_PROMPT,
        user_prompt=f"DOCUMENT TREE:\n{outline_text}\n\nUSER QUESTION:\n{query}",
        response_model=TreeSearchResult,
        temperature=0.0,
    )

    # Now read the real pages for the sections it picked.
    selected_nodes, sections = _fetch_nodes_text(
        doc_index,
        search_result.selected_node_ids,
        max_pages_per_node=max_pages_per_node,
    )

    trace = RetrievalTrace(
        book=doc_index,
        thinking=search_result.thinking,
        selected_nodes=selected_nodes,
        sections=sections,
        hops=1,
    )

    # Optional Hop 2: Self-check sufficiency & expand if needed.
    # The check sees only the first 18,000 characters. It runs at most once.
    if enable_second_hop and sections:
        already_fetched = [n.node_id for n in selected_nodes]
        check = call_structured_llm(
            client=client,
            model=settings.llm_model,
            system_prompt=SUFFICIENCY_SYSTEM_PROMPT,
            user_prompt=(
                f"USER QUESTION:\n{query}\n\n"
                f"ALREADY FETCHED NODE IDS: {already_fetched}\n\n"
                f"RETRIEVED EXCERPTS:\n{trace.combined_context[:18000]}\n\n"
                f"DOCUMENT TREE:\n{outline_text}"
            ),
            response_model=SufficiencyCheck,
            temperature=0.0,
        )
        trace.sufficiency_note = check.reason
        new_ids = [nid for nid in check.additional_node_ids if nid not in already_fetched]
        if not check.is_sufficient and new_ids:
            extra_nodes, extra_sections = _fetch_nodes_text(
                doc_index, new_ids, max_pages_per_node=max_pages_per_node
            )
            trace.extra_nodes = extra_nodes
            trace.sections.extend(extra_sections)
            trace.hops = 2

    return trace


def choose_books(
    query: str,
    library: list[DocumentIndex],
    settings: Settings,
    client: OpenAI,
) -> tuple[str, list[DocumentIndex]]:
    """Ask the LLM which book(s) to open. Returns its reasoning and the books."""
    if len(library) == 1:
        return "Only one book in the library, so no choice was needed.", library

    shelf = "\n\n".join(book.to_library_entry() for book in library)
    choice = call_structured_llm(
        client=client,
        model=settings.llm_model,
        system_prompt=LIBRARIAN_SYSTEM_PROMPT,
        user_prompt=f"BOOKS:\n{shelf}\n\nUSER QUESTION:\n{query}",
        response_model=BookChoice,
        temperature=0.0,
    )
    # Looping over the library drops repeated or made-up ids. [:2] caps the cost.
    chosen = [book for book in library if book.book_id in choice.selected_book_ids][:2]
    return choice.thinking, chosen


def retrieve_from_library(
    query: str,
    library: list[DocumentIndex],
    settings: Settings,
    enable_second_hop: bool = True,
) -> LibraryTrace:
    """Search the whole library: pick the book(s), then search inside each one."""
    client = get_llm_client(settings)
    thinking, books = choose_books(query, library, settings, client)
    traces = [
        retrieve(query, book, settings, client, enable_second_hop=enable_second_hop)
        for book in books
    ]
    return LibraryTrace(query=query, book_thinking=thinking, book_traces=traces)
