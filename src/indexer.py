"""Hierarchical Tree Indexer (PageIndex-style) for Vectorless RAG.

Instead of splitting the PDF into fixed-size chunks and embedding them into a
vector database, we build a structured JSON tree representing the document's
Table of Contents (chapters -> subsections) with exact PDF page ranges.

This is Phase 1. build_library loops over every PDF in the data folder and calls
build_tree_index for each one. The functions above them are helpers.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from pathlib import Path

from openai import OpenAI
from pypdf import PdfReader

from src.config import Settings, call_structured_llm, get_llm_client
from src.models import DocumentIndex, ParsedTOC, TreeNode
from src.pdf_utils import (
    detect_toc_pages,
    extract_outline_entries,
    extract_page_text,
    load_pdf,
    offset_from_bookmark,
    offset_from_printed_numbers,
)

# Instructions for the LLM when it reads the Table of Contents pages.
TOC_SYSTEM_PROMPT = """You are a document structure parser building a PageIndex-style hierarchical tree index.
Given the raw text of a textbook's front pages and Table of Contents pages, extract ALL chapters/major sections
and ALL their nested subsections with their printed book start page numbers.

Rules:
1. Preserve the exact chapter/section order as printed.
2. Include front/back sections that have arabic book page numbers (e.g., Preparatory chapter,
   Revision exercises, Tables and formulae, Four-figure tables, Answers, Index).
3. Skip Roman-numeral prelims (like Preface iii, Curriculum matching chart viii) unless they have arabic page numbers.
4. For every chapter, write a concise 1-sentence summary describing what it covers.
5. For every subsection, keep the title clean and accurate, and include a brief summary only if the title alone is vague.
6. Double-check every page number against the source text. Do not invent page numbers.
7. If chapters are grouped under parts, units or themes (e.g. "Theme 1"), do NOT output the group itself.
   Output its chapters as the top-level items.
8. Take doc_title from the cover text (subject and level included). Never use "Table of Contents" as the title.
"""


def _build_nodes_from_parsed_toc(
    parsed: ParsedTOC,
    total_pages: int,
    page_offset: int,
) -> list[TreeNode]:
    """Convert parsed TOC chapters/subsections into TreeNodes with start/end PDF pages.

    A contents page only says where a section STARTS, so its end is worked out
    from where the next section starts. The max/min calls keep pages in range.
    """
    chapters = parsed.chapters
    nodes: list[TreeNode] = []

    for idx, ch in enumerate(chapters):
        ch_id = f"{idx + 1:02d}"
        ch_start_pdf = max(1, min(total_pages, ch.book_start_page + page_offset))

        if idx + 1 < len(chapters):
            next_start_pdf = chapters[idx + 1].book_start_page + page_offset
            ch_end_pdf = max(ch_start_pdf, min(total_pages, next_start_pdf - 1))
        else:
            ch_end_pdf = total_pages

        child_nodes: list[TreeNode] = []
        subs = ch.subsections
        for s_idx, sub in enumerate(subs):
            sub_id = f"{ch_id}.{s_idx + 1:02d}"
            sub_start_pdf = max(ch_start_pdf, min(ch_end_pdf, sub.book_start_page + page_offset))
            if s_idx + 1 < len(subs):
                next_sub_pdf = subs[s_idx + 1].book_start_page + page_offset
                # Allow overlap on the boundary page if two subsections share a page
                sub_end_pdf = max(sub_start_pdf, min(ch_end_pdf, next_sub_pdf))
            else:
                sub_end_pdf = ch_end_pdf

            child_nodes.append(
                TreeNode(
                    node_id=sub_id,
                    title=sub.title.strip(),
                    start_pdf_page=sub_start_pdf,
                    end_pdf_page=sub_end_pdf,
                    book_start_page=sub.book_start_page,
                    summary=sub.summary.strip(),
                )
            )

        nodes.append(
            TreeNode(
                node_id=ch_id,
                title=ch.title.strip(),
                start_pdf_page=ch_start_pdf,
                end_pdf_page=ch_end_pdf,
                book_start_page=ch.book_start_page,
                summary=ch.summary.strip(),
                children=child_nodes,
            )
        )

    return nodes


def _build_nodes_from_outline_only(
    outline_entries: list[dict],
    total_pages: int,
) -> list[TreeNode]:
    """Fallback builder if no printed TOC is found: uses PDF outline bookmarks."""
    nodes: list[TreeNode] = []
    for idx, entry in enumerate(outline_entries):
        start_p = entry["pdf_page"]
        end_p = (
            max(start_p, outline_entries[idx + 1]["pdf_page"] - 1)
            if idx + 1 < len(outline_entries)
            else total_pages
        )
        nodes.append(
            TreeNode(
                node_id=f"{idx + 1:02d}",
                title=entry["title"],
                start_pdf_page=start_p,
                end_pdf_page=end_p,
            )
        )
    return nodes


def _find_page_offset(reader: PdfReader, outline_entries: list[dict], parsed: ParsedTOC) -> int:
    """Work out the gap between printed page numbers and PDF page numbers.

    Tries the numbers printed on the pages first, then the PDF's bookmarks.
    Raises an error if both fail: guessing would make every lookup read wrong pages.
    """
    offset = offset_from_printed_numbers(reader)
    if offset is not None:
        return offset

    votes = [
        found
        for ch in parsed.chapters
        if (found := offset_from_bookmark(outline_entries, ch.title, ch.book_start_page)) is not None
    ]
    if votes:
        return Counter(votes).most_common(1)[0][0]
    raise ValueError("Could not match the printed page numbers to the PDF's pages.")


def build_tree_index(pdf_path: Path, settings: Settings, client: OpenAI | None = None) -> DocumentIndex:
    """Build and save the map for ONE book.

    1. Find the Table of Contents pages.
    2. Ask the LLM to turn them into structured data (the only LLM call here).
    3. Work out the gap between printed page numbers and PDF page numbers.
    4. Build the tree and save it as JSON.

    If no contents pages are found, the PDF's bookmarks are used, with no LLM call.
    """
    reader = load_pdf(pdf_path)
    total_pages = len(reader.pages)
    outline_entries = extract_outline_entries(reader)
    toc_pages = detect_toc_pages(reader)

    if toc_pages:
        # The first 3 pages are included because the cover has the book's title.
        pages_to_read = sorted({p for p in (1, 2, 3) if p <= total_pages} | set(toc_pages))
        toc_text = "\n\n".join(
            f"=== PDF Page {p} ===\n{extract_page_text(reader, p)}" for p in pages_to_read
        )
        parsed = call_structured_llm(
            client=client or get_llm_client(settings),
            model=settings.llm_model,
            system_prompt=TOC_SYSTEM_PROMPT,
            user_prompt=f"Parse the following Table of Contents into a structured JSON tree:\n\n{toc_text}",
            response_model=ParsedTOC,
            temperature=0.0,
        )
        title, summary = parsed.doc_title, parsed.doc_summary
        page_offset = _find_page_offset(reader, outline_entries, parsed)
        nodes = _build_nodes_from_parsed_toc(parsed, total_pages, page_offset)
    else:
        title, summary, page_offset = pdf_path.stem, "", 0
        nodes = _build_nodes_from_outline_only(outline_entries, total_pages)

    if not nodes:
        raise ValueError("No contents page or bookmarks found, so there is nothing to build a map from.")

    doc_index = DocumentIndex(
        doc_title=title or pdf_path.stem,
        pdf_path=str(pdf_path),
        total_pages=total_pages,
        page_offset=page_offset,
        summary=summary,
        nodes=nodes,
    )
    save_tree_index(doc_index, index_path_for(pdf_path, settings))
    return doc_index


def list_pdfs(settings: Settings) -> list[Path]:
    """Every PDF in the data folder, in name order. This is the `data/*` part."""
    if not settings.pdf_dir.is_dir():
        return []
    return sorted(p for p in settings.pdf_dir.iterdir() if p.suffix.lower() == ".pdf")


def index_path_for(pdf_path: Path, settings: Settings) -> Path:
    """Where a book's map is saved: data/Biology.pdf -> index/Biology.json."""
    return settings.index_dir / f"{pdf_path.stem}.json"


def build_library(
    settings: Settings,
    force: bool = False,
    on_start: Callable[[Path], None] = lambda pdf: None,
) -> dict[str, str]:
    """Index every PDF that has no map yet (or every PDF, if force is True).

    One bad PDF does not stop the others. Returns {file name: error message} for
    the books that failed. on_start is called before each book, to show progress.
    """
    errors: dict[str, str] = {}
    for pdf_path in list_pdfs(settings):
        if index_path_for(pdf_path, settings).exists() and not force:
            continue
        on_start(pdf_path)
        try:
            build_tree_index(pdf_path, settings)
        except Exception as exc:
            errors[pdf_path.name] = str(exc)
    return errors


def load_library(settings: Settings) -> list[DocumentIndex]:
    """Load the saved map of every indexed book that is still in the data folder."""
    paths = [index_path_for(pdf, settings) for pdf in list_pdfs(settings)]
    return [load_tree_index(path) for path in paths if path.exists()]


def save_tree_index(doc_index: DocumentIndex, path: Path) -> None:
    """Write one book's map to disk as JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(doc_index.model_dump_json(indent=2), encoding="utf-8")


def load_tree_index(path: Path) -> DocumentIndex:
    """Read one saved map back into a DocumentIndex."""
    return DocumentIndex.model_validate_json(path.read_text(encoding="utf-8"))
