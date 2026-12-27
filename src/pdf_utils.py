"""PDF extraction, outline inspection, and page-range utilities.

Small helpers that read the PDF. Nothing in this file calls the LLM.
Page numbers here are 1-based PDF pages unless a name says "book".
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any

from pypdf import PdfReader


def load_pdf(pdf_path: Path) -> PdfReader:
    """Open the PDF, or raise a clear error if the file is missing."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found at: {pdf_path}")
    return PdfReader(str(pdf_path))


def extract_outline_entries(reader: PdfReader) -> list[dict[str, Any]]:
    """Extract top-level PDF outline bookmarks with their 1-based PDF page numbers."""
    entries: list[dict[str, Any]] = []
    if not reader.outline:
        return entries

    for item in reader.outline:
        if isinstance(item, dict) and "/Title" in item:
            try:
                page_idx = reader.get_destination_page_number(item)
                entries.append(
                    {
                        "title": str(item["/Title"]).strip(),
                        "pdf_page": page_idx + 1,  # 1-based
                    }
                )
            except Exception:
                continue
    return entries


def extract_page_text(reader: PdfReader, pdf_page: int) -> str:
    """Extract text from a single 1-based PDF page."""
    if pdf_page < 1 or pdf_page > len(reader.pages):
        return ""
    return (reader.pages[pdf_page - 1].extract_text() or "").strip()


def extract_page_range(
    reader: PdfReader,
    start_pdf_page: int,
    end_pdf_page: int,
    page_offset: int = 0,
    max_pages: int = 12,
) -> str:
    """Extract text across a 1-based inclusive PDF page range with page markers.

    The markers let the LLM cite page numbers in its answer.
    """
    total = len(reader.pages)
    start = max(1, start_pdf_page)
    end = min(total, end_pdf_page)

    # Long sections are cut: only the first max_pages pages are read.
    if end - start + 1 > max_pages:
        end = start + max_pages - 1

    chunks: list[str] = []
    for p in range(start, end + 1):
        text = extract_page_text(reader, p)
        book_p = p - page_offset
        header = f"--- [PDF Page {p} | Book Page {book_p}] ---" if book_p > 0 else f"--- [PDF Page {p}] ---"
        chunks.append(f"{header}\n{text}")

    return "\n\n".join(chunks)


def detect_toc_pages(reader: PdfReader, max_scan_pages: int = 15) -> list[int]:
    """Heuristically find the contiguous printed Table of Contents block near the start of a PDF.

    A page counts as a contents page if 6 or more lines end in a page number.
    """
    toc_pages: list[int] = []
    limit = min(max_scan_pages, len(reader.pages))
    for i in range(limit):
        text = extract_page_text(reader, i + 1)
        # Count lines ending with a page number (e.g., "Chapter 1 Number base system 15")
        numbered_lines = re.findall(r"(?m)^.{4,}\s+\d{1,3}\s*$", text)
        if len(numbered_lines) >= 6:
            toc_pages.append(i + 1)
        elif toc_pages:
            # Stop after the contiguous TOC block ends
            break
    return toc_pages


def offset_from_printed_numbers(reader: PdfReader, sample_size: int = 40) -> int | None:
    """Find the gap between printed and PDF page numbers by reading the pages.

    Most books print the page number on the first or last line of each page. If
    PDF page 29 has "15" there, the offset is 29 - 15 = 14. We check pages spread
    across the book and take the most common answer. Returns None when fewer than
    a quarter of the pages agree, because then it is only a guess.
    """
    total = len(reader.pages)
    step = max(1, total // sample_size)
    sampled = range(1, total + 1, step)
    votes: Counter[int] = Counter()
    for pdf_page in sampled:
        lines = extract_page_text(reader, pdf_page).splitlines()
        if not lines:
            continue
        # A set, so one page cannot vote twice for the same offset.
        numbers = {int(s) for s in (lines[0].strip(), lines[-1].strip()) if re.fullmatch(r"[0-9]{1,4}", s)}
        votes.update({pdf_page - n for n in numbers})

    if not votes:
        return None
    offset, count = votes.most_common(1)[0]
    return offset if count >= len(sampled) / 4 else None


def offset_from_bookmark(
    outline_entries: list[dict[str, Any]],
    chapter_title: str,
    book_start_page: int,
) -> int | None:
    """Backup method: match a chapter (e.g. 'Chapter 1 ...') to a PDF bookmark.

    Only works if the PDF has bookmarks named exactly like "Chapter 1".
    """
    match = re.search(r"chapter\s+(\d+)", chapter_title, re.IGNORECASE)
    if not match:
        return None
    chap_num = match.group(1)
    for entry in outline_entries:
        if re.fullmatch(rf"chapter\s+{chap_num}", entry["title"], re.IGNORECASE):
            return entry["pdf_page"] - book_start_page
    return None
