"""Turn the LLM's citation tags into links that open the book at that page.

The LLM is told to cite like this:  [[Biology-SS1:46]]   (book id : PDF page)
We turn that into a link to         app/static/Biology-SS1.pdf#page=46
Browsers understand "#page=46" and open the PDF there.

The `static` folder is a shortcut to `data`, because Streamlit only serves files
from a folder with that name.
"""

from __future__ import annotations

import re
from urllib.parse import quote

from src.models import DocumentIndex
from src.retriever import LibraryTrace

# Matches [[Biology-SS1:46]] and page ranges such as [[Biology-SS1:46-48]].
TAG = re.compile(r"\[\[([^\[\]]+?):\s*(\d+)(?:\s*[-–]\s*(\d+))?\]\]")


def page_url(book: DocumentIndex, pdf_page: int) -> str:
    """The web address of one page of a book."""
    return f"/app/static/{quote(book.book_id)}.pdf#page={pdf_page}"


def _page_label(book: DocumentIndex, first: int, last: int) -> str:
    """The page number(s) printed in the book, e.g. 'p. 40' or 'pp. 40-42'."""
    offset = book.page_offset
    if first <= offset:  # front pages have no normal printed number
        offset = 0
    pages = f"{first - offset}" if first == last else f"{first - offset}-{last - offset}"
    return f"{'p.' if first == last else 'pp.'} {pages}"


def render_citations(answer: str, trace: LibraryTrace, as_links: bool = True) -> str:
    """Replace every citation tag in the answer with a link (or plain text for the terminal).

    A page the app never loaded gets no link and is marked "unverified", because
    the LLM must have made it up.
    """
    traces = {t.book.book_id: t for t in trace.book_traces}

    def _replace(match: re.Match[str]) -> str:
        book_id, first = match[1].strip(), int(match[2])
        last = max(first, int(match[3] or first))
        found = traces.get(book_id)
        if found is None:
            return "(unverified citation)"

        book = found.book
        label = f"{book.doc_title}, {_page_label(book, first, last)}"
        section = next(
            (s.node.title for s in found.sections if s.node.start_pdf_page <= first <= s.last_page_read),
            None,
        )
        if section is None:
            return f"({label}, unverified)"
        if not as_links:
            return f"({label})"
        # The text in quotes is what appears when you hover over the link.
        hover = f"{book.doc_title}: {section} - click to open this page".replace('"', "'")
        # Links stay short. The title is only needed when two books are cited.
        short = label if len(traces) > 1 else _page_label(book, first, last)
        return f'[📖 {short}]({page_url(book, first)} "{hover}")'

    return TAG.sub(_replace, answer)
