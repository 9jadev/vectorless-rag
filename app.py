"""Browser version of the app, built with Streamlit.

Run it with:  streamlit run app.py

It uses the same functions from src/ as main.py; only the display is different.

How Streamlit works: it re-runs this WHOLE file from top to bottom every time you
click or type something. Anything that must survive a re-run (the chat history)
is kept in st.session_state.
"""

from __future__ import annotations

import streamlit as st

from src.citations import page_url, render_citations
from src.config import get_settings
from src.generator import generate_answer
from src.indexer import build_library, index_path_for, list_pdfs, load_library
from src.latex import normalize_latex
from src.retriever import LibraryTrace, retrieve_from_library


def show_sidebar(settings) -> bool:
    """Draw the book list and index button. Returns the second-check setting."""
    with st.sidebar:
        st.header("📚 Library")
        library = {book.book_id: book for book in load_library(settings)}
        for pdf in list_pdfs(settings):
            book = library.get(pdf.stem)
            if book is None:
                st.markdown(f"⏳ **{pdf.name}**  \nNot indexed yet")
                continue
            with st.expander(f"📖 {book.doc_title}"):
                st.caption(f"{pdf.name} · {book.total_pages} pages")
                st.write(book.summary)
                st.markdown("\n".join(f"- {chapter.title}" for chapter in book.nodes))

        new_books = [p for p in list_pdfs(settings) if not index_path_for(p, settings).exists()]
        if new_books and st.button(f"Index {len(new_books)} new book(s)", type="primary"):
            with st.status("Reading contents pages...", expanded=True) as status:
                errors = build_library(settings, on_start=lambda pdf: st.write(pdf.name))
                for name, error in errors.items():
                    st.error(f"{name}: {error}")
                status.update(label="Finished", state="error" if errors else "complete")
            # Redraw to show the new books. Stay put on errors so they can be read.
            if not errors:
                st.rerun()
        st.caption(f"To add books, put PDFs in the `{settings.pdf_dir}` folder and refresh.")

        st.divider()
        return st.toggle(
            "Second check",
            value=True,
            help="After reading, ask the LLM if it needs more sections. Slower, but more thorough.",
        )


def show_trace(trace: LibraryTrace) -> None:
    """Show, in a fold-out box, which books and pages were used and why."""
    with st.expander("🔎 How I found this"):
        st.markdown("**1. Picking the book**")
        st.markdown(normalize_latex(trace.book_thinking))
        for t in trace.book_traces:
            st.markdown(f"**2. Picking sections in _{t.book.doc_title}_**")
            st.markdown(normalize_latex(t.thinking))
            extra_ids = {n.node_id for n in t.extra_nodes}
            for s in t.sections:
                added = " · *added by second check*" if s.node.node_id in extra_ids else ""
                link = page_url(t.book, s.node.start_pdf_page)
                st.markdown(f"- [**{s.node.title}**]({link}) (PDF pages {s.node.start_pdf_page}–{s.last_page_read}){added}")
                with st.popover("Read the page text"):
                    # st.text shows it exactly as extracted, with no formatting applied.
                    st.text(s.text)
            if t.sufficiency_note:
                st.caption(normalize_latex(f"Second check: {t.sufficiency_note}"))


def answer_question(question: str, settings, second_check: bool) -> None:
    """Search the library, write the answer, and save both to the chat history."""
    try:
        with st.status("Searching the library...") as status:
            trace = retrieve_from_library(
                question, load_library(settings), settings, enable_second_hop=second_check
            )
            status.update(label="Writing the answer...")
            answer = render_citations(generate_answer(trace, settings), trace)
            status.update(label="Done", state="complete")
    except Exception as exc:
        st.error(f"Something went wrong: {exc}")
        return
    st.session_state.history.append({"question": question, "answer": answer, "trace": trace})
    # Re-run so the new answer is drawn by the history loop in main().
    st.rerun()


def main() -> None:
    """Lay out the page: sidebar, past questions, then the question box."""
    st.set_page_config(page_title="Vectorless RAG", page_icon="📚", layout="centered")
    settings = get_settings()
    second_check = show_sidebar(settings)

    st.title("Ask your textbooks")
    st.caption("No embeddings, no vector database. Each question is answered on its own, without memory of earlier ones.")

    st.session_state.setdefault("history", [])
    for item in st.session_state.history:
        with st.chat_message("user"):
            st.markdown(item["question"])
        with st.chat_message("assistant"):
            st.markdown(item["answer"])
            show_trace(item["trace"])

    has_books = bool(load_library(settings))
    if not has_books:
        st.info("No books are ready yet. Use the button in the sidebar to index them.")
    question = st.chat_input("Ask a question about any book", disabled=not has_books)
    if question:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            answer_question(question, settings, second_check)


main()
