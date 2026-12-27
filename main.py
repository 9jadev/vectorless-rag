"""CLI entrypoint for PageIndex-style Vectorless RAG over a folder of PDFs.

Usage:
    python main.py index                  # Index new PDFs in data/ (--force redoes all)
    python main.py inspect                # Print the map of every book
    python main.py query "your question"  # Ask one question
    python main.py chat                   # Interactive Q&A session
    streamlit run app.py                  # The same thing in the browser

START READING HERE. This file only handles commands and printing; the real work
happens in src/. The app has two phases:

    PHASE 1 - index (once per book)
        each PDF -> read its Table of Contents -> save a "map" to index/<name>.json
        Code: cmd_index -> src/indexer.py

    PHASE 2 - query (run for every question)
        question -> LLM picks book(s) -> LLM picks sections -> read pages -> LLM answers
        Code: _run_single_query -> src/retriever.py -> src/generator.py
"""

from __future__ import annotations

import argparse
import sys

from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.tree import Tree

from src.citations import render_citations
from src.config import get_settings
from src.generator import generate_answer
from src.indexer import build_library, list_pdfs, load_library
from src.models import DocumentIndex, TreeNode
from src.retriever import LibraryTrace, retrieve_from_library

# Prints coloured text, panels and trees to the terminal.
console = Console()


def _render_rich_tree(doc_index: DocumentIndex) -> Tree:
    """Turn one book's map into a pretty tree for the terminal. Display only."""
    root = Tree(
        f"[bold cyan]{escape(doc_index.doc_title)}[/] "
        f"[dim]({doc_index.total_pages} PDF pages, offset={doc_index.page_offset:+d})[/]"
    )

    # Calls itself for each node's children, so it handles any depth of nesting.
    def _add_nodes(branch: Tree, nodes: list[TreeNode]) -> None:
        for n in nodes:
            book_part = f" | Book p.{n.book_start_page}" if n.book_start_page else ""
            label = (
                f"[bold yellow]\\[{n.node_id}][/] [bold]{escape(n.title)}[/] "
                f"[dim](PDF pp.{n.start_pdf_page}-{n.end_pdf_page}{book_part})[/]"
            )
            _add_nodes(branch.add(label), n.children)

    _add_nodes(root, doc_index.nodes)
    return root


def _print_trace(trace: LibraryTrace) -> None:
    """Show which books and sections the LLM picked, and why. Display only."""
    console.print(
        Panel(escape(trace.book_thinking), title="[bold magenta]Step 1: Pick the book[/]", border_style="magenta")
    )
    for t in trace.book_traces:
        lines = [escape(t.thinking), ""]
        extra_ids = {n.node_id for n in t.extra_nodes}
        for s in t.sections:
            hop = " [cyan](added by second check)[/]" if s.node.node_id in extra_ids else ""
            lines.append(
                f"• [bold yellow]\\[{s.node.node_id}][/] {escape(s.node.title)} "
                f"[dim](PDF pp.{s.node.start_pdf_page}-{s.last_page_read})[/]{hop}"
            )
        if t.sufficiency_note:
            lines.append(f"\n[dim]Second check: {escape(t.sufficiency_note)}[/]")
        console.print(
            Panel(
                "\n".join(lines),
                title=f"[bold cyan]Step 2: Pages from {escape(t.book.doc_title)}[/]",
                border_style="cyan",
            )
        )


def cmd_index(args: argparse.Namespace) -> None:
    """`index` command: build a map for every PDF that doesn't have one (Phase 1)."""
    settings = get_settings()
    errors = build_library(
        settings,
        force=getattr(args, "force", False),
        on_start=lambda pdf: console.print(f"[cyan]Indexing[/] [bold]{escape(pdf.name)}[/]..."),
    )
    for name, error in errors.items():
        console.print(f"[bold red]Failed:[/] {escape(name)}: {escape(error)}")
    console.print(
        f"[green]{len(load_library(settings))} of {len(list_pdfs(settings))} PDFs "
        f"in {settings.pdf_dir}/ are ready.[/]"
    )


def _load_library_or_fail() -> list[DocumentIndex]:
    """Load every book's map, or raise a helpful error if there are none."""
    library = load_library(get_settings())
    if not library:
        raise RuntimeError("No books indexed yet. Put PDFs in data/ and run `python main.py index`.")
    return library


def cmd_inspect(args: argparse.Namespace) -> None:
    """`inspect` command: print the saved map of every book. Makes no LLM call."""
    for book in _load_library_or_fail():
        console.print(_render_rich_tree(book))


def _run_single_query(question: str, library: list[DocumentIndex], second_hop: bool = True) -> None:
    """Answer one question (Phase 2). This is the heart of the app.

    Both `query` and `chat` end up here.
    """
    settings = get_settings()

    # Retrieval: the LLM picks books, then sections, and we load their pages.
    with console.status("[bold cyan]Searching the library...[/]"):
        trace = retrieve_from_library(question, library, settings, enable_second_hop=second_hop)
    _print_trace(trace)

    # Generation: the LLM writes an answer using only the pages we loaded.
    with console.status("[bold green]Writing the answer...[/]"):
        answer = render_citations(generate_answer(trace, settings), trace, as_links=False)
    # A terminal cannot draw formulas, so LaTeX shows as raw text here. Use app.py for that.
    console.print(Panel(Markdown(answer), title="[bold green]Step 3: Answer[/]", border_style="green"))


def cmd_query(args: argparse.Namespace) -> None:
    """`query` command: answer one question, then exit."""
    _run_single_query(args.question, _load_library_or_fail(), second_hop=not args.no_second_hop)


def cmd_chat(args: argparse.Namespace) -> None:
    """`chat` command: keep asking for questions until the user types exit.

    There is no memory: each question is answered without the earlier ones.
    """
    library = _load_library_or_fail()
    titles = "\n".join(f"• {escape(book.doc_title)}" for book in library)
    console.print(
        Panel(
            f"{titles}\n\nAsk a question. Type [bold]exit[/] or [bold]quit[/] to leave.",
            title="[bold cyan]Vectorless RAG Chat[/]",
            border_style="cyan",
        )
    )

    while True:
        try:
            question = console.input("\n[bold yellow]Question>[/] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye![/]")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            console.print("[dim]Goodbye![/]")
            break

        try:
            _run_single_query(question, library, second_hop=not args.no_second_hop)
        except Exception as exc:
            console.print(f"[bold red]Error:[/] {escape(str(exc))}")


def build_parser() -> argparse.ArgumentParser:
    """Define the commands and link each one to its cmd_* function."""
    parser = argparse.ArgumentParser(
        description="PageIndex-style Vectorless RAG CLI for a folder of structured PDFs"
    )
    sub = parser.add_subparsers(dest="command", required=False)

    p_index = sub.add_parser("index", help="Index every new PDF in the data folder")
    p_index.add_argument("--force", action="store_true", help="Re-index books that are already done")
    p_index.set_defaults(func=cmd_index)

    p_inspect = sub.add_parser("inspect", help="Display the saved map of every book")
    p_inspect.set_defaults(func=cmd_inspect)

    p_query = sub.add_parser("query", help="Ask a single question")
    p_query.add_argument("question", type=str, help="Question to ask the library")
    p_query.set_defaults(func=cmd_query)

    p_chat = sub.add_parser("chat", help="Interactive Q&A loop")
    p_chat.set_defaults(func=cmd_chat)

    for p in (p_query, p_chat):
        p.add_argument(
            "--no-second-hop",
            action="store_true",
            help="Skip the check for whether more sections are needed (fewer LLM calls)",
        )
    return parser


def main() -> int:
    """Read the command and run it. Returns 0 on success, 1 on error."""
    parser = build_parser()
    args = parser.parse_args()
    try:
        # No command given: index any new PDFs, then open chat.
        if not args.command:
            cmd_index(args)
            args.no_second_hop = False
            cmd_chat(args)
            return 0

        # args.func is the cmd_* function that build_parser linked to the command.
        args.func(args)
        return 0
    except Exception as exc:
        console.print(f"[bold red]Error:[/] {escape(str(exc))}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
