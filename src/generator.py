"""Grounded Answer Generator for Vectorless RAG.

This is the "G" in RAG and the last step: loaded pages + question -> written answer.
"""

from __future__ import annotations

from src.config import Settings, get_llm_client
from src.latex import normalize_latex
from src.retriever import LibraryTrace

# Tells the LLM to use only the supplied pages, cite them, and admit gaps.
GENERATOR_SYSTEM_PROMPT = r"""You are a helpful tutor answering questions strictly from the provided textbook excerpts.

Rules:
1. Ground your answer in the retrieved excerpts. Show worked steps clearly when explaining calculations or examples.
2. After each fact or step taken from the excerpts, cite its page with a tag: [[BOOK_ID:PDF_PAGE]], e.g. [[Biology-SS1:46]].
   - Copy BOOK_ID from the section header, and use the PDF Page number (not the Book Page) from the marker above the text.
   - One page or one range per tag: [[Biology-SS1:46-47]]. For separate pages, write separate tags.
   - The tag is the whole citation. Do not write book names or page numbers around it, and never put it in backticks or maths.
3. If the retrieved excerpts do not contain the answer, say so clearly instead of guessing.
4. Write all mathematics as LaTeX: $...$ inside a sentence, and $$...$$ on its own line for a displayed formula.
   Never put mathematics in backticks or code blocks. Write a dollar currency sign as \$.
5. The excerpts were extracted from a PDF, so powers and fractions may be flattened (e.g. "k2" may mean $k^2$).
   Restore the correct notation when the surrounding working makes it clear.
"""


def generate_answer(trace: LibraryTrace, settings: Settings) -> str:
    """Write the final answer from the loaded pages, as Markdown with LaTeX maths.

    It still contains citation tags; src/citations.py turns those into links.
    """
    # Nothing was found, so do not let the LLM guess.
    if not trace.combined_context:
        return "I couldn't find anything in your library that covers this question."

    response = get_llm_client(settings).chat.completions.create(
        model=settings.llm_model,
        temperature=0.2,
        messages=[
            {"role": "system", "content": GENERATOR_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"TEXTBOOK EXCERPTS:\n{trace.combined_context}\n\n"
                    f"QUESTION:\n{trace.query}"
                ),
            },
        ],
    )
    return normalize_latex(response.choices[0].message.content or "")
