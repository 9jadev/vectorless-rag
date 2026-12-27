# Vectorless RAG for Textbooks

Ask questions about a folder of PDF textbooks and get answers with links to the exact pages they came from.

There are **no embeddings, no vector database and no text chunks**. The LLM finds answers the way a person would: pick the right book, check its table of contents, read the relevant pages, then answer. The approach is inspired by PageIndex.

This is a learning project, not production software.

## Features

- Searches every PDF in the `data/` folder, and can combine two books in one answer
- Citations that open the PDF at the cited page
- Maths displayed as proper formulas
- Shows which books and sections it chose, and why
- Runs in the browser (Streamlit) or the terminal

## Quick start

You need Python 3.11 or newer and a [DeepSeek](https://platform.deepseek.com) API key. Other services that support the OpenAI API and its JSON mode should work too.

On macOS or Linux:

```bash
# 1. Install
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Add your API key: open .env and fill in DEEPSEEK_API_KEY
cp .env.example .env

# 3. Copy your PDFs into data/, then build a map of each book
python main.py index

# 4. Open the app
streamlit run app.py
```

Then visit http://localhost:8501. No books are included in this repository.

## How it works

```text
INDEX (once per book)
  PDF -> find the contents pages -> LLM lists chapters and sections -> index/<book>.json

ASK (every question)
  question -> LLM picks 1-2 books
           -> LLM picks sections in each book
           -> app reads those pages
           -> LLM checks whether it needs more sections
           -> LLM writes the answer with citations
```

**Page numbers.** The page printed in a book rarely matches its position in the PDF. For example, printed page 40 might be PDF page 46. The app reads the printed numbers from the pages to work out the difference.

**Citations.** The LLM marks sources with tags such as `[[Biology:46]]`, which the app turns into links. If it cites a page that was never loaded, the citation is marked "unverified". A link shows that the page was read, not that it supports the claim, so check anything important.

## Terminal commands

| Command | What it does |
|---|---|
| `python main.py index` | Index new PDFs |
| `python main.py index --force` | Re-index every PDF |
| `python main.py inspect` | Print the map of every book |
| `python main.py query "What is osmosis?"` | Ask one question |
| `python main.py chat` | Ask several questions in a row |

Add `--no-second-hop` to `query` or `chat` to skip the check for more sections. It is faster and cheaper, but less thorough.

## Settings

Set these in `.env`:

| Name | Default | Purpose |
|---|---|---|
| `DEEPSEEK_API_KEY` | none | API key. `OPENAI_API_KEY` is used if this is empty |
| `LLM_BASE_URL` | `https://api.deepseek.com` | Address of the LLM service |
| `LLM_MODEL` | `deepseek-chat` | Model name |
| `PDF_DIR` | `data` | Folder of PDFs |
| `INDEX_DIR` | `index` | Folder for the generated maps |

If you change `PDF_DIR`, point the `static` link at the same folder, or citation links will not open.

## Project structure

```text
app.py               Browser app
main.py              Terminal app (a good place to start reading)
src/
  config.py          Settings and LLM calls
  models.py          Shapes of the data
  pdf_utils.py       Reads text and page numbers from PDFs
  indexer.py         Builds the map of each book
  retriever.py       Picks books and sections, and loads their pages
  generator.py       Writes the answer
  citations.py       Turns citation tags into links
  latex.py           Tidies formulas for display
data/                Your PDFs (not committed)
index/               Generated maps (not committed)
static -> data       Link that lets the browser open the PDFs
```

## Limitations

- Books need a readable contents page or PDF bookmarks. Scanned pages have no text to read.
- Only text is read. Diagrams are ignored, and some fractions and powers are garbled.
- At most the first 8 pages of each chosen section are read.
- Each question stands alone; earlier ones are not remembered.
- Citation links work for PDFs up to 200 MB each and 1 GB in total, which are Streamlit's limits.

## Privacy and copyright

- The contents pages of each book, your questions and the pages chosen to answer them are sent to the LLM service you configure.
- The app has no login and serves the full PDFs, so it only accepts connections from your own computer by default (`address` in `.streamlit/config.toml`). Add access control before changing that.
- Only use books you have the right to use this way.

## Troubleshooting

| Problem | Fix |
|---|---|
| `command not found: streamlit` | Run `source .venv/bin/activate` |
| "API key is missing" | Add your key to `.env`, then restart the app |
| Citation links do not open | Check that `static` exists. If not, run `ln -s data static`, then restart the app |
| The PDF opens at page 1 | Your browser's PDF viewer ignored the page number. Try Chrome, Edge or Firefox |
| A book fails to index | It is probably scanned, or has no contents page or bookmarks |
