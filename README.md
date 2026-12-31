# GraphRAG Robustness Study

A local retrieval-augmented generation (RAG) study project for comparing PDF
chunking strategies, incremental ingestion behavior, and retrieved-context
generation. It uses Ollama for local language and embedding models and
ChromaDB for persistent vector storage.

## Features

- Ingests local PDF documents with PyMuPDF.
- Stitches text in document order across page boundaries.
- Preserves source pages, including ranges for chunks that span multiple pages.
- Supports paragraph, recursive, semantic, and fixed-size chunking.
- Uses content-hashed chunk IDs for incremental updates.
- Avoids re-embedding unchanged chunks.
- Supports full re-ingestion, document replacement, and ghost-document cleanup.
- Retrieves the top matching passages and provides source/page citations.
- Records ingestion timing and chunk statistics for strategy comparisons.

## Requirements

- Python 3.10 or newer
- Ollama
- The models configured in `config.py`

Install the Python dependencies:

```bash
python -m pip install -r requirements.txt
```

Pull the default Ollama models:

```bash
ollama pull gemma3:4b
ollama pull embeddinggemma
```

The default configuration uses `gemma3:4b` for generation and embeddings.
`embeddinggemma` is the embedding fallback. Ollama must be running before
ingestion or querying.

## Quick start

Place PDF files in `data/`, then ingest them:

```bash
python main.py ingest
```

In an interactive terminal, the ingest command prompts for documents,
chunking strategy, chunk size, and overlap. In a non-interactive terminal,
it ingests every PDF in `data/` using paragraph chunking.

Ask a one-off question:

```bash
python main.py ask "What is this document about?"
```

Start an interactive chat session:

```bash
python main.py chat
```

Queries use the top four matching chunks by default. Each answer can include
the matching source text and source/page metadata.

## Chunking strategies

The available strategies are:

- `paragraph`: default paragraph-based chunking
- `recursive`: recursively splits text at document, line, sentence, and word boundaries
- `semantic`: creates boundaries where adjacent sentence embeddings change topic
- `fixed`: splits text into fixed-size character windows

Run a repeatable or non-interactive experiment explicitly:

```bash
python main.py ingest data/resumeoctober.pdf --chunking recursive
python main.py ingest data/resumeoctober.pdf --chunking fixed --chunk-size 500 --chunk-overlap 50
python main.py ingest data/resumeoctober.pdf --chunking semantic
```

Chunk IDs contain the source, strategy, size, overlap, and chunk occurrence.
Changing any of these settings creates a distinct chunk set and avoids mixing
different chunk configurations in the index.

Defaults are defined in `config.py`:

| Setting | Default |
| --- | --- |
| Chunk size | 800 characters |
| Chunk overlap | 80 characters |
| Retrieval results | 4 chunks |
| Generation model | `gemma3:4b` |
| Embedding model | `gemma3:4b` |
| Embedding fallback | `embeddinggemma` |

## Ingestion modes

Incremental ingestion is the default:

```bash
python main.py ingest data/resumeoctober.pdf
```

It deletes chunks removed by a change and embeds only newly added chunks.
Unchanged chunks are skipped.

Force a complete re-embedding:

```bash
python main.py ingest data/resumeoctober.pdf --full
```

Replace an indexed document with another PDF:

```bash
python main.py reingest data/resumeoctober.pdf --replace "Old Document.pdf"
```

The interactive re-ingest wizard can replace or update an indexed document
without command-line file arguments:

```bash
python main.py reingest
```

Remove chunks for PDFs that no longer exist:

```bash
python main.py clean --yes
```

Without `--yes`, cleanup asks for confirmation in an interactive terminal.

## Timing experiments

Ingestion statistics are appended to `timings.csv`. Generate a comparison chart:

```bash
python main.py compare
```

Filter chart rows to one document by filename substring:

```bash
python main.py compare --file resumeoctober
```

The chart is written to `timing_comparison.png` and reports load, chunking,
embedding/storage, and total durations.

## Project layout

```text
main.py                 Command-line commands and ingestion workflow
rag.py                  Retrieval and Ollama answer generation
store.py                ChromaDB persistence and Ollama embeddings
chunker.py              Chunking strategies and stable chunk IDs
loaders/pdf_loader.py   PDF text extraction and page-range tracking
config.py               Models, database, chunk, and retrieval defaults
compare.py              Timing CSV analysis and chart generation
test_chunker.py         Chunking and page-metadata unit tests
data/                   PDF documents
chroma_db/              Persistent local vector database
```

Local runtime artifacts such as `chroma_db/`, `data/`, `timings.csv`, and
`timing_comparison.png` are excluded from Git.

## Tests

Run the chunking unit tests:

```bash
python -m unittest -v test_chunker.py
```
