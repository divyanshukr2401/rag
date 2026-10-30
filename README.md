# graphrag-robustness-study
Exploring RAG and GraphRAG retrieval, graph clustering, and robustness.

## PDF chunking experiments

Ingestion defaults to the existing paragraph-based chunking. In an interactive
terminal, `ingest` and `reingest` ask for a strategy and chunk size/overlap:

```text
paragraph, recursive, semantic, fixed
```

For repeatable or non-interactive runs, choose the strategy explicitly:

```bash
python main.py ingest data/resumeoctober.pdf --chunking recursive
python main.py ingest data/resumeoctober.pdf --chunking fixed --chunk-size 500 --chunk-overlap 50
python main.py ingest data/resumeoctober.pdf --chunking semantic
```

Semantic chunking uses the configured local Ollama embedding model to detect
topic boundaries. Chunk IDs include the strategy and settings, so switching
strategies replaces the old chunks instead of mixing them in the index.
`timings.csv` records the strategy, size, and overlap for each run; use
`python main.py compare` to compare the resulting ingestion timings.
