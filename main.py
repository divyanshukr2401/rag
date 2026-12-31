import argparse
import csv
import sys
import time
from pathlib import Path

import ollama

import compare
from chunker import STRATEGIES, ChunkStrategy, chunk_records
from config import CHUNK_OVERLAP, CHUNK_SIZE, DATA_DIR, LLM_MODEL
from loaders import load_file
from rag import ask, chat
from store import add_chunks, delete_ids, embed, get_ids, get_sources


def log_row(row):
    # Append one line per run to timings.csv, so you can build your comparison later.
    path = Path("timings.csv")
    is_new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if is_new:
            w.writerow(
                [
                    "label",
                    "mode",
                    "file",
                    "strategy",
                    "chunk_size",
                    "chunk_overlap",
                    "total_chunks",
                    "embedded",
                    "deleted",
                    "skipped",
                    "load_s",
                    "chunk_s",
                    "embed_store_s",
                    "total_s",
                ]
            )
        w.writerow(row)


def warm_up() -> None:
    print(f"[warm-up] loading '{LLM_MODEL}' and the embedding model into memory...")
    ollama.chat(model=LLM_MODEL, messages=[{"role": "user", "content": "Ready."}])
    embed(["warm-up"])
    print("[warm-up] done.")


def ingest_file(
    path: Path,
    full: bool,
    strategy: ChunkStrategy = "paragraph",
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> dict:
    t0 = time.perf_counter()
    records = load_file(path)
    load_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    chunks = chunk_records(
        records,
        strategy=strategy,
        max_chars=chunk_size,
        overlap=chunk_overlap,
        embedder=embed,
    )
    chunk_s = time.perf_counter() - t0

    new_ids = {chunk["id"] for chunk in chunks}
    existing_ids = set(get_ids(path.name))

    if full:
        to_delete_ids = existing_ids
        to_add = chunks
        skipped_count = 0
    else:
        to_delete_ids = existing_ids - new_ids
        to_add = [chunk for chunk in chunks if chunk["id"] not in existing_ids]
        skipped_count = len(new_ids & existing_ids)

    delete_ids(list(to_delete_ids))

    t0 = time.perf_counter()
    embeddings = embed([chunk["text"] for chunk in to_add]) if to_add else []
    add_chunks(to_add, embeddings)
    embed_store_s = time.perf_counter() - t0

    return {
        "strategy": strategy,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "total_chunks": len(chunks),
        "embedded": len(to_add),
        "deleted": len(to_delete_ids),
        "skipped": skipped_count,
        "load_s": load_s,
        "chunk_s": chunk_s,
        "embed_store_s": embed_store_s,
        "total_s": load_s + chunk_s + embed_store_s,
    }


def _report_and_log(path: Path, mode: str, label: str, stats: dict) -> None:
    print(
        f"{path.name} [{mode}]: {stats['total_chunks']} chunks | "
        f"embedded={stats['embedded']} deleted={stats['deleted']} "
        f"skipped={stats['skipped']} | total={stats['total_s']:.3f}s"
    )
    log_row(
        [
            label,
            mode,
            path.name,
            stats["strategy"],
            stats["chunk_size"],
            stats["chunk_overlap"],
            stats["total_chunks"],
            stats["embedded"],
            stats["deleted"],
            stats["skipped"],
            f"{stats['load_s']:.4f}",
            f"{stats['chunk_s']:.4f}",
            f"{stats['embed_store_s']:.4f}",
            f"{stats['total_s']:.4f}",
        ]
    )


def _resolve_pdf(token: str) -> Path | None:
    candidate = Path(token)
    if not candidate.exists() and (DATA_DIR / token).exists():
        candidate = DATA_DIR / token
    return candidate if candidate.exists() else None


def _ask(prompt: str) -> str | None:
    """Read a line; return None (cancel) on EOF or Ctrl+C instead of crashing."""
    try:
        return input(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        return None


def _select_ingest_paths(args: argparse.Namespace) -> list[Path]:
    """Pick PDFs: CLI args > interactive prompt (TTY only) > all of data/."""
    if args.files:
        return [Path(p) for p in args.files]
    if not sys.stdin.isatty():
        return sorted(DATA_DIR.glob("*.pdf"))
    available = sorted(DATA_DIR.glob("*.pdf"))
    print(f"No PDF specified. Available in {DATA_DIR}:")
    for i, pdf in enumerate(available, start=1):
        print(f"  [{i}] {pdf.name}")
    if not available:
        print("  (none)")
    while True:
        answer = _ask("Number(s), path(s), or Enter to ingest all: ")
        if answer is None:
            return sorted(DATA_DIR.glob("*.pdf"))
        if not answer:
            return available
        picked: list[Path] = []
        valid = True
        for token in answer.split():
            if token.isdigit():
                index = int(token)
                if 1 <= index <= len(available):
                    picked.append(available[index - 1])
                else:
                    print(f"  no such option: {token}")
                    valid = False
            else:
                resolved = _resolve_pdf(token)
                if resolved is None:
                    print(f"  file not found: {token}")
                    valid = False
                else:
                    picked.append(resolved)
        if valid and picked:
            return list(dict.fromkeys(picked))


def _select_chunking(args: argparse.Namespace) -> tuple[ChunkStrategy, int, int]:
    """Resolve CLI or interactive chunking settings."""
    strategy = args.chunking
    if strategy is None and sys.stdin.isatty():
        print("Chunking strategies:")
        for i, name in enumerate(STRATEGIES, start=1):
            print(f"  [{i}] {name}")
        while True:
            answer = _ask("Choose a strategy [1-4, default 1 paragraph]: ")
            if answer is None or not answer:
                strategy = "paragraph"
                break
            if answer.isdigit() and 1 <= int(answer) <= len(STRATEGIES):
                strategy = STRATEGIES[int(answer) - 1]
                break
            if answer in STRATEGIES:
                strategy = answer
                break
            print("  choose a number from 1 to 4 or a strategy name")
    strategy = strategy or "paragraph"

    chunk_size = args.chunk_size or CHUNK_SIZE
    chunk_overlap = args.chunk_overlap
    if chunk_overlap is None:
        chunk_overlap = CHUNK_OVERLAP
    if sys.stdin.isatty():
        answer = _ask(
            f"Chunk size in characters [{chunk_size}, Enter to keep]: "
        )
        if answer:
            chunk_size = int(answer)
        answer = _ask(
            f"Overlap in characters [{chunk_overlap}, Enter to keep]: "
        )
        if answer:
            chunk_overlap = int(answer)
    if chunk_size <= 0 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk size must be positive and overlap must be smaller than size")
    return strategy, chunk_size, chunk_overlap


def _pick_document(prompt: str) -> str | None:
    """Interactive picker over the documents currently indexed."""
    sources = get_sources()
    if not sources:
        print("The index is empty.")
        return None
    names = sorted(sources)
    print("Indexed documents:")
    for i, name in enumerate(names, start=1):
        print(f"  [{i}] {name} ({sources[name]} chunks)")
    while True:
        answer = _ask(prompt)
        if answer is None or not answer:
            return None
        if answer.isdigit():
            index = int(answer)
            if 1 <= index <= len(names):
                return names[index - 1]
            print(f"  no such option: {answer}")
        elif answer in sources:
            return answer
        else:
            print("  unknown document name")


def cmd_ingest(args: argparse.Namespace) -> int:
    DATA_DIR.mkdir(exist_ok=True)
    paths = _select_ingest_paths(args)
    paths = list(dict.fromkeys(p for p in paths if p.exists()))
    if not paths:
        print(f"No PDFs found. Pass file paths or add PDFs to {DATA_DIR}.")
        return 1
    try:
        strategy, chunk_size, chunk_overlap = _select_chunking(args)
    except ValueError as exc:
        print(f"Invalid chunking settings: {exc}")
        return 2
    warm_up()
    mode = "full" if args.full else "incremental"
    for path in paths:
        label = args.label or f"{strategy}-{mode}-{time.strftime('%H%M%S')}"
        stats = ingest_file(
            path,
            full=args.full,
            strategy=strategy,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        _report_and_log(path, mode, label, stats)
    return 0


def cmd_reingest(args: argparse.Namespace) -> int:
    new_path: Path | None = None
    old_name: str | None = None

    if args.pdf is None:
        if args.replace is not None or not sys.stdin.isatty():
            print(
                "Usage: python main.py reingest <new.pdf> [--replace OLD_NAME] "
                "[--full] [--label L]"
            )
            return 1
        old_name = _pick_document(
            "Which document do you want to replace/update? [number/name, Enter to cancel]: "
        )
        if old_name is None:
            print("Cancelled.")
            return 0
        while new_path is None:
            answer = _ask(
                "Path to the new PDF (Enter = the file was updated in place): "
            )
            if answer is None:
                print("Cancelled.")
                return 0
            if not answer:
                candidate = DATA_DIR / old_name
                if candidate.exists():
                    new_path = candidate
                else:
                    print(f"  '{old_name}' is not in {DATA_DIR} - enter its full path.")
                continue
            new_path = _resolve_pdf(answer)
            if new_path is None:
                print("  file not found.")
    else:
        new_path = _resolve_pdf(args.pdf)
        if new_path is None:
            print(f"File not found: {args.pdf}")
            return 1
        old_name = args.replace

    if old_name and old_name != new_path.name:
        old_ids = get_ids(old_name)
        delete_ids(old_ids)
        print(f"Purged {len(old_ids)} chunks of '{old_name}'.")
    elif old_name:
        print(f"Same filename '{old_name}' - running incremental update (set-diff).")

    try:
        strategy, chunk_size, chunk_overlap = _select_chunking(args)
    except ValueError as exc:
        print(f"Invalid chunking settings: {exc}")
        return 2
    warm_up()
    mode = "full" if args.full else "incremental"
    label = args.label or f"{strategy}-reingest-{time.strftime('%H%M%S')}"
    stats = ingest_file(
        new_path,
        full=args.full,
        strategy=strategy,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    _report_and_log(new_path, mode, label, stats)
    return 0


def cmd_clean(args: argparse.Namespace) -> int:
    sources = get_sources()
    ghosts = [
        name
        for name in sorted(sources)
        if not (DATA_DIR / name).exists() and not Path(name).exists()
    ]
    if not ghosts:
        print("No ghost documents found - every indexed document still has its file.")
        return 0
    print("Indexed documents whose PDF files are missing:")
    for name in ghosts:
        print(f"  {name} ({sources[name]} chunks)")
    total = sum(sources[name] for name in ghosts)
    print(f"Total: {len(ghosts)} document(s), {total} chunks.")
    if not args.yes:
        if not sys.stdin.isatty():
            print("Refusing to purge without confirmation. Re-run with --yes.")
            return 1
        answer = _ask("Purge these chunks? [y/N]: ")
        if answer is None or answer.lower() not in {"y", "yes"}:
            print("Cancelled.")
            return 0
    for name in ghosts:
        ids = get_ids(name)
        delete_ids(ids)
        print(f"Purged {len(ids)} chunks of '{name}'.")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    answer, sources, chunks = ask(args.query)
    print(answer)
    if chunks:
        print("\ntop matching chunks:")
        for index, chunk in enumerate(chunks, start=1):
            print(f"\n[{index}] {chunk}")
    if sources:
        print(f"\nsources: {'; '.join(sources)}")
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    chat()
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    compare.run(file_filter=args.file)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Local RAG pipeline with content-hashed incremental PDF ingestion."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser(
        "ingest", help="Ingest PDFs (incremental set-diff by default)."
    )
    p_ingest.add_argument(
        "files",
        nargs="*",
        help="PDF files (default: interactive pick, or all PDFs in data/).",
    )
    p_ingest.add_argument(
        "--full", action="store_true", help="Re-embed every chunk from scratch."
    )
    p_ingest.add_argument(
        "--label", default=None, help="Label for the timings.csv row."
    )
    p_ingest.add_argument(
        "--chunking",
        choices=STRATEGIES,
        default=None,
        help="Chunking strategy (default: paragraph, or prompt in a TTY).",
    )
    p_ingest.add_argument("--chunk-size", type=int, default=None)
    p_ingest.add_argument("--chunk-overlap", type=int, default=None)
    p_ingest.set_defaults(func=cmd_ingest)

    p_reingest = sub.add_parser(
        "reingest", help="Replace or update an indexed document with a PDF."
    )
    p_reingest.add_argument(
        "pdf",
        nargs="?",
        help="Path to the new PDF (omit to start the interactive wizard).",
    )
    p_reingest.add_argument(
        "--replace",
        default=None,
        help="Document name whose chunks are purged before ingesting.",
    )
    p_reingest.add_argument(
        "--full", action="store_true", help="Re-embed every chunk of the new PDF."
    )
    p_reingest.add_argument(
        "--label", default=None, help="Label for the timings.csv row."
    )
    p_reingest.add_argument(
        "--chunking",
        choices=STRATEGIES,
        default=None,
        help="Chunking strategy (default: paragraph, or prompt in a TTY).",
    )
    p_reingest.add_argument("--chunk-size", type=int, default=None)
    p_reingest.add_argument("--chunk-overlap", type=int, default=None)
    p_reingest.set_defaults(func=cmd_reingest)

    p_clean = sub.add_parser(
        "clean", help="Purge indexed documents whose PDF files are gone (ghosts)."
    )
    p_clean.add_argument(
        "--yes", action="store_true", help="Skip the confirmation prompt."
    )
    p_clean.set_defaults(func=cmd_clean)

    p_ask = sub.add_parser("ask", help="Ask a one-off question against the index.")
    p_ask.add_argument("query", help="The question to answer.")
    p_ask.set_defaults(func=cmd_ask)

    p_chat = sub.add_parser("chat", help="Start an interactive chat session.")
    p_chat.set_defaults(func=cmd_chat)

    p_compare = sub.add_parser(
        "compare", help="Render timing_comparison.png from timings.csv."
    )
    p_compare.add_argument(
        "--file",
        default=None,
        help="Chart only runs for documents whose name contains this substring.",
    )
    p_compare.set_defaults(func=cmd_compare)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
