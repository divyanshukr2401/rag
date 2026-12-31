import hashlib
import re
from collections import Counter
from math import sqrt
from typing import Callable, Literal

from config import CHUNK_OVERLAP, CHUNK_SIZE

ChunkStrategy = Literal["paragraph", "recursive", "semantic", "fixed"]
Embedder = Callable[[list[str]], list[list[float]]]
PageRange = tuple[int, int, int]

STRATEGIES: tuple[ChunkStrategy, ...] = (
    "paragraph",
    "recursive",
    "semantic",
    "fixed",
)
SEMANTIC_THRESHOLD = 0.55
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def _split_long_paragraph(text: str, max_chars: int, overlap: int) -> list[str]:
    if overlap <= 0:
        pieces: list[str] = []
        current: list[str] = []
        current_len = 0
        for word in text.split():
            extra = len(word) if not current else 1 + len(word)
            if current and current_len + extra > max_chars:
                pieces.append(" ".join(current))
                current, current_len = [word], len(word)
            else:
                current.append(word)
                current_len += extra
        if current:
            pieces.append(" ".join(current))
        return pieces
    step = max(1, max_chars - overlap)
    pieces = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= len(text):
            break
        start += step
    return pieces


def _recursive_split(text: str, max_chars: int, overlap: int) -> list[str]:
    if len(text) <= max_chars:
        return [text.strip()]
    for separator in ("\n\n", "\n", ". ", " ", ""):
        parts = text.split(separator) if separator else list(text)
        if len(parts) == 1:
            continue
        chunks: list[str] = []
        current = ""
        for part in parts:
            candidate = part if not current else current + separator + part
            if current and len(candidate) > max_chars:
                chunks.extend(_split_long_paragraph(current, max_chars, overlap))
                current = part
            else:
                current = candidate
        if current:
            chunks.extend(_split_long_paragraph(current, max_chars, overlap))
        return [chunk for chunk in chunks if chunk]
    return _split_long_paragraph(text, max_chars, overlap)


def _cosine(left: list[float], right: list[float]) -> float:
    numerator = sum(a * b for a, b in zip(left, right))
    left_norm = sqrt(sum(value * value for value in left))
    right_norm = sqrt(sum(value * value for value in right))
    return numerator / (left_norm * right_norm) if left_norm and right_norm else 0.0


def _semantic_split(
    text: str,
    max_chars: int,
    overlap: int,
    embedder: Embedder,
) -> list[str]:
    sentences = [sentence.strip() for sentence in _SENTENCE_RE.split(text) if sentence.strip()]
    if len(sentences) < 2:
        return _split_long_paragraph(text, max_chars, overlap)
    embeddings = embedder(sentences)
    chunks: list[str] = []
    current = sentences[0]
    for sentence, previous_embedding, embedding in zip(
        sentences[1:], embeddings, embeddings[1:]
    ):
        boundary = _cosine(previous_embedding, embedding) < SEMANTIC_THRESHOLD
        if boundary or len(current) + 1 + len(sentence) > max_chars:
            chunks.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}"
    if current:
        chunks.append(current)
    if overlap:
        return _apply_overlap(chunks, overlap, max_chars)
    return chunks


def _apply_overlap(chunks: list[str], overlap: int, max_chars: int) -> list[str]:
    if overlap <= 0 or len(chunks) < 2:
        return chunks
    result = [chunks[0]]
    for chunk in chunks[1:]:
        previous_tail = result[-1][-overlap:].strip()
        candidate = f"{previous_tail} {chunk}".strip()
        result.append(candidate if len(candidate) <= max_chars else chunk)
    return result


def _pieces_for(
    text: str,
    strategy: ChunkStrategy,
    max_chars: int,
    overlap: int,
    embedder: Embedder | None,
) -> list[str]:
    if strategy == "paragraph":
        return (
            [text]
            if len(text) <= max_chars
            else _split_long_paragraph(text, max_chars, overlap)
        )
    if strategy == "fixed":
        return _split_long_paragraph(text, max_chars, overlap)
    if strategy == "recursive":
        return _recursive_split(text, max_chars, overlap)
    if embedder is None:
        raise ValueError("semantic chunking requires an embedding function")
    return _semantic_split(text, max_chars, overlap, embedder)


def _page_for_piece(
    record: dict, text: str, piece: str, search_from: int
) -> tuple[str | int, int]:
    start = text.find(piece, search_from)
    if start < 0:
        start = search_from
    end = start + len(piece)
    ranges: list[PageRange] = record.get("_page_ranges", [])
    pages = [page for range_start, range_end, page in ranges if start < range_end and end > range_start]
    if not pages:
        pages = [record.get("page", 1)]
    page_label: str | int = pages[0] if len(pages) == 1 else f"{pages[0]}-{pages[-1]}"
    return page_label, start + len(piece)


def chunk_records(
    records: list[dict],
    strategy: ChunkStrategy = "paragraph",
    max_chars: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
    embedder: Embedder | None = None,
) -> list[dict]:
    """Split loaded records using the selected strategy and stable IDs."""
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown chunking strategy: {strategy}")
    if max_chars <= 0 or overlap < 0 or overlap >= max_chars:
        raise ValueError("chunk size must be positive and overlap must be smaller than size")

    chunks: list[dict] = []
    seen: Counter = Counter()
    for record in records:
        search_from = 0
        for paragraph in record["text"].split("\n\n"):
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            pieces = _pieces_for(paragraph, strategy, max_chars, overlap, embedder)
            for piece in pieces:
                piece = piece.strip()
                page, search_from = _page_for_piece(
                    record, record["text"], piece, search_from
                )
                occurrence = seen[(record["source"], piece)]
                seen[(record["source"], piece)] += 1
                chunk_id = hashlib.blake2b(
                    f"{record['source']}:{strategy}:{max_chars}:{overlap}:"
                    f"{occurrence}:{piece}".encode("utf-8"),
                    digest_size=16,
                ).hexdigest()
                chunks.append(
                    {
                        "id": chunk_id,
                        "text": piece,
                        "meta": {
                            "source": record["source"],
                            "page": page,
                            "chunking": strategy,
                            "chunk_size": max_chars,
                            "chunk_overlap": overlap,
                        },
                    }
                )
    return chunks
