from pathlib import Path

import pymupdf


def load_file(path: str | Path) -> list[dict]:
    """Extract and stitch all text from a PDF in document order.

    Some PDFs expose every rendered line as a separate PyMuPDF text block,
    rather than exposing actual paragraphs. Joining blocks and pages before
    chunking prevents lines or page breaks from becoming separate chunks.
    """
    path = Path(path)
    records = []
    with pymupdf.open(path) as doc:
        document_parts: list[str] = []
        page_ranges: list[tuple[int, int, int]] = []
        for page_num in range(doc.page_count):
            blocks = doc[page_num].get_text("blocks")
            page_parts = []
            for block in blocks:
                if len(block) < 7 or block[6] != 0:
                    continue
                text = block[4]
                if not isinstance(text, str):
                    continue
                text = text.strip()
                if text:
                    page_parts.append(" ".join(text.split()))
            if page_parts:
                page_text = " ".join(page_parts)
                if document_parts:
                    document_parts.append(" ")
                start = sum(len(part) for part in document_parts)
                document_parts.append(page_text)
                page_ranges.append((start, start + len(page_text), page_num + 1))
        if document_parts:
            records.append(
                {
                    "source": path.name,
                    "text": "".join(document_parts),
                    "_page_ranges": page_ranges,
                }
            )
    return records
