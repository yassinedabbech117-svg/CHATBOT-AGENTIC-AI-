"""Extract PDFs into page-aware token chunks and build the semantic index."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pymupdf
from sentence_transformers import SentenceTransformer

from app.config import get_settings

CHUNK_SIZE = 300
CHUNK_OVERLAP = 50
CHUNK_STRIDE = CHUNK_SIZE - CHUNK_OVERLAP


def page_text(page: pymupdf.Page) -> str:
    """Join layout blocks for a page so headings stay with nearby page content."""
    blocks: list[str] = []
    for block in page.get_text("blocks", sort=True):
        if len(block) < 5 or not block[4].strip():
            continue
        text = block[4].replace("\u00ad", "")
        text = re.sub(r"\s+", " ", text).strip()
        if text:
            blocks.append(text)
    return "\n\n".join(blocks)


def chunk_document(
    pages: list[tuple[int, str]],
    tokenizer,
    source: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[dict]:
    """Create fixed-token windows across the PDF while tracking covered pages."""
    token_ids: list[int] = []
    page_spans: list[tuple[int, int, int]] = []
    separator = tokenizer.encode("\n\n", add_special_tokens=False)
    for page_number, text in pages:
        page_tokens = tokenizer.encode(text, add_special_tokens=False)
        if not page_tokens:
            continue
        if token_ids and separator:
            token_ids.extend(separator)
        page_start = len(token_ids)
        token_ids.extend(page_tokens)
        page_spans.append((page_number, page_start, len(token_ids)))

    if not token_ids:
        return []

    stride = chunk_size - overlap
    if stride <= 0:
        raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")

    chunks: list[dict] = []
    for start in range(0, len(token_ids), stride):
        end = min(start + chunk_size, len(token_ids))
        covered_pages = [
            page_number
            for page_number, page_start, page_end in page_spans
            if page_start < end and page_end > start
        ]
        if not covered_pages:
            if end == len(token_ids):
                break
            continue
        snippet = tokenizer.decode(
            token_ids[start:end],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        ).strip()
        if snippet:
            chunks.append(
                {
                    "id": f"{Path(source).stem}:tokens:{start}-{end}",
                    "source": source,
                    "page": covered_pages[0],
                    "end_page": covered_pages[-1],
                    "pages": covered_pages,
                    "text": snippet,
                    "token_start": start,
                    "token_end": end,
                    "token_count": end - start,
                }
            )
        if end == len(token_ids):
            break
    return chunks


def extract_chunks(pdf_dir: Path, tokenizer) -> list[dict]:
    files = sorted(pdf_dir.glob("*.pdf"))
    if not files:
        raise FileNotFoundError(f"No PDF files found in {pdf_dir}")

    chunks: list[dict] = []
    for pdf_path in files:
        document = pymupdf.open(pdf_path)
        pages: list[tuple[int, str]] = []
        for page_number, page in enumerate(document, start=1):
            text = page_text(page)
            if text:
                pages.append((page_number, text))
        document.close()
        chunks.extend(chunk_document(pages, tokenizer, pdf_path.name))

    if not chunks:
        raise ValueError("No readable text was extracted from the PDF files.")
    return chunks


def build_index() -> None:
    settings = get_settings()
    print(f"Loading embedding model: {settings.embedding_model}")
    model = SentenceTransformer(
        settings.embedding_model,
        local_files_only=settings.local_embeddings_only,
    )
    tokenizer = model[0].tokenizer

    # The embedding model must not truncate the requested 300 content tokens.
    required_length = CHUNK_SIZE + tokenizer.num_special_tokens_to_add(pair=False)
    transformer = model[0]
    max_positions = getattr(transformer.auto_model.config, "max_position_embeddings", 512)
    if required_length > max_positions:
        raise ValueError(
            f"The embedding model supports at most {max_positions} positions, but "
            f"{required_length} are needed for {CHUNK_SIZE}-token chunks. Choose a model "
            "with a larger context window."
        )
    model.max_seq_length = max(model.max_seq_length, required_length)

    print(f"Reading PDFs from: {settings.pdf_dir}")
    chunks = extract_chunks(settings.pdf_dir, tokenizer)
    print(
        f"Created {len(chunks):,} chunks ({CHUNK_SIZE} tokens, "
        f"{CHUNK_OVERLAP} token overlap). Embedding..."
    )
    embeddings = model.encode(
        [chunk["text"] for chunk in chunks],
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    settings.index_dir.mkdir(parents=True, exist_ok=True)
    with (settings.index_dir / "chunks.json").open("w", encoding="utf-8") as stream:
        json.dump(chunks, stream, ensure_ascii=False)
    np.save(settings.index_dir / "embeddings.npy", embeddings)
    (settings.index_dir / "manifest.json").write_text(
        json.dumps(
            {
                "embedding_model": settings.embedding_model,
                "chunk_count": len(chunks),
                "chunk_size_tokens": CHUNK_SIZE,
                "chunk_overlap_tokens": CHUNK_OVERLAP,
                "pdfs": [path.name for path in sorted(settings.pdf_dir.glob("*.pdf"))],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Index written to: {settings.index_dir}")


if __name__ == "__main__":
    build_index()
