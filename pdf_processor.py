"""PDF text extraction, chunking, and relevance retrieval using PyPDF."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from io import BytesIO
from typing import BinaryIO

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from config import (
    PDF_CHUNK_OVERLAP,
    PDF_CHUNK_SIZE,
    PDF_MAX_CHUNKS_PER_QUERY,
    PDF_MAX_FILE_SIZE_MB,
    PDF_MAX_SUMMARY_CHUNKS,
)

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
        "he", "in", "is", "it", "its", "of", "on", "or", "that", "the", "to",
        "was", "were", "will", "with", "this", "these", "those", "what", "when",
        "where", "which", "who", "why", "how", "can", "could", "should", "would",
        "about", "into", "through", "during", "before", "after", "above", "below",
        "between", "under", "again", "further", "then", "once", "here", "there",
        "all", "any", "both", "each", "few", "more", "most", "other", "some",
        "such", "no", "nor", "not", "only", "own", "same", "so", "than", "too",
        "very", "just", "explain", "summarize", "tell", "me", "pdf", "document",
        "chapter", "notes", "please", "give",
    }
)


class PDFProcessingError(Exception):
    """Raised when a PDF file cannot be validated or extracted."""


@dataclass
class PDFChunk:
    """Represents a single overlapping text chunk from a PDF."""

    index: int
    page_start: int
    page_end: int
    text: str


@dataclass
class ProcessedDocument:
    """Extracted and chunked PDF document representation."""

    doc_id: str
    filename: str
    page_count: int
    full_text: str
    chunks: list[PDFChunk] = field(default_factory=list)
    page_texts: list[tuple[int, str]] = field(default_factory=list)

    @property
    def char_count(self) -> int:
        return len(self.full_text)

    @property
    def chunk_count(self) -> int:
        return len(self.chunks)

    @property
    def preview_text(self) -> str:
        if len(self.full_text) <= 800:
            return self.full_text
        return self.full_text[:800].rstrip() + "..."


def _clean_text(text: str) -> str:
    """Normalize whitespace while preserving paragraph structure."""
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-zA-Z0-9_+#.-]{2,}", text.lower())
    return [t for t in tokens if t not in _STOPWORDS]


def chunk_pages(
    page_texts: list[tuple[int, str]],
    chunk_size: int = PDF_CHUNK_SIZE,
    overlap: int = PDF_CHUNK_OVERLAP,
) -> list[PDFChunk]:
    """Split extracted page texts into overlapping chunks with page provenance."""
    if not page_texts:
        return []

    chunks: list[PDFChunk] = []
    buffer = ""
    page_start = page_texts[0][0]
    page_end = page_texts[0][0]
    chunk_idx = 0

    for page_num, raw_text in page_texts:
        cleaned = _clean_text(raw_text)
        if not cleaned:
            continue
        tagged = f"[Page {page_num}]\n{cleaned}\n\n"

        if not buffer:
            page_start = page_num

        if len(buffer) + len(tagged) <= chunk_size:
            buffer += tagged
            page_end = page_num
            continue

        # Flush current buffer if non-empty, otherwise split the long page cleanly
        if buffer.strip():
            chunks.append(
                PDFChunk(
                    index=chunk_idx,
                    page_start=page_start,
                    page_end=page_end,
                    text=buffer.strip(),
                )
            )
            chunk_idx += 1
            tail = buffer[-overlap:] if overlap > 0 else ""
            buffer = tail + tagged
            page_start = page_num
            page_end = page_num
        else:
            buffer = tagged
            page_end = page_num

        # Handle unusually dense single pages exceeding chunk_size
        while len(buffer) > chunk_size:
            split_at = buffer.rfind("\n", 0, chunk_size)
            if split_at < int(chunk_size * 0.5):
                split_at = buffer.rfind(" ", 0, chunk_size)
            if split_at < int(chunk_size * 0.4):
                split_at = chunk_size

            piece = buffer[:split_at].strip()
            if piece:
                chunks.append(
                    PDFChunk(
                        index=chunk_idx,
                        page_start=page_start,
                        page_end=page_end,
                        text=piece,
                    )
                )
                chunk_idx += 1

            step_back = max(0, split_at - overlap)
            remainder = buffer[step_back:].strip()
            if len(remainder) >= len(buffer):
                # Safety guard against zero-progress split
                remainder = buffer[split_at:].strip()
            buffer = remainder
            page_start = page_num

    if buffer.strip():
        chunks.append(
            PDFChunk(
                index=chunk_idx,
                page_start=page_start,
                page_end=page_end,
                text=buffer.strip(),
            )
        )

    return chunks


def extract_pdf(
    file_obj: BinaryIO | bytes,
    filename: str = "uploaded.pdf",
) -> ProcessedDocument:
    """Validate and extract text and chunks from an uploaded PDF."""
    if not filename.lower().endswith(".pdf"):
        raise PDFProcessingError(
            f"Unsupported file format for '{filename}'. Please upload a valid .pdf file."
        )

    raw_bytes = file_obj if isinstance(file_obj, bytes) else file_obj.read()
    if not raw_bytes:
        raise PDFProcessingError(f"The uploaded file '{filename}' is empty (0 bytes).")

    max_bytes = PDF_MAX_FILE_SIZE_MB * 1024 * 1024
    if len(raw_bytes) > max_bytes:
        raise PDFProcessingError(
            f"'{filename}' exceeds the {PDF_MAX_FILE_SIZE_MB} MB size limit."
        )

    try:
        reader = PdfReader(BytesIO(raw_bytes))
        if reader.is_encrypted:
            try:
                decrypt_result = reader.decrypt("")
                if decrypt_result == 0:
                    raise PDFProcessingError(
                        f"'{filename}' is password-protected and cannot be read."
                    )
            except Exception as exc:
                raise PDFProcessingError(
                    f"'{filename}' is encrypted or locked and cannot be extracted."
                ) from exc

        page_count = len(reader.pages)
        if page_count == 0:
            raise PDFProcessingError(f"'{filename}' contains zero pages.")

        page_texts: list[tuple[int, str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            cleaned = _clean_text(text)
            if cleaned:
                page_texts.append((idx, cleaned))
    except PDFProcessingError:
        raise
    except PdfReadError as exc:
        raise PDFProcessingError(
            f"Could not parse '{filename}'. The PDF appears corrupted or malformed."
        ) from exc
    except Exception as exc:
        raise PDFProcessingError(
            f"Unexpected error while reading '{filename}': {exc}"
        ) from exc

    if not page_texts:
        raise PDFProcessingError(
            f"No selectable text was found in '{filename}'. "
            "It may be a scanned image-only PDF without an embedded text layer."
        )

    full_text = "\n\n".join(f"[Page {p}]\n{txt}" for p, txt in page_texts)
    chunks = chunk_pages(page_texts)
    doc_id = hashlib.sha256(raw_bytes).hexdigest()[:16]

    return ProcessedDocument(
        doc_id=doc_id,
        filename=filename,
        page_count=page_count,
        full_text=full_text,
        chunks=chunks,
        page_texts=page_texts,
    )


def retrieve_relevant_chunks(
    doc: ProcessedDocument,
    query: str,
    top_k: int = PDF_MAX_CHUNKS_PER_QUERY,
) -> list[PDFChunk]:
    """Select the most relevant chunks for a user question using TF-IDF / BM25-like scoring."""
    if not doc.chunks:
        return []
    if len(doc.chunks) <= top_k:
        return list(doc.chunks)

    query_tokens = _tokenize(query)
    if not query_tokens:
        return doc.chunks[:top_k]

    chunk_tokens_list = [_tokenize(c.text) for c in doc.chunks]
    doc_freq: Counter[str] = Counter()
    for tokens in chunk_tokens_list:
        doc_freq.update(set(tokens))

    num_chunks = len(doc.chunks)
    scored: list[tuple[float, int, PDFChunk]] = []

    for chunk, tokens in zip(doc.chunks, chunk_tokens_list):
        if not tokens:
            scored.append((0.0, chunk.index, chunk))
            continue
        tf_counts = Counter(tokens)
        norm = math.sqrt(len(tokens)) or 1.0
        score = 0.0
        for q_tok in query_tokens:
            tf = tf_counts.get(q_tok, 0)
            if tf > 0:
                idf = math.log((num_chunks + 1) / (doc_freq[q_tok] + 1)) + 1.0
                score += (1.0 + math.log(tf)) * idf
        score /= norm

        # Slight boost for exact phrase / substring match
        if query.strip().lower() in chunk.text.lower():
            score += 2.0

        scored.append((score, chunk.index, chunk))

    scored.sort(key=lambda item: (-item[0], item[1]))
    top_chunks = [item[2] for item in scored[:top_k] if item[0] > 0.0]
    if not top_chunks:
        # Fallback to evenly spaced chunks when query terms are broad (e.g. "overview")
        return sample_representative_chunks(doc, max_chunks=top_k)

    # Restore document reading order for coherent tutor context
    top_chunks.sort(key=lambda c: c.index)
    return top_chunks


def sample_representative_chunks(
    doc: ProcessedDocument,
    max_chunks: int = PDF_MAX_SUMMARY_CHUNKS,
) -> list[PDFChunk]:
    """Evenly sample chunks across the entire document for broad summarization/topic tasks."""
    total = len(doc.chunks)
    if total <= max_chunks:
        return list(doc.chunks)
    if max_chunks <= 1:
        return [doc.chunks[0]]

    indices = sorted(
        {round(i * (total - 1) / (max_chunks - 1)) for i in range(max_chunks)}
    )
    return [doc.chunks[i] for i in indices]


def format_chunks_for_prompt(chunks: list[PDFChunk]) -> str:
    """Format selected PDF chunks into clearly labeled excerpts."""
    if not chunks:
        return ""
    blocks = []
    for chunk in chunks:
        page_label = (
            f"Page {chunk.page_start}"
            if chunk.page_start == chunk.page_end
            else f"Pages {chunk.page_start}-{chunk.page_end}"
        )
        blocks.append(
            f"--- Excerpt {chunk.index + 1} ({page_label}) ---\n{chunk.text}"
        )
    return "\n\n".join(blocks)
