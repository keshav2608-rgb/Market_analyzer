"""Document chunking strategies (Phase 5 baseline + Phase 7 experiments)."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class ChunkDraft:
    chunk_index: int
    text: str
    char_start: int
    char_end: int
    strategy: str
    token_estimate: int
    content_hash: str
    parent_text: str | None = None


def _make_chunk(
    index: int,
    text: str,
    start: int,
    end: int,
    strategy: str,
    *,
    parent_text: str | None = None,
) -> ChunkDraft:
    cleaned = text.strip()
    return ChunkDraft(
        chunk_index=index,
        text=cleaned,
        char_start=start,
        char_end=end,
        strategy=strategy,
        token_estimate=max(1, len(cleaned) // 4),
        content_hash=hashlib.sha256(cleaned.encode()).hexdigest(),
        parent_text=parent_text.strip() if parent_text else None,
    )


def _recursive_split(text: str, chunk_size: int, separators: tuple[str, ...]) -> list[str]:
    """Split text recursively using ordered separators, falling back to fixed window."""
    if len(text) <= chunk_size or not separators:
        if len(text) <= chunk_size:
            return [text.strip()] if text.strip() else []
        return [
            text[i : i + chunk_size].strip()
            for i in range(0, len(text), chunk_size)
            if text[i : i + chunk_size].strip()
        ]

    sep = separators[0]
    parts = _SENTENCE_RE.split(text) if sep == "SENT" else text.split(sep)
    if len(parts) <= 1:
        return _recursive_split(text, chunk_size, separators[1:])

    joiner = " " if sep == "SENT" else sep
    pieces: list[str] = []
    buf = ""
    for part in parts:
        p = part.strip()
        if not p:
            continue
        candidate = f"{buf}{joiner}{p}" if buf else p
        if len(candidate) <= chunk_size:
            buf = candidate
        else:
            if buf:
                pieces.append(buf)
            if len(p) <= chunk_size:
                buf = p
            else:
                pieces.extend(_recursive_split(p, chunk_size, separators[1:]))
                buf = ""
    if buf:
        pieces.append(buf)
    return pieces


def chunk_article(
    title: str,
    content: str,
    *,
    strategy: str = "title_plus_fixed",
    chunk_size: int = 600,
    overlap: int = 100,
) -> list[ChunkDraft]:
    """Chunk an article while optionally prefixing the headline for retrieval context.

    Supported strategies:
      - `title_plus_fixed`: headline prefixed, sliding character window over content
      - `sentence`: groups whole sentences up to `chunk_size` chars
      - `recursive`: paragraph -> line -> sentence -> space recursive split
      - `parent_child`: small child chunks indexed for retrieval, full article as parent_text
      - `full_article`: single chunk per article (baseline for short RSS excerpts)
    """
    clean_title = title.strip()
    clean_content = content.strip()
    prefix = f"{clean_title}\n" if clean_title else ""

    if not clean_content or strategy == "full_article":
        body = f"{prefix}{clean_content}".strip()
        if not body:
            return []
        return [_make_chunk(0, body, 0, len(body), strategy)]

    if strategy == "recursive":
        pieces = _recursive_split(clean_content, chunk_size, ("\n\n", "\n", "SENT", " "))
        out: list[ChunkDraft] = []
        cursor = 0
        for piece in pieces:
            pos = clean_content.find(piece, cursor)
            start = pos if pos >= 0 else cursor
            end = start + len(piece)
            cursor = end
            out.append(_make_chunk(len(out), f"{prefix}{piece}", start, end, strategy))
        return out

    if strategy == "parent_child":
        parent = f"{prefix}{clean_content}".strip()
        child_size = max(160, min(chunk_size, 320))
        pieces = _recursive_split(clean_content, child_size, ("\n\n", "\n", "SENT", " "))
        out = []
        cursor = 0
        for piece in pieces:
            pos = clean_content.find(piece, cursor)
            start = pos if pos >= 0 else cursor
            end = start + len(piece)
            cursor = end
            out.append(
                _make_chunk(len(out), f"{prefix}{piece}", start, end, strategy, parent_text=parent)
            )
        return out

    if strategy == "sentence":
        sentences = [s.strip() for s in _SENTENCE_RE.split(clean_content) if s.strip()]
        chunks: list[ChunkDraft] = []
        buf: list[str] = []
        buf_len = 0
        cursor = 0
        chunk_start = 0
        for sent in sentences:
            if buf and buf_len + len(sent) + 1 > chunk_size:
                joined = " ".join(buf)
                text = f"{prefix}{joined}"
                chunks.append(_make_chunk(len(chunks), text, chunk_start, cursor, strategy))
                buf = [sent]
                buf_len = len(sent)
                chunk_start = cursor
            else:
                buf.append(sent)
                buf_len += len(sent) + 1
            cursor += len(sent) + 1
        if buf:
            joined = " ".join(buf)
            chunks.append(
                _make_chunk(len(chunks), f"{prefix}{joined}", chunk_start, cursor, strategy)
            )
        return chunks

    # Default: title_plus_fixed sliding window
    if len(clean_content) <= chunk_size:
        full = f"{prefix}{clean_content}".strip()
        return [_make_chunk(0, full, 0, len(clean_content), strategy)]

    step = max(1, chunk_size - overlap)
    chunks = []
    pos = 0
    while pos < len(clean_content):
        end = min(len(clean_content), pos + chunk_size)
        piece = clean_content[pos:end].strip()
        if piece:
            chunks.append(_make_chunk(len(chunks), f"{prefix}{piece}", pos, end, strategy))
        if end >= len(clean_content):
            break
        pos += step
    return chunks
