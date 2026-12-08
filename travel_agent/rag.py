
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

from .config import KNOWLEDGE_DIR, settings

TOKEN = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]")


def _is_cjk(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff"


def tokenize(text: str) -> list[str]:
    raw = TOKEN.findall(text.lower())
    grams = [a + b for a, b in zip(raw, raw[1:]) if _is_cjk(a) and _is_cjk(b)]
    return raw + grams


@dataclass
class Chunk:
    source: str
    title: str
    text: str


def _split_document(source: str, body: str) -> list[Chunk]:
    chunks: list[Chunk] = []
    title = source
    buf: list[str] = []
    for line in body.splitlines():
        if line.startswith("## "):
            if buf:
                chunks.append(Chunk(source, title, "\n".join(buf).strip()))
            title = line[3:].strip()
            buf = [line]
        elif line.startswith("# "):
            continue
        else:
            buf.append(line)
    if buf:
        chunks.append(Chunk(source, title, "\n".join(buf).strip()))
    return [c for c in chunks if c.text]


@lru_cache(maxsize=1)
def load_chunks() -> tuple[Chunk, ...]:
    if not KNOWLEDGE_DIR.exists():
        return ()
    chunks: list[Chunk] = []
    for path in sorted(KNOWLEDGE_DIR.glob("*.md")):
        chunks.extend(_split_document(path.stem, path.read_text(encoding="utf-8")))
    return tuple(chunks)


@lru_cache(maxsize=1)
def _index() -> tuple[dict[str, float], list[dict[str, float]], list[Chunk]]:
    chunks = load_chunks()
    if not chunks:
        return {}, [], []
    docs = [Counter(tokenize(c.title + " " + c.text)) for c in chunks]
    n = len(docs)
    df: Counter = Counter()
    for doc in docs:
        df.update(doc.keys())
    idf = {term: math.log((n + 1) / (freq + 1)) + 1.0 for term, freq in df.items()}
    vectors: list[dict[str, float]] = []
    for doc in docs:
        vec = {t: (1.0 + math.log(tf)) * idf[t] for t, tf in doc.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        vectors.append({t: v / norm for t, v in vec.items()})
    return idf, vectors, list(chunks)


def search_notes(query: str, top_k: int | None = None) -> list[dict]:
    idf, vectors, chunks = _index()
    if not vectors:
        return []
    k = top_k or settings.rag_top_k
    counts = Counter(tokenize(query))
    if not counts:
        return []
    qvec = {t: (1.0 + math.log(tf)) * idf.get(t, 0.0) for t, tf in counts.items()}
    norm = math.sqrt(sum(v * v for v in qvec.values())) or 1.0
    qvec = {t: v / norm for t, v in qvec.items() if v}

    scored: list[tuple[float, Chunk]] = []
    for vec, chunk in zip(vectors, chunks):
        score = sum(weight * vec.get(term, 0.0) for term, weight in qvec.items())
        if score >= settings.rag_min_score:
            scored.append((score, chunk))

    scored.sort(key=lambda x: -x[0])
    return [
        {"source": c.source, "title": c.title, "score": round(s, 3), "text": c.text[:400]}
        for s, c in scored[:k]
    ]
