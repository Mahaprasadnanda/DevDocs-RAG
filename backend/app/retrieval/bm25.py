"""
Pure-Python Okapi BM25 lexical retrieval over indexed ChunkRecords.

Zero external dependencies. Tokenization is tailored for developer documentation
(preserving technical identifiers while also indexing split sub-tokens).
"""
import math
import re
from collections import Counter
from typing import Dict, List, Optional, Sequence, Set, Tuple

# Matches alphanumeric tokens, including underscores, dots, slashes, or @-prefixes
_TOKEN_RE = re.compile(r"[@]?[A-Za-z0-9_]+(?:[./-][A-Za-z0-9_]+)*")
_SUBTOKEN_RE = re.compile(r"[A-Za-z0-9]+")

_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
    "has", "have", "he", "in", "is", "it", "its", "of", "on", "or", "that",
    "the", "to", "was", "were", "will", "with", "what", "when", "where",
    "which", "who", "how", "do", "does", "did", "can", "could", "should",
    "would", "i", "my", "we", "you", "your", "this", "these", "those",
})


def tokenize_technical_text(text: str) -> List[str]:
    """
    Tokenize technical text for BM25 lexical search.
    Emits normalized lowercase tokens and splits compound identifiers
    (e.g. `http.createServer`, `snake_case`) into sub-tokens as well.
    """
    if not text:
        return []
    tokens: List[str] = []
    for match in _TOKEN_RE.findall(text):
        lowered = match.lower().lstrip("@")
        if not lowered or lowered in _STOPWORDS:
            continue
        tokens.append(lowered)
        # Also emit sub-tokens if compound (contains ., /, -, or _)
        if any(sep in lowered for sep in (".", "/", "-", "_")):
            for sub in _SUBTOKEN_RE.findall(lowered):
                if sub and sub not in _STOPWORDS and sub != lowered:
                    tokens.append(sub)
    return tokens


class BM25Index:
    """In-memory Okapi BM25 index aligned 1:1 with VectorStore.metadata."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_freqs: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}
        self.doc_len: List[int] = []
        self.avgdl: float = 0.0
        self.term_freqs: List[Counter] = []
        self.num_docs: int = 0
        self._inverted: Dict[str, List[int]] = {}

    def build(self, metadata: Sequence[object]) -> None:
        """Build BM25 statistics from ChunkRecord metadata sequence."""
        self.doc_freqs = {}
        self.idf = {}
        self.doc_len = []
        self.term_freqs = []
        self._inverted = {}
        self.num_docs = len(metadata)

        if self.num_docs == 0:
            self.avgdl = 0.0
            return

        total_len = 0
        for idx, chunk in enumerate(metadata):
            heading = getattr(chunk, "section_heading", "") or ""
            text = getattr(chunk, "text", "") or ""
            # Weight section heading slightly by repeating it once
            combined = f"{heading} {text}" if heading else text
            tokens = tokenize_technical_text(combined)
            tf = Counter(tokens)
            self.term_freqs.append(tf)
            dl = len(tokens)
            self.doc_len.append(dl)
            total_len += dl

            for term in tf.keys():
                self.doc_freqs[term] = self.doc_freqs.get(term, 0) + 1
                self._inverted.setdefault(term, []).append(idx)

        self.avgdl = total_len / self.num_docs if self.num_docs > 0 else 0.0

        # Compute Okapi BM25 IDF with floor at 0
        for term, df in self.doc_freqs.items():
            # Standard Robertson-Sparck Jones IDF
            idf_val = math.log(1.0 + (self.num_docs - df + 0.5) / (df + 0.5))
            self.idf[term] = max(0.0, idf_val)

    def search(
        self,
        query: str,
        top_k: int = 10,
        allowed_indices: Optional[Set[int]] = None,
    ) -> List[Tuple[int, float]]:
        """
        Score and return top_k (chunk_index, bm25_score) pairs sorted descending.
        If allowed_indices is provided, restricts scoring to those indices.
        """
        if self.num_docs == 0 or top_k <= 0:
            return []

        q_tokens = tokenize_technical_text(query)
        if not q_tokens:
            return []

        scores: Dict[int, float] = {}
        avgdl = self.avgdl if self.avgdl > 0 else 1.0

        for term in q_tokens:
            if term not in self.idf:
                continue
            idf = self.idf[term]
            for doc_idx in self._inverted.get(term, ()):
                if allowed_indices is not None and doc_idx not in allowed_indices:
                    continue
                tf = self.term_freqs[doc_idx][term]
                dl = self.doc_len[doc_idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
                score = idf * (tf * (self.k1 + 1.0)) / denom if denom > 0 else 0.0
                scores[doc_idx] = scores.get(doc_idx, 0.0) + score

        if not scores:
            return []

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]
