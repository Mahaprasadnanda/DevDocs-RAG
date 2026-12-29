import logging
import math
import time
from typing import Dict, List, Optional, Set, Tuple
from app.retrieval.models import RetrievalResult
from app.retrieval.bm25 import BM25Index
from app.vector_store.embeddings import EmbeddingService
from app.vector_store.index import VectorStore
from app.core.config import settings

from app.retrieval.tech_detector import detect_technology
from app.ingestion.registry import get_technology_config

logger = logging.getLogger(__name__)


class IndexUnavailableError(Exception):
    pass


VALID_RETRIEVAL_MODES = ("semantic", "bm25", "hybrid")


class RetrievalService:
    def __init__(self):
        self.embedder = EmbeddingService(settings.EMBEDDING_MODEL_NAME)
        self.store = VectorStore(settings.INDEX_OUTPUT_DIR)
        self.bm25 = BM25Index()
        self._is_loaded = False
        self._bm25_built = False

    def _ensure_loaded(self):
        if not self._is_loaded:
            try:
                self.store.load()
                self._is_loaded = True
                self._bm25_built = False
            except FileNotFoundError as e:
                logger.error(f"Failed to load index: {e}")
                raise IndexUnavailableError("Vector index is missing or incomplete.")
            except Exception as e:
                logger.error(f"Error loading index: {e}")
                raise IndexUnavailableError(f"Vector index could not be loaded: {e}")

    def _ensure_bm25(self):
        self._ensure_loaded()
        if not self._bm25_built:
            self.bm25.build(self.store.metadata)
            self._bm25_built = True

    def _resolve_target_techs(self, query: str, technology: Optional[str]) -> Optional[List[str]]:
        if technology and technology.strip().lower() not in ["auto", "all"]:
            cfg = get_technology_config(technology.strip())
            if cfg:
                return [cfg.tech_id]
            return [technology.strip().lower()]
        elif technology is not None and technology.strip().lower() == "auto":
            detected = detect_technology(query=query)
            if detected:
                return detected
        return None

    def _get_allowed_indices(
        self, target_techs: Optional[List[str]], version: Optional[str]
    ) -> Optional[Set[int]]:
        if not target_techs and not version:
            return None
        allowed: Set[int] = set()
        for idx, chunk in enumerate(self.store.metadata):
            chunk_tech = getattr(chunk, "technology", "fastapi")
            chunk_ver = getattr(chunk, "doc_version", None)
            if target_techs and chunk_tech not in target_techs:
                continue
            if version and chunk_ver and chunk_ver.lower() != version.lower():
                continue
            allowed.add(idx)
        return allowed

    def _build_result(self, idx: int, score: float) -> RetrievalResult:
        chunk = self.store.metadata[idx]
        return RetrievalResult(
            chunk_id=chunk.chunk_id,
            text=chunk.text,
            source_url=chunk.source_url,
            document_id=chunk.document_id,
            section_title=chunk.section_heading,
            score=score,
            technology=getattr(chunk, "technology", "fastapi"),
            doc_version=getattr(chunk, "doc_version", None),
            ecosystem_component=getattr(chunk, "ecosystem_component", None),
        )

    def retrieve(
        self,
        query: str,
        top_k: int = 8,
        min_score: Optional[float] = None,
        technology: Optional[str] = None,
        version: Optional[str] = None,
        retrieval_mode: str = "semantic",
        rrf_k: int = 60,
        bm25_min_score: Optional[float] = None,
    ) -> List[RetrievalResult]:
        results, _ = self.retrieve_with_stats(
            query=query,
            top_k=top_k,
            min_score=min_score,
            technology=technology,
            version=version,
            retrieval_mode=retrieval_mode,
            rrf_k=rrf_k,
            bm25_min_score=bm25_min_score,
        )
        return results

    def retrieve_with_stats(
        self,
        query: str,
        top_k: int = 8,
        min_score: Optional[float] = None,
        technology: Optional[str] = None,
        version: Optional[str] = None,
        retrieval_mode: str = "semantic",
        rrf_k: int = 60,
        bm25_min_score: Optional[float] = None,
    ) -> Tuple[List[RetrievalResult], Dict[str, float]]:
        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        if retrieval_mode not in VALID_RETRIEVAL_MODES:
            raise ValueError(
                f"Invalid retrieval_mode '{retrieval_mode}'. Must be one of {VALID_RETRIEVAL_MODES}."
            )

        if rrf_k <= 0:
            raise ValueError("rrf_k must be a positive integer.")

        if min_score is not None and (min_score < 0.0 or min_score > 1.0):
            raise ValueError("min_score (semantic similarity threshold) must be between 0.0 and 1.0.")

        if bm25_min_score is not None and bm25_min_score < 0.0:
            raise ValueError("bm25_min_score must be non-negative.")

        t_total_start = time.perf_counter()
        self._ensure_loaded()

        if self.store.index is None or self.store.index.ntotal == 0:
            return [], {"embed_ms": 0.0, "search_ms": 0.0, "total_ms": 0.0}

        threshold = min_score if min_score is not None else settings.RETRIEVAL_MIN_SCORE
        bm25_threshold = bm25_min_score if bm25_min_score is not None else 0.0
        target_techs = self._resolve_target_techs(query, technology)
        query_text = query.strip()

        embed_ms = 0.0
        search_ms = 0.0

        # Pure BM25 lexical retrieval (never applies semantic cosine threshold)
        if retrieval_mode == "bm25":
            self._ensure_bm25()
            allowed = self._get_allowed_indices(target_techs, version)
            t_s = time.perf_counter()
            bm25_hits = self.bm25.search(query_text, top_k=top_k, allowed_indices=allowed)
            search_ms = (time.perf_counter() - t_s) * 1000.0
            results = []
            for idx, score in bm25_hits:
                if score < bm25_threshold:
                    continue
                results.append(self._build_result(idx, float(score)))
            total_ms = (time.perf_counter() - t_total_start) * 1000.0
            return results, {
                "embed_ms": 0.0,
                "search_ms": round(search_ms, 3),
                "total_ms": round(total_ms, 3),
            }

        # Semantic search (used by both 'semantic' and 'hybrid')
        if target_techs or version or retrieval_mode == "hybrid":
            k_search = min(max(top_k * 6, 60), self.store.index.ntotal)
        else:
            k_search = min(top_k, self.store.index.ntotal)

        t_e = time.perf_counter()
        query_embedding = self.embedder.encode([query_text], batch_size=1)
        embed_ms = (time.perf_counter() - t_e) * 1000.0

        t_s = time.perf_counter()
        distances, indices = self.store.index.search(query_embedding, k_search)
        search_ms = (time.perf_counter() - t_s) * 1000.0

        num_candidates = min(k_search, len(indices[0]))
        semantic_candidates: List[Tuple[int, float]] = []
        max_filtered_sem_score: Optional[float] = None

        for i in range(num_candidates):
            idx = int(indices[0][i])
            score = float(distances[0][i])

            if idx == -1 or idx < 0 or idx >= len(self.store.metadata):
                if idx != -1:
                    logger.warning(f"Invalid FAISS index returned: {idx}")
                continue
            if not math.isfinite(score):
                logger.warning(f"Invalid FAISS score returned: {score}")
                continue

            chunk = self.store.metadata[idx]
            chunk_tech = getattr(chunk, "technology", "fastapi")
            chunk_ver = getattr(chunk, "doc_version", None)

            if target_techs and chunk_tech not in target_techs:
                continue
            if version and chunk_ver and chunk_ver.lower() != version.lower():
                continue

            if max_filtered_sem_score is None or score > max_filtered_sem_score:
                max_filtered_sem_score = score

            if threshold is not None and score < threshold:
                logger.debug(f"Filtered chunk {idx} with score {score:.3f} below threshold {threshold}")
                continue

            semantic_candidates.append((idx, score))

        if retrieval_mode == "semantic":
            results = [self._build_result(idx, score) for idx, score in semantic_candidates[:top_k]]
            total_ms = (time.perf_counter() - t_total_start) * 1000.0
            return results, {
                "embed_ms": round(embed_ms, 3),
                "search_ms": round(search_ms, 3),
                "total_ms": round(total_ms, 3),
            }

        # Hybrid mode: Reciprocal Rank Fusion (RRF) of semantic + BM25
        # Respect semantic relevance gating: if even the best semantic match is below threshold, abstain.
        if threshold is not None and (max_filtered_sem_score is None or max_filtered_sem_score < threshold):
            total_ms = (time.perf_counter() - t_total_start) * 1000.0
            return [], {
                "embed_ms": round(embed_ms, 3),
                "search_ms": round(search_ms, 3),
                "total_ms": round(total_ms, 3),
            }

        self._ensure_bm25()
        allowed = self._get_allowed_indices(target_techs, version)
        t_b = time.perf_counter()
        bm25_candidates = [
            (idx, score)
            for idx, score in self.bm25.search(query_text, top_k=k_search, allowed_indices=allowed)
            if score >= bm25_threshold
        ]
        search_ms += (time.perf_counter() - t_b) * 1000.0

        rrf_scores: Dict[int, float] = {}
        for rank, (idx, _) in enumerate(semantic_candidates, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)

        for rank, (idx, _) in enumerate(bm25_candidates, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)

        fused_ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        results = [self._build_result(idx, rrf_score) for idx, rrf_score in fused_ranked]
        total_ms = (time.perf_counter() - t_total_start) * 1000.0
        return results, {
            "embed_ms": round(embed_ms, 3),
            "search_ms": round(search_ms, 3),
            "total_ms": round(total_ms, 3),
        }

    def get_indexed_technologies(self) -> List[str]:
        """Returns list of unique technologies currently present in the vector store."""
        self._ensure_loaded()
        techs = set()
        for c in self.store.metadata:
            techs.add(getattr(c, "technology", "fastapi"))
        return sorted(list(techs))


retrieval_service = RetrievalService()
