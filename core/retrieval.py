"""
Vector-only retrieval: FAISS search + episode-diversity reranking.
Graph expansion removed; story mode only.
"""

import re
import numpy as np
import faiss

from utils.loaders import load_embeddings, load_faiss_index, load_metadata
from config import (
    VECTOR_TOP_K,
    FINAL_TOP_K,
    SIMILARITY_THRESHOLD,
)


class HybridRetriever:
    """
    FAISS vector retrieval with episode-diversity reranking.

    Pipeline:
    1. Clean and normalise the query string.
    2. Short-circuit routing for episode-listing or direct episode lookups.
    3. FAISS vector search (wider internal net).
    4. Score-decay reranking for episode diversity.
    5. Return top chunks (capped at FINAL_TOP_K).
    """

    def __init__(self):
        self.embeddings: np.ndarray = load_embeddings()
        self.index: faiss.Index = load_faiss_index()
        self.metadata: list[dict] = load_metadata()

        print(
            f"[Retriever Init] Embeddings: {self.embeddings.shape[0]}, "
            f"Index: {self.index.ntotal}, Metadata: {len(self.metadata)}"
        )

        self.unique_episodes = sorted(
            set(m["episode_id"] for m in self.metadata)
        )
        print(f"[Retriever Init] Unique episodes: {len(self.unique_episodes)}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def retrieve(
        self,
        query_embedding: np.ndarray,
        query_text: str = "",
    ) -> list[dict]:
        """Run the full retrieval pipeline and return ranked chunks."""

        cleaned_text = self._clean_query(query_text)
        query_lower = cleaned_text.lower()

        # --- Short-circuit: episode listing ---
        list_triggers = [
            "what episodes", "list episodes", "list all episodes",
            "available episodes", "show all episodes", "show episodes",
            "all episodes", "which episodes",
        ]
        is_listing = any(t in query_lower for t in list_triggers) or (
            query_lower.strip().startswith("list") and "episode" in query_lower
        )
        if is_listing:
            print(f"[Retrieval] Episode listing query: '{query_text}'")
            return self._handle_meta_episode_query()

        # --- Short-circuit: direct episode name/number match ---
        episode_hits = self._find_by_episode_name(cleaned_text)
        if episode_hits:
            unique_eps = {r["episode_id"] for r in episode_hits}
            if len(unique_eps) == 1:
                episode_hits.sort(key=lambda x: x["score"], reverse=True)
                limited = episode_hits[:5]
                print(
                    f"[Retrieval] Single-episode query: "
                    f"{list(unique_eps)[0]}, returning {len(limited)} chunks"
                )
                return limited
            return self._rerank(episode_hits)

        # --- Vector search ---
        internal_k = max(VECTOR_TOP_K * 3, 20)
        results = self._vector_search(query_embedding, top_k=internal_k)

        # --- Rerank for diversity ---
        final = self._rerank(results)

        episode_dist: dict[str, int] = {}
        for r in final:
            episode_dist[r["episode_id"]] = episode_dist.get(r["episode_id"], 0) + 1
        print(
            f"[Retrieval] Returning {len(final)} chunks from "
            f"{len(episode_dist)} episodes: {episode_dist}"
        )
        return final

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _clean_query(self, query_text: str) -> str:
        """Strip metadata noise and enumeration artefacts from the query."""
        if not query_text:
            return ""
        query_text = re.sub(r'episode_id["\s:]+', "", query_text)
        # "4 (part of 27. Knock, Knock)" → "27. Knock, Knock"
        query_text = re.sub(
            r'^\d+\s*\(part of\s*([^)]+)\)', r'\1', query_text.strip()
        )
        # "1. Succulent" → "Succulent"
        query_text = re.sub(r'^\d+\.\s*', "", query_text.strip())
        return query_text.strip('"').strip()

    def _find_by_episode_name(self, query_text: str) -> list[dict] | None:
        """Return all chunks for an episode when the query names it directly."""
        if not query_text:
            return None

        query_lower = query_text.lower()
        matches: list[tuple[int, dict]] = []

        # Try explicit episode number: "episode 3", "ep 03"
        num_match = re.search(r'(?:episode|ep)\s*(\d+)', query_lower)
        if num_match:
            target = num_match.group(1)
            padded = target.zfill(2)
            for i, m in enumerate(self.metadata):
                ep_id = m["episode_id"].lower()
                if ep_id.startswith(f"{target}.") or ep_id.startswith(f"{padded}."):
                    matches.append((i, m))

        # Fallback: episode name substring
        if not matches:
            for i, m in enumerate(self.metadata):
                ep_name = re.sub(r'^\d+\.\s*', "", m["episode_id"].lower()).strip()
                if len(ep_name) >= 3 and ep_name in query_lower:
                    matches.append((i, m))

        if not matches:
            return None

        return [
            {
                "chunk_index": i,
                "episode_id": m["episode_id"],
                "text": m.get("text", ""),
                "score": 1.0,
            }
            for i, m in matches
        ]

    def _handle_meta_episode_query(self) -> list[dict]:
        """Return one entry per episode for listing queries."""
        return [
            {
                "chunk_index": -1,
                "episode_id": ep,
                "text": ep,
                "score": 1.0,
                "is_episode_list": True,
            }
            for ep in self.unique_episodes
        ]

    def _vector_search(
        self,
        query_embedding: np.ndarray,
        top_k: int | None = None,
    ) -> list[dict]:
        """FAISS nearest-neighbour search."""
        if top_k is None:
            top_k = VECTOR_TOP_K

        query_vec = query_embedding.reshape(1, -1).astype("float32")
        distances, indices = self.index.search(query_vec, top_k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            idx_int = int(idx)
            if idx_int < 0 or idx_int >= len(self.metadata):
                continue
            similarity = float(dist)
            if similarity < SIMILARITY_THRESHOLD * 0.5:
                continue
            meta = self.metadata[idx_int]
            results.append({
                "chunk_index": idx_int,
                "episode_id": meta["episode_id"],
                "text": meta.get("text", ""),
                "score": similarity,
            })
        return results

    def _rerank(self, candidates: list[dict]) -> list[dict]:
        """
        Score-decay reranking for episode diversity.

        Each additional chunk selected from the same episode has its
        effective score multiplied by `diversity_decay`, so the algorithm
        naturally spreads selections across episodes while still honouring
        relevance scores.
        """
        if not candidates:
            return []

        # Pass episode-list results straight through
        if candidates[0].get("is_episode_list"):
            return candidates

        pool = [c for c in candidates if c["score"] >= SIMILARITY_THRESHOLD]
        if not pool:
            return []

        episode_count: dict[str, int] = {}
        reranked: list[dict] = []
        diversity_decay = 0.7

        while len(reranked) < FINAL_TOP_K and pool:
            best_idx, best_score = -1, -1.0
            for i, c in enumerate(pool):
                n = episode_count.get(c["episode_id"], 0)
                penalised = c["score"] * (diversity_decay ** n)
                if penalised > best_score:
                    best_score = penalised
                    best_idx = i

            chosen = pool.pop(best_idx)
            reranked.append(chosen)
            episode_count[chosen["episode_id"]] = (
                episode_count.get(chosen["episode_id"], 0) + 1
            )

        return reranked


# Module-level singleton
retriever = HybridRetriever()