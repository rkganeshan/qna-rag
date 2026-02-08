import numpy as np
from typing import List, Dict, Optional


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    Compute cosine similarity between two vectors.
    """
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def retrieve_top_k(
    query_embedding: np.ndarray,
    chunk_embeddings: np.ndarray,
    chunks: List[Dict],
    top_k: int = 3,
    keyword_bias: Optional[str] = None,
    bias_weight: float = 0.05
) -> List[Dict]:
    """
    Step 5 of RAG:
    Retrieve the top-k most relevant chunks for a query.

    Optional:
    - keyword_bias: a keyword to slightly boost relevance if present
      in section metadata (e.g. 'create', 'delete', 'edit')
    - bias_weight: how much to boost (keep small!)
    """

    similarities = []

    for idx, emb in enumerate(chunk_embeddings):
        base_score = cosine_similarity(query_embedding, emb)
        score = base_score

        # -----------------------------
        # Optional, lightweight biasing
        # -----------------------------
        if keyword_bias:
            section = chunks[idx].get("section", "").lower()
            if keyword_bias.lower() in section:
                score += bias_weight  # small nudge, not a rewrite

        similarities.append((score, idx))

    # Sort by final score (descending)
    similarities.sort(reverse=True, key=lambda x: x[0])

    top_chunks = []

    for score, idx in similarities[:top_k]:
        chunk = chunks[idx].copy()  # avoid mutating original
        chunk["score"] = round(float(score), 4)
        top_chunks.append(chunk)

    return top_chunks
