from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingModel:
    """
    Step 4 of RAG:
    Convert text chunks into numerical vectors (embeddings).

    These vectors allow semantic similarity search using cosine similarity.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        This model is:
        - Lightweight
        - Fast
        - Good enough for most RAG use-cases
        """
        self.model = SentenceTransformer(model_name)

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """
        Convert a list of texts into embeddings.

        Returns:
        - A numpy array of shape (num_texts, embedding_dim)
        """
        embeddings = self.model.encode(
            texts,
            show_progress_bar=True
        )
        return np.array(embeddings)

    def embed_query(self, query: str) -> np.ndarray:
        """
        Convert a single query into an embedding.
        """
        return self.embed_texts([query])[0]
