"""
Embedding generation and vector store management.

Uses sentence-transformers for local embedding generation and
FAISS or ChromaDB for vector storage and similarity search.
"""

import json
from pathlib import Path
from typing import Literal

import numpy as np
from sentence_transformers import SentenceTransformer

from .config import get_settings
from .models import JobPosting


class EmbeddingService:
    """Generates embeddings using sentence-transformers."""

    def __init__(self, model_name: str | None = None):
        """Initialize the embedding model."""
        settings = get_settings()
        self.model_name = model_name or settings.embedding_model
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        """Lazy load the model."""
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_text(self, text: str) -> np.ndarray:
        """Generate embedding for a single text."""
        return self.model.encode(text, convert_to_numpy=True)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Generate embeddings for multiple texts."""
        return self.model.encode(texts, convert_to_numpy=True, show_progress_bar=True)

    def embed_job_posting(self, posting: JobPosting) -> np.ndarray:
        """
        Generate embedding for a job posting.

        Combines title, description, skills, and location for a rich representation.
        """
        text = self._posting_to_text(posting)
        return self.embed_text(text)

    def embed_job_postings(self, postings: list[JobPosting]) -> np.ndarray:
        """Generate embeddings for multiple job postings."""
        texts = [self._posting_to_text(p) for p in postings]
        return self.embed_texts(texts)

    def _posting_to_text(self, posting: JobPosting) -> str:
        """Convert job posting to text for embedding."""
        parts = [
            f"Title: {posting.title}",
            f"Company: {posting.company}",
            f"Location: {posting.location}",
            f"Seniority: {posting.seniority}",
            f"Skills: {', '.join(posting.skills)}",
            f"Description: {posting.description[:1000]}",
        ]
        return " | ".join(parts)


class VectorStore:
    """Base class for vector stores."""

    def add(self, ids: list[str], embeddings: np.ndarray) -> None:
        """Add embeddings to the store."""
        raise NotImplementedError

    def search(
        self,
        query_embedding: np.ndarray,
        k: int = 5,
    ) -> list[tuple[str, float]]:
        """Search for similar embeddings. Returns list of (id, score)."""
        raise NotImplementedError

    def save(self, path: Path) -> None:
        """Save the vector store to disk."""
        raise NotImplementedError

    def load(self, path: Path) -> None:
        """Load the vector store from disk."""
        raise NotImplementedError


class FAISSVectorStore(VectorStore):
    """FAISS-based vector store for similarity search."""

    def __init__(self, dimension: int = 384):
        """Initialize FAISS index."""
        import faiss

        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)  # Inner product (cosine sim with normalized)
        self.id_map: dict[int, str] = {}
        self._next_idx = 0

    def add(self, ids: list[str], embeddings: np.ndarray) -> None:
        """Add embeddings to the FAISS index."""
        import faiss

        # Normalize for cosine similarity
        faiss.normalize_L2(embeddings)

        # Map internal indices to external IDs
        for i, posting_id in enumerate(ids):
            self.id_map[self._next_idx + i] = posting_id

        self.index.add(embeddings.astype(np.float32))
        self._next_idx += len(ids)

    def search(
        self,
        query_embedding: np.ndarray,
        k: int = 5,
    ) -> list[tuple[str, float]]:
        """Search for k most similar embeddings."""
        import faiss

        # Normalize query
        query = query_embedding.reshape(1, -1).astype(np.float32)
        faiss.normalize_L2(query)

        # Search
        k = min(k, self.index.ntotal)
        if k == 0:
            return []

        scores, indices = self.index.search(query, k)

        # Map back to IDs
        results = []
        for idx, score in zip(indices[0], scores[0], strict=False):
            if idx >= 0 and idx in self.id_map:
                results.append((self.id_map[idx], float(score)))

        return results

    def save(self, path: Path) -> None:
        """Save FAISS index and ID mapping."""
        import faiss

        path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(path / "index.faiss"))

        with open(path / "id_map.json", "w") as f:
            json.dump({str(k): v for k, v in self.id_map.items()}, f)

    def load(self, path: Path) -> None:
        """Load FAISS index and ID mapping."""
        import faiss

        self.index = faiss.read_index(str(path / "index.faiss"))

        with open(path / "id_map.json") as f:
            self.id_map = {int(k): v for k, v in json.load(f).items()}

        self._next_idx = max(self.id_map.keys()) + 1 if self.id_map else 0


class ChromaVectorStore(VectorStore):
    """ChromaDB-based vector store for similarity search."""

    def __init__(self, collection_name: str = "job_postings"):
        """Initialize ChromaDB collection."""
        import chromadb

        self.client = chromadb.Client()
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add(self, ids: list[str], embeddings: np.ndarray) -> None:
        """Add embeddings to ChromaDB."""
        self.collection.add(
            ids=ids,
            embeddings=embeddings.tolist(),
        )

    def search(
        self,
        query_embedding: np.ndarray,
        k: int = 5,
    ) -> list[tuple[str, float]]:
        """Search for k most similar embeddings."""
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=k,
        )

        if not results["ids"] or not results["distances"]:
            return []

        # ChromaDB returns distances, convert to similarity
        return [
            (id_, 1 - dist)  # cosine distance to similarity
            for id_, dist in zip(results["ids"][0], results["distances"][0], strict=False)
        ]

    def save(self, path: Path) -> None:
        """ChromaDB persists automatically with PersistentClient."""
        pass

    def load(self, path: Path) -> None:
        """ChromaDB loads automatically with PersistentClient."""
        pass


def create_vector_store(
    store_type: Literal["faiss", "chroma"] | None = None,
    dimension: int = 384,
) -> VectorStore:
    """Factory function to create a vector store."""
    settings = get_settings()
    store_type = store_type or settings.vector_store_type

    if store_type == "faiss":
        return FAISSVectorStore(dimension=dimension)
    elif store_type == "chroma":
        return ChromaVectorStore()
    else:
        raise ValueError(f"Unknown vector store type: {store_type}")


class JobVectorIndex:
    """
    High-level interface for job posting vector search.

    Combines embedding generation with vector storage.
    """

    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
        vector_store: VectorStore | None = None,
    ):
        """Initialize with embedding service and vector store."""
        self.embedding_service = embedding_service or EmbeddingService()
        self.vector_store = vector_store or create_vector_store()
        self.postings_cache: dict[str, JobPosting] = {}

    def index_postings(self, postings: list[JobPosting]) -> int:
        """
        Index job postings for semantic search.

        Returns the number of postings indexed.
        """
        if not postings:
            return 0

        # Generate embeddings
        embeddings = self.embedding_service.embed_job_postings(postings)

        # Store in vector index
        ids = [p.id for p in postings]
        self.vector_store.add(ids, embeddings)

        # Cache postings for retrieval
        for posting in postings:
            self.postings_cache[posting.id] = posting

        return len(postings)

    def search(
        self,
        query: str,
        k: int = 5,
        threshold: float = 0.0,
    ) -> list[tuple[JobPosting, float]]:
        """
        Search for job postings similar to the query.

        Returns list of (posting, similarity_score) tuples.
        """
        # Embed query
        query_embedding = self.embedding_service.embed_text(query)

        # Search vector store
        results = self.vector_store.search(query_embedding, k=k)

        # Retrieve postings
        matched = []
        for posting_id, score in results:
            if score >= threshold and posting_id in self.postings_cache:
                matched.append((self.postings_cache[posting_id], score))

        return matched

    def search_by_cv(
        self,
        cv_text: str,
        k: int = 10,
    ) -> list[tuple[JobPosting, float]]:
        """Search for jobs matching a CV."""
        return self.search(cv_text, k=k)

    def save(self, path: Path) -> None:
        """Save the vector index to disk."""
        path.mkdir(parents=True, exist_ok=True)
        self.vector_store.save(path)

        # Save postings cache
        with open(path / "postings.json", "w") as f:
            json.dump(
                {k: v.model_dump(mode="json") for k, v in self.postings_cache.items()},
                f,
            )

    def load(self, path: Path) -> None:
        """Load the vector index from disk."""
        self.vector_store.load(path)

        # Load postings cache
        with open(path / "postings.json") as f:
            data = json.load(f)
            self.postings_cache = {k: JobPosting(**v) for k, v in data.items()}
