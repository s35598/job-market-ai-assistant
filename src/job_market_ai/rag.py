"""
RAG (Retrieval-Augmented Generation) engine for job market Q&A.

Combines vector search with LLM generation (or fallback extraction)
to answer questions about the job market.
"""

from .config import get_settings
from .database import JobDatabase
from .embeddings import EmbeddingService, JobVectorIndex, create_vector_store
from .llm import FallbackProvider, format_postings_for_context, get_llm_provider
from .models import JobPosting, RAGResponse


class RAGEngine:
    """
    RAG engine for answering job market questions.

    Uses semantic search to find relevant job postings,
    then generates answers using an LLM or fallback templates.
    """

    def __init__(
        self,
        db: JobDatabase | None = None,
        vector_index: JobVectorIndex | None = None,
    ):
        """Initialize RAG engine with database and vector index."""
        self.db = db
        self.vector_index = vector_index
        self.llm = get_llm_provider()
        self.settings = get_settings()

    def setup(self, postings: list[JobPosting] | None = None) -> int:
        """
        Set up the RAG engine with job postings.

        Args:
            postings: Optional list of postings. If None, loads from database.

        Returns:
            Number of postings indexed.
        """
        if self.db is None:
            self.db = JobDatabase()

        if self.vector_index is None:
            self.vector_index = JobVectorIndex()

        if postings is None:
            postings = self.db.get_all_postings()

        return self.vector_index.index_postings(postings)

    def query(
        self,
        question: str,
        top_k: int | None = None,
    ) -> RAGResponse:
        """
        Answer a question about the job market using RAG.

        Args:
            question: Natural language question
            top_k: Number of relevant postings to retrieve

        Returns:
            RAGResponse with answer, sources, and metadata
        """
        if self.vector_index is None:
            raise RuntimeError("RAG engine not initialized. Call setup() first.")

        top_k = top_k or self.settings.top_k_results

        # Retrieve relevant postings
        results = self.vector_index.search(
            question,
            k=top_k,
            threshold=self.settings.similarity_threshold,
        )

        if not results:
            return RAGResponse(
                answer="I couldn't find any relevant job postings for your question. "
                       "Try rephrasing or asking about different skills or roles.",
                sources=[],
                confidence=0.0,
                is_fallback=True,
            )

        # Prepare context from retrieved postings
        postings = [posting for posting, _ in results]
        avg_score = sum(score for _, score in results) / len(results)
        context = format_postings_for_context(postings)

        # Generate answer
        prompt = self._build_prompt(question, len(postings))
        answer = self.llm.generate(prompt, context)

        is_fallback = isinstance(self.llm, FallbackProvider)

        return RAGResponse(
            answer=answer,
            sources=postings,
            confidence=min(avg_score, 1.0),
            is_fallback=is_fallback,
        )

    def search_jobs(
        self,
        query: str,
        top_k: int = 10,
    ) -> list[tuple[JobPosting, float]]:
        """
        Search for jobs matching a query.

        Returns list of (posting, score) tuples.
        """
        if self.vector_index is None:
            raise RuntimeError("RAG engine not initialized. Call setup() first.")

        return self.vector_index.search(query, k=top_k)

    def get_similar_jobs(
        self,
        posting_id: str,
        top_k: int = 5,
    ) -> list[tuple[JobPosting, float]]:
        """Find jobs similar to a given posting."""
        if self.vector_index is None or self.db is None:
            raise RuntimeError("RAG engine not initialized. Call setup() first.")

        posting = self.db.get_posting(posting_id)
        if not posting:
            return []

        # Search using the posting's content
        query = f"{posting.title} {posting.description[:500]}"
        results = self.vector_index.search(query, k=top_k + 1)

        # Filter out the original posting
        return [(p, s) for p, s in results if p.id != posting_id][:top_k]

    def _build_prompt(self, question: str, num_sources: int) -> str:
        """Build the prompt for the LLM."""
        return (
            f"Based on {num_sources} relevant job postings provided in the context, "
            f"please answer the following question about the job market:\n\n"
            f"{question}\n\n"
            "Provide a helpful, accurate answer based on the job posting data. "
            "If the data doesn't contain enough information to answer fully, "
            "say so and provide what insights you can."
        )


class RAGEngineBuilder:
    """Builder for RAG engine with customization options."""

    def __init__(self):
        self._db: JobDatabase | None = None
        self._embedding_model: str | None = None
        self._vector_store_type: str | None = None

    def with_database(self, db: JobDatabase) -> "RAGEngineBuilder":
        """Use a specific database."""
        self._db = db
        return self

    def with_embedding_model(self, model: str) -> "RAGEngineBuilder":
        """Use a specific embedding model."""
        self._embedding_model = model
        return self

    def with_vector_store(self, store_type: str) -> "RAGEngineBuilder":
        """Use a specific vector store type."""
        self._vector_store_type = store_type
        return self

    def build(self) -> RAGEngine:
        """Build the RAG engine."""
        embedding_service = None
        if self._embedding_model:
            embedding_service = EmbeddingService(self._embedding_model)
        else:
            embedding_service = EmbeddingService()

        vector_store = None
        if self._vector_store_type:
            get_settings()
            # Get embedding dimension from model
            dim = embedding_service.model.get_sentence_embedding_dimension()
            vector_store = create_vector_store(self._vector_store_type, dimension=dim)

        vector_index = JobVectorIndex(
            embedding_service=embedding_service,
            vector_store=vector_store,
        )

        return RAGEngine(
            db=self._db,
            vector_index=vector_index,
        )


def create_rag_engine(
    db: JobDatabase | None = None,
    auto_setup: bool = True,
) -> RAGEngine:
    """
    Create a RAG engine, optionally auto-setting up with database content.

    This is the main entry point for using the RAG functionality.
    """
    if db is None:
        db = JobDatabase()

    engine = RAGEngineBuilder().with_database(db).build()

    if auto_setup:
        engine.setup()

    return engine
