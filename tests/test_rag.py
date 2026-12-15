"""
Tests for RAG (Retrieval-Augmented Generation) functionality.
"""

from job_market_ai.embeddings import EmbeddingService, JobVectorIndex
from job_market_ai.llm import FallbackProvider, format_postings_for_context
from job_market_ai.rag import RAGEngine


class TestFallbackProvider:
    """Tests for the fallback LLM provider (no API required)."""

    def test_fallback_is_always_available(self):
        provider = FallbackProvider()
        assert provider.is_available() is True

    def test_fallback_generates_response(self):
        provider = FallbackProvider()

        context = """
        Title: Junior Python Developer
        Skills: Python, Django, SQL
        Location: Warsaw, Poland
        """

        response = provider.generate("What skills are needed?", context)

        assert isinstance(response, str)
        assert len(response) > 0

    def test_fallback_skill_question(self):
        provider = FallbackProvider()

        context = """
        Job 1:
        Skills: Python, Django, SQL

        Job 2:
        Skills: Python, Flask, PostgreSQL

        Job 3:
        Skills: Python, FastAPI, SQL
        """

        response = provider.generate("What are the most common skills?", context)

        assert "skill" in response.lower() or "python" in response.lower()

    def test_fallback_location_question(self):
        provider = FallbackProvider()

        context = """
        Job 1:
        Location: Warsaw, Poland

        Job 2:
        Location: Warsaw, Poland

        Job 3:
        Location: Kraków, Poland
        """

        response = provider.generate("Where are the jobs located?", context)

        assert isinstance(response, str)
        assert len(response) > 0

    def test_fallback_salary_question(self):
        provider = FallbackProvider()

        context = """
        Job 1:
        Salary: 8000-12000 PLN

        Job 2:
        Salary: 10000-15000 PLN
        """

        response = provider.generate("What are the salary ranges?", context)

        assert "salary" in response.lower() or "pln" in response.lower()


class TestFormatPostingsForContext:
    """Tests for context formatting."""

    def test_format_single_posting(self, sample_posting):
        context = format_postings_for_context([sample_posting])

        assert sample_posting.title in context
        assert sample_posting.company in context
        assert sample_posting.location in context

    def test_format_respects_max_chars(self, sample_postings):
        # With a low max_chars, should truncate
        context = format_postings_for_context(sample_postings, max_chars=500)

        assert len(context) <= 1000  # Some buffer for formatting

    def test_format_includes_skills(self, sample_posting):
        context = format_postings_for_context([sample_posting])

        # At least one skill should appear
        assert any(skill in context for skill in sample_posting.skills)


class TestEmbeddingService:
    """Tests for embedding generation."""

    def test_embed_text(self):
        service = EmbeddingService()
        embedding = service.embed_text("Python developer job")

        assert embedding is not None
        assert len(embedding) > 0  # Should have multiple dimensions

    def test_embed_multiple_texts(self):
        service = EmbeddingService()
        texts = ["Python job", "Java job", "Data science role"]
        embeddings = service.embed_texts(texts)

        assert len(embeddings) == 3

    def test_embed_job_posting(self, sample_posting):
        service = EmbeddingService()
        embedding = service.embed_job_posting(sample_posting)

        assert embedding is not None
        assert len(embedding) > 0


class TestJobVectorIndex:
    """Tests for vector indexing and search."""

    def test_index_postings(self, sample_postings):
        index = JobVectorIndex()
        count = index.index_postings(sample_postings)

        assert count == len(sample_postings)

    def test_search_returns_results(self, sample_postings):
        index = JobVectorIndex()
        index.index_postings(sample_postings)

        results = index.search("Python developer", k=3)

        assert len(results) > 0
        assert len(results) <= 3

    def test_search_returns_scores(self, sample_postings):
        index = JobVectorIndex()
        index.index_postings(sample_postings)

        results = index.search("Python developer", k=3)

        for _posting, score in results:
            assert 0 <= score <= 1

    def test_relevant_results_ranked_higher(self, sample_postings):
        index = JobVectorIndex()
        index.index_postings(sample_postings)

        results = index.search("Python Django backend", k=5)

        # First result should be related to Python
        if results:
            top_job = results[0][0]
            assert "Python" in top_job.skills or "python" in top_job.title.lower()


class TestRAGEngine:
    """Tests for the full RAG pipeline."""

    def test_query_returns_response(self, sample_postings):
        # Create engine with postings
        index = JobVectorIndex()
        index.index_postings(sample_postings)

        engine = RAGEngine(vector_index=index)

        response = engine.query("What Python jobs are available?")

        assert hasattr(response, "answer")
        assert hasattr(response, "sources")
        assert hasattr(response, "confidence")
        assert hasattr(response, "is_fallback")

    def test_query_includes_sources(self, sample_postings):
        index = JobVectorIndex()
        index.index_postings(sample_postings)

        engine = RAGEngine(vector_index=index)

        response = engine.query("Python developer jobs in Warsaw")

        # Should return sources (may be empty if threshold not met)
        assert hasattr(response, "sources")
        assert isinstance(response.sources, list)

    def test_fallback_mode_works(self, sample_postings):
        """Test that RAG works without an LLM API."""
        index = JobVectorIndex()
        index.index_postings(sample_postings)

        engine = RAGEngine(vector_index=index)

        response = engine.query("What skills are most in demand?")

        # Should work in fallback mode
        assert len(response.answer) > 0
        assert response.is_fallback is True

    def test_search_jobs(self, sample_postings):
        index = JobVectorIndex()
        index.index_postings(sample_postings)

        engine = RAGEngine(vector_index=index)

        results = engine.search_jobs("data science machine learning")

        assert len(results) > 0
