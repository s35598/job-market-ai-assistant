"""
Configuration management using pydantic-settings.

Loads settings from environment variables and .env file.
"""

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM Provider Configuration
    llm_provider: Literal["openai", "anthropic", "ollama", "fallback"] = Field(
        default="fallback",
        description="LLM provider to use. Set to 'fallback' for no-API mode.",
    )
    openai_api_key: str | None = Field(default=None, description="OpenAI API key")
    anthropic_api_key: str | None = Field(default=None, description="Anthropic API key")
    ollama_base_url: str = Field(
        default="http://localhost:11434",
        description="Ollama server URL",
    )
    ollama_model: str = Field(default="llama2", description="Ollama model name")

    # Model names
    openai_model: str = Field(default="gpt-3.5-turbo", description="OpenAI model name")
    anthropic_model: str = Field(default="claude-3-haiku-20240307", description="Anthropic model")

    # Embedding Configuration
    embedding_model: str = Field(
        default="all-MiniLM-L6-v2",
        description="Sentence-transformers model for embeddings",
    )

    # Database Configuration
    database_path: Path = Field(
        default=Path("data/jobs.duckdb"),
        description="Path to DuckDB database file",
    )

    # Vector Store Configuration
    vector_store_type: Literal["faiss", "chroma"] = Field(
        default="faiss",
        description="Vector store backend",
    )
    vector_store_path: Path = Field(
        default=Path("data/vector_store"),
        description="Path to vector store directory",
    )

    # Data Configuration
    sample_data_path: Path = Field(
        default=Path("data/sample"),
        description="Path to sample job postings",
    )

    # RAG Configuration
    top_k_results: int = Field(default=5, description="Number of results for RAG retrieval")
    similarity_threshold: float = Field(
        default=0.3,
        description="Minimum similarity score for matches",
    )

    # API Configuration
    api_host: str = Field(default="0.0.0.0", description="FastAPI host")
    api_port: int = Field(default=8000, description="FastAPI port")

    def get_effective_provider(self) -> str:
        """Determine the effective LLM provider based on available API keys."""
        if self.llm_provider == "fallback":
            return "fallback"

        if self.llm_provider == "openai" and self.openai_api_key:
            return "openai"
        if self.llm_provider == "anthropic" and self.anthropic_api_key:
            return "anthropic"
        if self.llm_provider == "ollama":
            return "ollama"

        return "fallback"


def get_settings() -> Settings:
    """Get application settings singleton."""
    return Settings()
