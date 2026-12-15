"""
LLM abstraction layer with pluggable providers.

Supports OpenAI, Anthropic, Ollama, and a fallback extractive mode.
"""

from abc import ABC, abstractmethod
from collections import Counter

from .config import get_settings
from .models import JobPosting


class LLMProvider(ABC):
    """Abstract base class for LLM providers."""

    @abstractmethod
    def generate(self, prompt: str, context: str = "") -> str:
        """Generate a response from the LLM."""
        pass

    @abstractmethod
    def is_available(self) -> bool:
        """Check if the provider is available."""
        pass


class OpenAIProvider(LLMProvider):
    """OpenAI API provider."""

    def __init__(self, api_key: str | None = None, model: str | None = None):
        settings = get_settings()
        self.api_key = api_key or settings.openai_api_key
        self.model = model or settings.openai_model

    def generate(self, prompt: str, context: str = "") -> str:
        """Generate response using OpenAI API."""
        from openai import OpenAI

        client = OpenAI(api_key=self.api_key)

        messages = []
        if context:
            messages.append(
                {
                    "role": "system",
                    "content": f"Use this context to answer questions:\n\n{context}",
                }
            )
        messages.append({"role": "user", "content": prompt})

        response = client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=1000,
            temperature=0.7,
        )

        return response.choices[0].message.content or ""

    def is_available(self) -> bool:
        return bool(self.api_key)


class AnthropicProvider(LLMProvider):
    """Anthropic Claude API provider."""

    def __init__(self, api_key: str | None = None, model: str | None = None):
        settings = get_settings()
        self.api_key = api_key or settings.anthropic_api_key
        self.model = model or settings.anthropic_model

    def generate(self, prompt: str, context: str = "") -> str:
        """Generate response using Anthropic API."""
        from anthropic import Anthropic

        client = Anthropic(api_key=self.api_key)

        full_prompt = prompt
        if context:
            full_prompt = f"Context:\n{context}\n\nQuestion: {prompt}"

        message = client.messages.create(
            model=self.model,
            max_tokens=1000,
            messages=[{"role": "user", "content": full_prompt}],
        )

        return message.content[0].text if message.content else ""

    def is_available(self) -> bool:
        return bool(self.api_key)


class OllamaProvider(LLMProvider):
    """Ollama local LLM provider."""

    def __init__(self, base_url: str | None = None, model: str | None = None):
        settings = get_settings()
        self.base_url = base_url or settings.ollama_base_url
        self.model = model or settings.ollama_model

    def generate(self, prompt: str, context: str = "") -> str:
        """Generate response using Ollama."""
        import httpx

        full_prompt = prompt
        if context:
            full_prompt = f"Context:\n{context}\n\nQuestion: {prompt}"

        response = httpx.post(
            f"{self.base_url}/api/generate",
            json={
                "model": self.model,
                "prompt": full_prompt,
                "stream": False,
            },
            timeout=60.0,
        )
        response.raise_for_status()

        return response.json().get("response", "")

    def is_available(self) -> bool:
        """Check if Ollama server is running."""
        import httpx

        try:
            response = httpx.get(f"{self.base_url}/api/tags", timeout=5.0)
            return response.status_code == 200
        except Exception:
            return False


class FallbackProvider(LLMProvider):
    """
    Template-based fallback when no LLM API is available.

    Uses extractive summarization and templates to provide
    meaningful responses without an LLM.
    """

    def generate(self, prompt: str, context: str = "") -> str:
        """Generate response using templates and extraction."""
        return self._extract_answer(prompt, context)

    def is_available(self) -> bool:
        return True

    def _extract_answer(self, prompt: str, context: str) -> str:
        """Extract answer from context using templates."""
        prompt_lower = prompt.lower()

        # Skill-related questions
        if "skill" in prompt_lower:
            return self._answer_skill_question(prompt, context)

        # Salary questions
        if "salary" in prompt_lower or "pay" in prompt_lower:
            return self._answer_salary_question(context)

        # Location questions
        if "location" in prompt_lower or "city" in prompt_lower or "where" in prompt_lower:
            return self._answer_location_question(context)

        # Role/job type questions
        if "role" in prompt_lower or "position" in prompt_lower or "job" in prompt_lower:
            return self._answer_role_question(context)

        # Default: summarize the context
        return self._summarize_context(context)

    def _answer_skill_question(self, prompt: str, context: str) -> str:  # noqa: ARG002
        """Answer questions about skills."""
        # Extract skills from context
        skills = []
        for line in context.split("\n"):
            if "skills:" in line.lower():
                skill_part = line.split(":", 1)[1] if ":" in line else ""
                skills.extend([s.strip() for s in skill_part.split(",") if s.strip()])

        if not skills:
            return "Based on the job postings, various technical skills are requested."

        # Count skill frequency
        skill_counts = Counter(skills)
        top_skills = skill_counts.most_common(10)

        response = "Based on the job postings analyzed:\n\n"
        response += "**Most requested skills:**\n"
        for skill, count in top_skills:
            response += f"- {skill}: mentioned in {count} posting(s)\n"

        return response

    def _answer_salary_question(self, context: str) -> str:
        """Answer questions about salaries."""
        import re

        salaries = []
        for line in context.split("\n"):
            # Find salary ranges
            matches = re.findall(r"(\d{1,3}[,\s]?\d{3})\s*[-–]\s*(\d{1,3}[,\s]?\d{3})", line)
            for match in matches:
                try:
                    min_sal = int(match[0].replace(",", "").replace(" ", ""))
                    max_sal = int(match[1].replace(",", "").replace(" ", ""))
                    salaries.append((min_sal, max_sal))
                except ValueError:
                    continue

        if not salaries:
            return "Salary information is not available for all positions in the dataset."

        avg_min = sum(s[0] for s in salaries) / len(salaries)
        avg_max = sum(s[1] for s in salaries) / len(salaries)

        return (
            f"Based on {len(salaries)} job postings with salary data:\n\n"
            f"- Average salary range: {avg_min:,.0f} - {avg_max:,.0f} PLN/month\n"
            f"- Lowest minimum: {min(s[0] for s in salaries):,} PLN\n"
            f"- Highest maximum: {max(s[1] for s in salaries):,} PLN"
        )

    def _answer_location_question(self, context: str) -> str:
        """Answer questions about locations."""
        locations = []
        for line in context.split("\n"):
            if "location:" in line.lower():
                loc = line.split(":", 1)[1].strip() if ":" in line else ""
                if loc:
                    locations.append(loc)

        if not locations:
            return "Job locations include various cities in Poland and remote positions."

        location_counts = Counter(locations)
        top_locations = location_counts.most_common(5)

        response = "**Job distribution by location:**\n"
        for loc, count in top_locations:
            response += f"- {loc}: {count} posting(s)\n"

        return response

    def _answer_role_question(self, context: str) -> str:
        """Answer questions about roles."""
        titles = []
        for line in context.split("\n"):
            if "title:" in line.lower():
                title = line.split(":", 1)[1].strip() if ":" in line else ""
                if title:
                    titles.append(title)

        if not titles:
            return (
                "Various tech roles are available including "
                "developers, engineers, and data scientists."
            )

        title_counts = Counter(titles)
        top_titles = title_counts.most_common(5)

        response = "**Most common roles:**\n"
        for title, count in top_titles:
            response += f"- {title}: {count} posting(s)\n"

        return response

    def _summarize_context(self, context: str) -> str:
        """Provide a general summary of the context."""
        lines = context.strip().split("\n")
        num_postings = sum(1 for line in lines if "Title:" in line)

        return (
            f"I found {num_postings} relevant job posting(s). "
            "The positions include various tech roles with different skill requirements. "
            "For more specific information, try asking about skills, salaries, or locations."
        )


def get_llm_provider() -> LLMProvider:
    """
    Get the appropriate LLM provider based on configuration.

    Falls back to template-based extraction if no API is available.
    """
    settings = get_settings()
    provider_type = settings.get_effective_provider()

    if provider_type == "openai":
        provider = OpenAIProvider()
        if provider.is_available():
            return provider

    if provider_type == "anthropic":
        provider = AnthropicProvider()
        if provider.is_available():
            return provider

    if provider_type == "ollama":
        provider = OllamaProvider()
        if provider.is_available():
            return provider

    return FallbackProvider()


def format_postings_for_context(postings: list[JobPosting], max_chars: int = 4000) -> str:
    """Format job postings as context for the LLM."""
    context_parts = []
    total_chars = 0

    for i, posting in enumerate(postings, 1):
        posting_text = (
            f"[Job {i}]\n"
            f"Title: {posting.title}\n"
            f"Company: {posting.company}\n"
            f"Location: {posting.location}\n"
            f"Seniority: {posting.seniority}\n"
            f"Skills: {', '.join(posting.skills)}\n"
            f"Salary: {posting.salary_range_str()}\n"
            f"Description: {posting.description[:500]}...\n"
        )

        if total_chars + len(posting_text) > max_chars:
            break

        context_parts.append(posting_text)
        total_chars += len(posting_text)

    return "\n---\n".join(context_parts)
