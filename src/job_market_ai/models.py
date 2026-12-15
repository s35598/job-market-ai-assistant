"""
Data models for job postings and CV analysis.

Uses Pydantic for validation and serialization.
"""

from datetime import date
from typing import Any

from pydantic import BaseModel, Field


class JobPosting(BaseModel):
    """Represents a job posting with normalized fields."""

    id: str = Field(description="Unique identifier for the posting")
    title: str = Field(description="Job title")
    company: str = Field(description="Company name (anonymized in sample data)")
    location: str = Field(description="Job location (city/country or remote)")
    seniority: str = Field(description="Seniority level (intern, junior, mid, senior)")
    employment_type: str = Field(default="full-time", description="Employment type")
    description: str = Field(description="Full job description")
    requirements: list[str] = Field(default_factory=list, description="Job requirements")
    skills: list[str] = Field(default_factory=list, description="Required/preferred skills")
    salary_min: float | None = Field(default=None, description="Minimum salary (PLN monthly)")
    salary_max: float | None = Field(default=None, description="Maximum salary (PLN monthly)")
    posted_date: date | None = Field(default=None, description="Date posted")
    source: str = Field(default="sample", description="Data source")
    url: str | None = Field(default=None, description="Original posting URL")

    def salary_range_str(self) -> str:
        """Format salary range as string."""
        if self.salary_min and self.salary_max:
            return f"{self.salary_min:,.0f} - {self.salary_max:,.0f} PLN"
        if self.salary_min:
            return f"From {self.salary_min:,.0f} PLN"
        if self.salary_max:
            return f"Up to {self.salary_max:,.0f} PLN"
        return "Not specified"


class ExtractedSkills(BaseModel):
    """Skills extracted from text (job posting or CV)."""

    technical_skills: list[str] = Field(default_factory=list)
    soft_skills: list[str] = Field(default_factory=list)
    tools: list[str] = Field(default_factory=list)
    languages: list[str] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)

    def all_skills(self) -> list[str]:
        """Return all skills as a flat list."""
        return (
            self.technical_skills
            + self.soft_skills
            + self.tools
            + self.languages
            + self.certifications
        )


class CVData(BaseModel):
    """Parsed CV/resume data."""

    raw_text: str = Field(description="Full text content of CV")
    skills: ExtractedSkills = Field(default_factory=ExtractedSkills)
    experience_years: float | None = Field(default=None)
    education: list[str] = Field(default_factory=list)
    projects: list[str] = Field(default_factory=list)


class MatchResult(BaseModel):
    """Result of matching a CV to a job posting."""

    job: JobPosting
    overall_score: float = Field(ge=0, le=1, description="Overall match score 0-1")
    skill_match_score: float = Field(ge=0, le=1)
    semantic_similarity: float = Field(ge=0, le=1)
    matched_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    explanation: str = Field(default="")


class SkillGap(BaseModel):
    """A skill gap identified from CV analysis."""

    skill: str
    demand_count: int = Field(description="Number of jobs requiring this skill")
    demand_percentage: float = Field(description="Percentage of jobs requiring this skill")
    priority: str = Field(description="high, medium, or low priority to learn")


class SkillGapReport(BaseModel):
    """Full skills gap analysis report."""

    cv_skills: list[str]
    missing_skills: list[SkillGap]
    recommendations: list[str]
    summary: str


class RAGResponse(BaseModel):
    """Response from RAG query."""

    answer: str
    sources: list[JobPosting]
    confidence: float = Field(ge=0, le=1)
    is_fallback: bool = Field(default=False, description="True if using template fallback")


class MarketAnalytics(BaseModel):
    """Job market analytics data."""

    total_jobs: int
    top_skills: list[dict[str, Any]]
    roles_by_city: list[dict[str, Any]]
    salary_ranges: list[dict[str, Any]]
    seniority_distribution: dict[str, int]
