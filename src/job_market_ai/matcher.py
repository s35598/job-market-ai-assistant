"""
CV to Job Posting matching engine.

Combines skill matching with semantic similarity for comprehensive
job matching and skills gap analysis.
"""

from collections import Counter

import numpy as np

from .cv_parser import CVData, parse_cv
from .database import JobDatabase
from .embeddings import EmbeddingService, JobVectorIndex
from .models import JobPosting, MatchResult, SkillGap, SkillGapReport
from .skills import calculate_skill_overlap


class JobMatcher:
    """
    Matches CVs to job postings using multiple signals.

    Combines:
    - Skill overlap (rule-based)
    - Semantic similarity (embedding-based)
    - Experience/seniority alignment
    """

    def __init__(
        self,
        db: JobDatabase | None = None,
        vector_index: JobVectorIndex | None = None,
        embedding_service: EmbeddingService | None = None,
    ):
        """Initialize the matcher."""
        self.db = db
        self.vector_index = vector_index
        self.embedding_service = embedding_service or EmbeddingService()

    def match_cv(
        self,
        cv_data: CVData,
        postings: list[JobPosting] | None = None,
        top_k: int = 10,
    ) -> list[MatchResult]:
        """
        Match a CV to job postings.

        Args:
            cv_data: Parsed CV data
            postings: Optional list of postings to match against.
                     If None, uses vector index for semantic search.
            top_k: Number of top matches to return

        Returns:
            List of MatchResult sorted by overall score
        """
        cv_skills = cv_data.skills.all_skills()

        # Get candidate postings
        if postings is None:
            if self.vector_index is None:
                raise RuntimeError("Either postings or vector_index must be provided")

            # Use semantic search to get candidates
            search_results = self.vector_index.search_by_cv(cv_data.raw_text, k=top_k * 2)
            candidates = [(posting, sem_score) for posting, sem_score in search_results]
        else:
            # Compute semantic similarity for provided postings
            cv_embedding = self.embedding_service.embed_text(cv_data.raw_text)
            candidates = []

            for posting in postings:
                posting_embedding = self.embedding_service.embed_job_posting(posting)
                sem_score = self._cosine_similarity(cv_embedding, posting_embedding)
                candidates.append((posting, sem_score))

        # Score each candidate
        results = []
        for posting, semantic_score in candidates:
            # Calculate skill match
            matched, missing, skill_score = calculate_skill_overlap(
                cv_skills,
                posting.skills,
            )

            # Calculate overall score (weighted combination)
            overall_score = (
                0.4 * skill_score
                + 0.4 * semantic_score
                + 0.2 * self._seniority_match_score(cv_data, posting)
            )

            # Generate explanation
            explanation = self._generate_match_explanation(
                skill_score,
                semantic_score,
                matched,
                missing,
            )

            results.append(
                MatchResult(
                    job=posting,
                    overall_score=overall_score,
                    skill_match_score=skill_score,
                    semantic_similarity=semantic_score,
                    matched_skills=matched,
                    missing_skills=missing,
                    explanation=explanation,
                )
            )

        # Sort by overall score
        results.sort(key=lambda x: x.overall_score, reverse=True)

        return results[:top_k]

    def analyze_skill_gaps(
        self,
        cv_data: CVData,
        postings: list[JobPosting] | None = None,
        min_demand_pct: float = 5.0,
    ) -> SkillGapReport:
        """
        Analyze skill gaps between CV and job market.

        Args:
            cv_data: Parsed CV data
            postings: Optional list of postings. If None, loads from database.
            min_demand_pct: Minimum demand percentage to include in report

        Returns:
            SkillGapReport with missing skills ranked by demand
        """
        if postings is None:
            if self.db is None:
                raise RuntimeError("Either postings or database must be provided")
            postings = self.db.get_all_postings()

        cv_skills = {s.lower() for s in cv_data.skills.all_skills()}

        # Count skill demand across all postings
        skill_demand: Counter = Counter()
        for posting in postings:
            for skill in posting.skills:
                skill_demand[skill.lower()] += 1

        total_jobs = len(postings)

        # Find missing skills
        missing_skills = []
        for skill, count in skill_demand.most_common():
            if skill not in cv_skills:
                pct = (count / total_jobs) * 100
                if pct >= min_demand_pct:
                    priority = self._calculate_priority(pct)
                    missing_skills.append(
                        SkillGap(
                            skill=skill.title(),
                            demand_count=count,
                            demand_percentage=round(pct, 1),
                            priority=priority,
                        )
                    )

        # Generate recommendations
        recommendations = self._generate_recommendations(missing_skills[:10])

        # Generate summary
        summary = self._generate_gap_summary(cv_skills, missing_skills, total_jobs)

        return SkillGapReport(
            cv_skills=list(cv_data.skills.all_skills()),
            missing_skills=missing_skills,
            recommendations=recommendations,
            summary=summary,
        )

    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Calculate cosine similarity between two vectors."""
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    def _seniority_match_score(self, cv_data: CVData, posting: JobPosting) -> float:
        """Score seniority alignment between CV and posting."""
        experience = cv_data.experience_years or 0

        seniority_ranges = {
            "intern": (0, 1),
            "junior": (0, 2),
            "mid": (2, 5),
            "senior": (5, 15),
        }

        min_exp, max_exp = seniority_ranges.get(posting.seniority, (0, 10))

        if min_exp <= experience <= max_exp:
            return 1.0
        elif experience < min_exp:
            return max(0.5, 1 - (min_exp - experience) * 0.2)
        else:
            return max(0.3, 1 - (experience - max_exp) * 0.1)

    def _generate_match_explanation(
        self,
        skill_score: float,
        semantic_score: float,
        matched: list[str],
        missing: list[str],
    ) -> str:
        """Generate a human-readable match explanation."""
        parts = []

        if skill_score >= 0.8:
            parts.append("Excellent skill match")
        elif skill_score >= 0.5:
            parts.append("Good skill match")
        else:
            parts.append("Partial skill match")

        if matched:
            parts.append(f"Your skills include: {', '.join(matched[:5])}")

        if missing and len(missing) <= 3:
            parts.append(f"Consider learning: {', '.join(missing)}")
        elif missing:
            parts.append(f"Skills to develop: {', '.join(missing[:3])} and {len(missing) - 3} more")

        if semantic_score >= 0.7:
            parts.append("Strong overall profile fit")

        return ". ".join(parts) + "."

    def _calculate_priority(self, demand_pct: float) -> str:
        """Calculate learning priority based on demand."""
        if demand_pct >= 30:
            return "high"
        elif demand_pct >= 15:
            return "medium"
        else:
            return "low"

    def _generate_recommendations(self, top_missing: list[SkillGap]) -> list[str]:
        """Generate actionable recommendations based on skill gaps."""
        recommendations = []

        high_priority = [s for s in top_missing if s.priority == "high"]
        medium_priority = [s for s in top_missing if s.priority == "medium"]

        if high_priority:
            skills = ", ".join(s.skill for s in high_priority[:3])
            demand_pct = high_priority[0].demand_percentage
            recommendations.append(
                f"Focus on learning {skills} first - "
                f"these appear in {demand_pct:.0f}%+ of job postings."
            )

        if medium_priority:
            skills = ", ".join(s.skill for s in medium_priority[:3])
            recommendations.append(f"Also consider: {skills} to broaden your opportunities.")

        # Add specific advice based on skill types
        tech_missing = [s.skill.lower() for s in top_missing[:10]]

        if any(s in tech_missing for s in ["python", "sql", "git"]):
            recommendations.append(
                "These foundational skills are highly valued - prioritize building strong basics."
            )

        if any(s in tech_missing for s in ["docker", "kubernetes", "aws", "gcp"]):
            recommendations.append("Consider cloud/DevOps skills to increase your marketability.")

        ml_skills = ["machine learning", "deep learning", "pytorch", "tensorflow"]
        if any(s in tech_missing for s in ml_skills):
            recommendations.append(
                "ML skills are in high demand - consider courses or projects in this area."
            )

        return recommendations

    def _generate_gap_summary(
        self,
        cv_skills: set[str],
        missing_skills: list[SkillGap],
        total_jobs: int,
    ) -> str:
        """Generate a summary of the skills gap analysis."""
        num_cv_skills = len(cv_skills)
        num_missing = len(missing_skills)
        high_priority = sum(1 for s in missing_skills if s.priority == "high")

        if num_missing == 0:
            return "Your skill set covers most of the job market requirements. Great job!"

        if high_priority == 0:
            return (
                f"You have {num_cv_skills} relevant skills. "
                f"While there are {num_missing} skills you could add, none are critical gaps. "
                "Focus on deepening your existing expertise."
            )

        return (
            f"Based on {total_jobs} job postings, you have {num_cv_skills} relevant skills. "
            f"There are {high_priority} high-priority skills and {num_missing - high_priority} "
            "other skills that could strengthen your profile. "
            "See recommendations below for where to focus."
        )


def match_cv_to_jobs(
    cv_content: str | bytes,
    postings: list[JobPosting] | None = None,
    db: JobDatabase | None = None,
    top_k: int = 10,
) -> list[MatchResult]:
    """
    Convenience function to match a CV to job postings.

    Args:
        cv_content: CV text or PDF bytes
        postings: Optional postings to match against
        db: Optional database for loading postings
        top_k: Number of top matches to return

    Returns:
        List of MatchResult sorted by score
    """
    cv_data = parse_cv(cv_content)

    if postings is None and db is not None:
        postings = db.get_all_postings()

    if postings is None:
        raise ValueError("Either postings or db must be provided")

    matcher = JobMatcher(db=db)
    return matcher.match_cv(cv_data, postings=postings, top_k=top_k)
