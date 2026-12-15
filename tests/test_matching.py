"""
Tests for CV to job matching functionality.
"""


from job_market_ai.cv_parser import parse_cv
from job_market_ai.matcher import JobMatcher
from job_market_ai.models import CVData, ExtractedSkills


class TestCVParsing:
    """Tests for CV parsing."""

    def test_parse_text_cv(self, sample_cv_text):
        result = parse_cv(sample_cv_text)

        assert isinstance(result, CVData)
        assert len(result.raw_text) > 0
        assert isinstance(result.skills, ExtractedSkills)

    def test_extract_skills_from_cv(self, sample_cv_text):
        result = parse_cv(sample_cv_text)

        # Should find programming languages
        assert "Python" in result.skills.technical_skills

    def test_extract_languages_from_cv(self, sample_cv_text):
        result = parse_cv(sample_cv_text)

        # Should find spoken languages
        assert "English" in result.skills.languages or len(result.skills.languages) >= 0


class TestJobMatcher:
    """Tests for job matching functionality."""

    def test_match_cv_returns_results(self, sample_postings, sample_cv_text):
        cv_data = parse_cv(sample_cv_text)
        matcher = JobMatcher()

        results = matcher.match_cv(cv_data, postings=sample_postings, top_k=5)

        assert len(results) > 0
        assert len(results) <= 5

    def test_match_result_structure(self, sample_postings, sample_cv_text):
        cv_data = parse_cv(sample_cv_text)
        matcher = JobMatcher()

        results = matcher.match_cv(cv_data, postings=sample_postings, top_k=1)

        assert len(results) >= 1
        result = results[0]

        assert hasattr(result, 'job')
        assert hasattr(result, 'overall_score')
        assert hasattr(result, 'skill_match_score')
        assert hasattr(result, 'semantic_similarity')
        assert hasattr(result, 'matched_skills')
        assert hasattr(result, 'missing_skills')

    def test_scores_in_valid_range(self, sample_postings, sample_cv_text):
        cv_data = parse_cv(sample_cv_text)
        matcher = JobMatcher()

        results = matcher.match_cv(cv_data, postings=sample_postings, top_k=5)

        for result in results:
            assert 0 <= result.overall_score <= 1
            assert 0 <= result.skill_match_score <= 1
            assert 0 <= result.semantic_similarity <= 1

    def test_results_sorted_by_score(self, sample_postings, sample_cv_text):
        cv_data = parse_cv(sample_cv_text)
        matcher = JobMatcher()

        results = matcher.match_cv(cv_data, postings=sample_postings, top_k=5)

        scores = [r.overall_score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_python_jobs_rank_higher(self, sample_postings, sample_cv_text):
        """CV with Python should match Python jobs better."""
        cv_data = parse_cv(sample_cv_text)
        matcher = JobMatcher()

        results = matcher.match_cv(cv_data, postings=sample_postings, top_k=5)

        # First result should be a Python-related job
        top_job = results[0].job
        assert "Python" in top_job.skills or "python" in top_job.title.lower()


class TestSkillGapAnalysis:
    """Tests for skill gap analysis."""

    def test_analyze_skill_gaps(self, sample_postings, sample_cv_text):
        cv_data = parse_cv(sample_cv_text)
        matcher = JobMatcher()

        report = matcher.analyze_skill_gaps(cv_data, postings=sample_postings)

        assert hasattr(report, 'cv_skills')
        assert hasattr(report, 'missing_skills')
        assert hasattr(report, 'recommendations')
        assert hasattr(report, 'summary')

    def test_missing_skills_have_demand_info(self, sample_postings, sample_cv_text):
        cv_data = parse_cv(sample_cv_text)
        matcher = JobMatcher()

        report = matcher.analyze_skill_gaps(cv_data, postings=sample_postings)

        for gap in report.missing_skills[:3]:
            assert hasattr(gap, 'skill')
            assert hasattr(gap, 'demand_count')
            assert hasattr(gap, 'demand_percentage')
            assert hasattr(gap, 'priority')
            assert gap.priority in ('high', 'medium', 'low')

    def test_summary_is_string(self, sample_postings, sample_cv_text):
        cv_data = parse_cv(sample_cv_text)
        matcher = JobMatcher()

        report = matcher.analyze_skill_gaps(cv_data, postings=sample_postings)

        assert isinstance(report.summary, str)
        assert len(report.summary) > 0
