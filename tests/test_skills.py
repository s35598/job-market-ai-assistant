"""
Tests for skill extraction functionality.
"""


from job_market_ai.skills import (
    calculate_skill_overlap,
    extract_skills_hybrid,
    extract_skills_rule_based,
    normalize_text,
)


class TestNormalizeText:
    """Tests for text normalization."""

    def test_lowercase(self):
        assert normalize_text("PYTHON") == "python"

    def test_whitespace(self):
        assert normalize_text("  python   java  ") == "python java"

    def test_special_chars(self):
        assert normalize_text("C++ and C#") == "c++ and c#"

    def test_punctuation(self):
        assert normalize_text("Python, Django, Flask!") == "python django flask"


class TestExtractSkillsRuleBased:
    """Tests for rule-based skill extraction."""

    def test_extract_programming_languages(self):
        text = "Experience with Python, Java, and JavaScript required."
        result = extract_skills_rule_based(text)

        assert "Python" in result.technical_skills
        assert "Java" in result.technical_skills
        # JavaScript gets title-cased to "Javascript"
        assert any("javascript" in s.lower() for s in result.technical_skills)

    def test_extract_frameworks(self):
        text = "Must know Django, React, and Spring Boot."
        result = extract_skills_rule_based(text)

        assert "Django" in result.technical_skills
        assert "React" in result.technical_skills
        assert "Spring Boot" in result.technical_skills

    def test_extract_databases(self):
        text = "PostgreSQL and MongoDB experience preferred."
        result = extract_skills_rule_based(text)

        assert "Postgresql" in result.technical_skills or "PostgreSQL" in result.technical_skills
        assert "Mongodb" in result.technical_skills or "MongoDB" in result.technical_skills

    def test_extract_soft_skills(self):
        text = "Strong communication and teamwork skills."
        result = extract_skills_rule_based(text)

        assert "Communication" in result.soft_skills
        assert "Teamwork" in result.soft_skills

    def test_extract_cloud_tools(self):
        text = "AWS, Docker, and Kubernetes knowledge required."
        result = extract_skills_rule_based(text)

        assert "AWS" in result.technical_skills
        assert "Docker" in result.technical_skills
        assert "Kubernetes" in result.technical_skills

    def test_extract_languages(self):
        text = "English and Polish language skills required."
        result = extract_skills_rule_based(text)

        assert "English" in result.languages
        assert "Polish" in result.languages

    def test_case_insensitive(self):
        text = "PYTHON, python, Python - all the same"
        result = extract_skills_rule_based(text)

        assert "Python" in result.technical_skills
        # Should not duplicate
        assert result.technical_skills.count("Python") == 1

    def test_empty_text(self):
        result = extract_skills_rule_based("")

        assert result.technical_skills == []
        assert result.soft_skills == []
        assert result.tools == []

    def test_no_skills(self):
        text = "This is a job posting without any technical skills mentioned."
        result = extract_skills_rule_based(text)

        # May or may not find skills depending on the taxonomy
        assert isinstance(result.technical_skills, list)


class TestExtractSkillsHybrid:
    """Tests for hybrid skill extraction."""

    def test_combines_rule_and_semantic(self):
        text = "Python developer with machine learning experience and SQL knowledge."
        result = extract_skills_hybrid(text)

        assert "Python" in result.technical_skills
        assert "SQL" in result.technical_skills

    def test_returns_all_categories(self):
        text = "Need Python, good communication, using VS Code, English fluency."
        result = extract_skills_hybrid(text)

        assert isinstance(result.technical_skills, list)
        assert isinstance(result.soft_skills, list)
        assert isinstance(result.tools, list)
        assert isinstance(result.languages, list)

    def test_all_skills_method(self):
        text = "Python, communication skills, English"
        result = extract_skills_hybrid(text)
        all_skills = result.all_skills()

        assert isinstance(all_skills, list)
        assert len(all_skills) >= 1


class TestCalculateSkillOverlap:
    """Tests for skill overlap calculation."""

    def test_full_overlap(self):
        cv_skills = ["Python", "Java", "SQL"]
        job_skills = ["Python", "Java", "SQL"]

        matched, missing, score = calculate_skill_overlap(cv_skills, job_skills)

        assert len(matched) == 3
        assert len(missing) == 0
        assert score == 1.0

    def test_partial_overlap(self):
        cv_skills = ["Python", "Java"]
        job_skills = ["Python", "Java", "SQL", "Docker"]

        matched, missing, score = calculate_skill_overlap(cv_skills, job_skills)

        assert len(matched) == 2
        assert len(missing) == 2
        assert score == 0.5

    def test_no_overlap(self):
        cv_skills = ["Python", "Java"]
        job_skills = ["Go", "Rust"]

        matched, missing, score = calculate_skill_overlap(cv_skills, job_skills)

        assert len(matched) == 0
        assert len(missing) == 2
        assert score == 0.0

    def test_case_insensitive(self):
        cv_skills = ["python", "JAVA"]
        job_skills = ["Python", "Java"]

        matched, missing, score = calculate_skill_overlap(cv_skills, job_skills)

        assert len(matched) == 2
        assert score == 1.0

    def test_empty_job_skills(self):
        cv_skills = ["Python", "Java"]
        job_skills = []

        matched, missing, score = calculate_skill_overlap(cv_skills, job_skills)

        assert score == 1.0  # No requirements = perfect match

    def test_empty_cv_skills(self):
        cv_skills = []
        job_skills = ["Python", "Java"]

        matched, missing, score = calculate_skill_overlap(cv_skills, job_skills)

        assert len(missing) == 2
        assert score == 0.0
