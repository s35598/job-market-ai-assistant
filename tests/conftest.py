"""
Pytest fixtures for Job Market AI Assistant tests.
"""

import tempfile
from datetime import date
from pathlib import Path

import pytest

from job_market_ai.database import JobDatabase
from job_market_ai.models import JobPosting


@pytest.fixture
def sample_posting() -> JobPosting:
    """Create a sample job posting for testing."""
    return JobPosting(
        id="test_001",
        title="Junior Python Developer",
        company="TestCorp",
        location="Warsaw, Poland",
        seniority="junior",
        employment_type="full-time",
        description="We are looking for a Junior Python Developer to join our team. "
                    "Experience with Django, FastAPI, and PostgreSQL is preferred. "
                    "The ideal candidate has knowledge of machine learning and data analysis.",
        requirements=["Python programming", "SQL basics", "Git experience"],
        skills=["Python", "Django", "PostgreSQL", "Git", "Machine Learning"],
        salary_min=8000,
        salary_max=12000,
        posted_date=date(2024, 11, 15),
        source="test",
    )


@pytest.fixture
def sample_postings() -> list[JobPosting]:
    """Create multiple sample job postings."""
    return [
        JobPosting(
            id="test_001",
            title="Junior Python Developer",
            company="TechCorp",
            location="Warsaw, Poland",
            seniority="junior",
            description="Python developer role with Django experience.",
            skills=["Python", "Django", "SQL", "Git"],
            salary_min=8000,
            salary_max=12000,
        ),
        JobPosting(
            id="test_002",
            title="Junior Data Scientist",
            company="DataCo",
            location="Kraków, Poland",
            seniority="junior",
            description="Data science role with machine learning focus.",
            skills=["Python", "Machine Learning", "Pandas", "SQL"],
            salary_min=10000,
            salary_max=15000,
        ),
        JobPosting(
            id="test_003",
            title="Software Engineering Intern",
            company="StartupXYZ",
            location="Remote (Poland)",
            seniority="intern",
            description="Internship for CS students. Learn modern development practices.",
            skills=["Python", "JavaScript", "Git"],
            salary_min=4000,
            salary_max=5500,
        ),
        JobPosting(
            id="test_004",
            title="Junior DevOps Engineer",
            company="CloudOps",
            location="Warsaw, Poland",
            seniority="junior",
            description="DevOps role with AWS and Kubernetes experience.",
            skills=["AWS", "Docker", "Kubernetes", "Linux", "Python"],
            salary_min=10000,
            salary_max=15000,
        ),
        JobPosting(
            id="test_005",
            title="Junior Frontend Developer",
            company="WebAgency",
            location="Wrocław, Poland",
            seniority="junior",
            description="Frontend developer with React expertise.",
            skills=["React", "JavaScript", "TypeScript", "HTML", "CSS"],
            salary_min=7000,
            salary_max=11000,
        ),
    ]


@pytest.fixture
def temp_db():
    """Create a temporary database for testing."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test.duckdb"
        db = JobDatabase(db_path=db_path)
        yield db
        db.close()


@pytest.fixture
def populated_db(temp_db, sample_postings):
    """Create a database populated with sample data."""
    temp_db.insert_postings_batch(sample_postings)
    return temp_db


@pytest.fixture
def sample_cv_text() -> str:
    """Sample CV text for testing."""
    return """
    JOHN DOE
    Junior Software Developer

    EDUCATION
    Bachelor's in Computer Science
    Warsaw University of Technology, 2024

    SKILLS
    Programming: Python, JavaScript, SQL
    Frameworks: Django, React
    Tools: Git, Docker, Linux
    Languages: English (fluent), Polish (native)

    EXPERIENCE
    Software Development Intern
    TechStartup, Warsaw | 2023
    - Developed backend APIs using Python and Django
    - Worked with PostgreSQL databases
    - Implemented CI/CD pipelines

    PROJECTS
    - Personal portfolio website using React and Node.js
    - Machine learning project for image classification
    - Data analysis dashboard with Pandas and Plotly
    """
