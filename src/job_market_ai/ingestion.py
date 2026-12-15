"""
Data ingestion module for loading and normalizing job postings.

Supports loading from:
- Local JSON/CSV sample files
- Public job APIs (when available)
"""

import json
import re
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from .config import get_settings
from .database import JobDatabase
from .models import JobPosting
from .skills import extract_skills_rule_based


def normalize_title(title: str) -> str:
    """Normalize job title for consistency."""
    title = title.strip()

    # Standardize common variations
    replacements = {
        r"\bjr\.?\b": "Junior",
        r"\bsr\.?\b": "Senior",
        r"\bdev\b": "Developer",
        r"\bengineer\b": "Engineer",
        r"\beng\b": "Engineer",
        r"\bswe\b": "Software Engineer",
        r"\bml\b": "Machine Learning",
        r"\bds\b": "Data Scientist",
        r"\bde\b": "Data Engineer",
    }

    for pattern, replacement in replacements.items():
        title = re.sub(pattern, replacement, title, flags=re.IGNORECASE)

    return title.title()


def normalize_location(location: str) -> str:
    """Normalize location string."""
    location = location.strip()

    # Standardize remote variations
    if re.search(r"\bremote\b", location, re.IGNORECASE):
        if re.search(r"\beu\b|europe", location, re.IGNORECASE):
            return "Remote (EU)"
        if re.search(r"\bpoland\b|polska", location, re.IGNORECASE):
            return "Remote (Poland)"
        return "Remote"

    # Standardize Polish cities
    city_mapping = {
        "warsaw": "Warsaw, Poland",
        "warszawa": "Warsaw, Poland",
        "krakow": "Kraków, Poland",
        "cracow": "Kraków, Poland",
        "wroclaw": "Wrocław, Poland",
        "gdansk": "Gdańsk, Poland",
        "poznan": "Poznań, Poland",
        "lodz": "Łódź, Poland",
        "katowice": "Katowice, Poland",
        "berlin": "Berlin, Germany",
        "amsterdam": "Amsterdam, Netherlands",
        "london": "London, UK",
        "prague": "Prague, Czech Republic",
    }

    location_lower = location.lower()
    for city, normalized in city_mapping.items():
        if city in location_lower:
            return normalized

    return location


def infer_seniority(title: str, description: str = "") -> str:
    """Infer seniority level from title and description."""
    text = f"{title} {description}".lower()

    if any(word in text for word in ["intern", "internship", "praktyka", "stażysta"]):
        return "intern"
    if any(word in text for word in ["junior", "entry level", "entry-level", "graduate"]):
        return "junior"
    if any(word in text for word in ["senior", "lead", "principal", "staff", "architect"]):
        return "senior"
    if any(word in text for word in ["mid", "middle", "regular", "2-4 years", "3-5 years"]):
        return "mid"

    # Default to junior for ambiguous cases (more relevant for interns/juniors)
    return "junior"


def extract_salary_range(text: str) -> tuple[float | None, float | None]:
    """Extract salary range from text (in PLN monthly)."""
    # Match patterns like "8000-12000 PLN", "8k-12k", etc.
    patterns = [
        r"(\d{1,3}[,\s]?\d{3})\s*[-–]\s*(\d{1,3}[,\s]?\d{3})\s*(?:pln|zł|zl)",
        r"(\d+)k\s*[-–]\s*(\d+)k\s*(?:pln|zł|zl)?",
        r"(\d{4,6})\s*[-–]\s*(\d{4,6})",
    ]

    text_lower = text.lower()

    for pattern in patterns:
        match = re.search(pattern, text_lower)
        if match:
            min_val = float(match.group(1).replace(",", "").replace(" ", ""))
            max_val = float(match.group(2).replace(",", "").replace(" ", ""))

            # Handle "k" notation
            if "k" in pattern:
                min_val *= 1000
                max_val *= 1000

            return min_val, max_val

    return None, None


def load_sample_data(sample_dir: Path | None = None) -> list[JobPosting]:
    """
    Load job postings from sample JSON files.

    Sample data should be clearly labeled as synthetic.
    """
    settings = get_settings()
    sample_dir = sample_dir or settings.sample_data_path

    postings = []

    # Load from JSON files
    for json_file in sample_dir.glob("*.json"):
        with open(json_file) as f:
            data = json.load(f)

        if isinstance(data, list):
            for item in data:
                posting = _parse_raw_posting(item)
                if posting:
                    postings.append(posting)
        elif isinstance(data, dict):
            posting = _parse_raw_posting(data)
            if posting:
                postings.append(posting)

    # Load from CSV files
    for csv_file in sample_dir.glob("*.csv"):
        df = pd.read_csv(csv_file)
        for _, row in df.iterrows():
            posting = _parse_raw_posting(row.to_dict())
            if posting:
                postings.append(posting)

    return postings


def _parse_raw_posting(raw: dict[str, Any]) -> JobPosting | None:
    """Parse raw posting data into JobPosting model."""
    try:
        # Extract basic fields with fallbacks
        title = raw.get("title") or raw.get("job_title") or ""
        if not title:
            return None

        company = raw.get("company") or raw.get("company_name") or "Company"
        location = raw.get("location") or raw.get("city") or "Remote"
        description = raw.get("description") or raw.get("job_description") or ""

        # Normalize fields
        title = normalize_title(title)
        location = normalize_location(location)
        seniority = raw.get("seniority") or infer_seniority(title, description)

        # Extract skills from description
        skills = raw.get("skills", [])
        if isinstance(skills, str):
            skills = [s.strip() for s in skills.split(",")]

        if not skills and description:
            extracted = extract_skills_rule_based(description)
            skills = extracted.technical_skills + extracted.tools

        # Extract requirements
        requirements = raw.get("requirements", [])
        if isinstance(requirements, str):
            requirements = [r.strip() for r in requirements.split("\n") if r.strip()]

        # Extract salary
        salary_min = raw.get("salary_min")
        salary_max = raw.get("salary_max")

        if not salary_min and not salary_max and description:
            salary_min, salary_max = extract_salary_range(description)

        # Generate ID if not present
        posting_id = raw.get("id") or raw.get("posting_id")
        if not posting_id:
            posting_id = f"{company[:3]}_{title[:10]}_{hash(description) % 10000}".replace(" ", "_")

        # Parse date
        posted_date = None
        if raw.get("posted_date"):
            try:
                posted_date = date.fromisoformat(str(raw["posted_date"])[:10])
            except (ValueError, TypeError):
                posted_date = date.today() - timedelta(days=7)

        return JobPosting(
            id=str(posting_id),
            title=title,
            company=company,
            location=location,
            seniority=seniority,
            employment_type=raw.get("employment_type", "full-time"),
            description=description,
            requirements=requirements,
            skills=skills,
            salary_min=salary_min,
            salary_max=salary_max,
            posted_date=posted_date,
            source=raw.get("source", "sample"),
            url=raw.get("url"),
        )
    except Exception:
        return None


def ingest_sample_data(db: JobDatabase | None = None) -> int:
    """
    Load sample data and store in database.

    Returns the number of postings ingested.
    """
    postings = load_sample_data()

    if db is None:
        db = JobDatabase()

    count = db.insert_postings_batch(postings)
    return count


def load_from_dataframe(df: pd.DataFrame) -> list[JobPosting]:
    """Load job postings from a pandas DataFrame."""
    postings = []
    for _, row in df.iterrows():
        posting = _parse_raw_posting(row.to_dict())
        if posting:
            postings.append(posting)
    return postings
