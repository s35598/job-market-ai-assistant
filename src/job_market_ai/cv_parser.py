"""
CV/Resume parsing and analysis.

Extracts text from PDF and plain text CVs, and analyzes
skills and experience.
"""

import io
import re
from pathlib import Path

from .models import CVData
from .skills import extract_skills_hybrid


def extract_text_from_pdf(file_content: bytes) -> str:
    """
    Extract text content from a PDF file.

    Args:
        file_content: Raw PDF file bytes

    Returns:
        Extracted text content
    """
    from PyPDF2 import PdfReader

    reader = PdfReader(io.BytesIO(file_content))
    text_parts = []

    for page in reader.pages:
        text = page.extract_text()
        if text:
            text_parts.append(text)

    return "\n".join(text_parts)


def extract_text_from_file(file_path: Path) -> str:
    """
    Extract text from a file (PDF or plain text).

    Args:
        file_path: Path to the file

    Returns:
        Extracted text content
    """
    if file_path.suffix.lower() == ".pdf":
        with open(file_path, "rb") as f:
            return extract_text_from_pdf(f.read())
    else:
        # Assume plain text
        with open(file_path, encoding="utf-8") as f:
            return f.read()


def estimate_experience_years(text: str) -> float | None:
    """
    Estimate years of experience from CV text.

    Looks for patterns like "X years of experience" or date ranges.
    """
    # Look for explicit mentions
    patterns = [
        r"(\d+)\+?\s*years?\s*(?:of\s*)?experience",
        r"experience[:\s]+(\d+)\+?\s*years?",
        r"(\d+)\+?\s*years?\s*in\s*(?:software|programming|development|data)",
    ]

    for pattern in patterns:
        match = re.search(pattern, text.lower())
        if match:
            try:
                return float(match.group(1))
            except ValueError:
                continue

    # Look for work history date ranges
    year_pattern = r"(20\d{2})\s*[-–]\s*(20\d{2}|present|current|now)"
    matches = re.findall(year_pattern, text.lower())

    if matches:
        total_years = 0.0
        for start, end in matches:
            start_year = int(start)
            if end in ("present", "current", "now"):
                end_year = 2024
            else:
                end_year = int(end)
            total_years += max(0, end_year - start_year)

        return total_years if total_years > 0 else None

    return None


def extract_education(text: str) -> list[str]:
    """Extract education information from CV text."""
    education = []

    # Common degree patterns
    degree_patterns = [
        r"(?:bachelor|b\.?s\.?|b\.?sc\.?|licencjat)['\s]+(?:in\s+|of\s+)?([^\n,]+)",
        r"(?:master|m\.?s\.?|m\.?sc\.?|magister)['\s]+(?:in\s+|of\s+)?([^\n,]+)",
        r"(?:ph\.?d\.?|doctor)['\s]+(?:in\s+|of\s+)?([^\n,]+)",
        r"(?:computer science|informatyka|data science|mathematics)",
    ]

    for pattern in degree_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        for match in matches:
            if isinstance(match, str) and len(match) > 2:
                education.append(match.strip().title())

    return list(set(education))


def extract_projects(text: str) -> list[str]:
    """Extract project mentions from CV text."""
    projects = []

    # Look for sections labeled "Projects"
    project_section = re.search(
        r"(?:projects?|portfolio)[\s:]+(.+?)(?=\n\n|\Z|education|experience|skills)",
        text,
        re.IGNORECASE | re.DOTALL,
    )

    if project_section:
        section_text = project_section.group(1)
        # Split by common delimiters
        lines = re.split(r"\n|•|●|▪|◦|-\s", section_text)
        for line in lines:
            line = line.strip()
            if len(line) > 10 and not line.startswith("http"):
                projects.append(line[:100])  # Truncate long descriptions

    return projects[:5]  # Limit to 5 projects


def parse_cv(content: str | bytes, filename: str = "") -> CVData:
    """
    Parse a CV and extract structured data.

    Args:
        content: CV content (text or PDF bytes)
        filename: Original filename (used to detect format)

    Returns:
        CVData with extracted information
    """
    # Extract text if PDF
    if isinstance(content, bytes):
        text = extract_text_from_pdf(content)
    elif filename.lower().endswith(".pdf"):
        text = extract_text_from_pdf(content.encode())
    else:
        text = content

    # Clean up text
    text = re.sub(r"\s+", " ", text)
    text = text.strip()

    # Extract skills
    skills = extract_skills_hybrid(text)

    # Estimate experience
    experience_years = estimate_experience_years(text)

    # Extract education
    education = extract_education(text)

    # Extract projects
    projects = extract_projects(text)

    return CVData(
        raw_text=text,
        skills=skills,
        experience_years=experience_years,
        education=education,
        projects=projects,
    )


def parse_cv_file(file_path: Path) -> CVData:
    """
    Parse a CV from a file path.

    Args:
        file_path: Path to the CV file

    Returns:
        CVData with extracted information
    """
    if file_path.suffix.lower() == ".pdf":
        with open(file_path, "rb") as f:
            return parse_cv(f.read(), file_path.name)
    else:
        with open(file_path, encoding="utf-8") as f:
            return parse_cv(f.read(), file_path.name)
