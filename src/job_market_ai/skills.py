"""
Skill extraction using rule-based matching and embeddings.

Combines keyword matching with semantic similarity for robust skill detection.
"""

import re
from functools import lru_cache

from sentence_transformers import SentenceTransformer

from .config import get_settings
from .models import ExtractedSkills

# Comprehensive skill taxonomy for tech roles
TECHNICAL_SKILLS = {
    # Programming Languages
    "python",
    "java",
    "javascript",
    "typescript",
    "c++",
    "c#",
    "go",
    "rust",
    "kotlin",
    "swift",
    "ruby",
    "php",
    "scala",
    "r",
    "matlab",
    "julia",
    # Web Technologies
    "html",
    "css",
    "react",
    "vue",
    "angular",
    "node.js",
    "express",
    "django",
    "flask",
    "fastapi",
    "spring",
    "spring boot",
    "asp.net",
    "next.js",
    "svelte",
    # Data & ML
    "sql",
    "nosql",
    "pandas",
    "numpy",
    "scikit-learn",
    "tensorflow",
    "pytorch",
    "keras",
    "spark",
    "hadoop",
    "airflow",
    "dbt",
    "mlflow",
    "hugging face",
    "transformers",
    "langchain",
    "llm",
    "machine learning",
    "deep learning",
    "natural language processing",
    "nlp",
    "computer vision",
    "data analysis",
    "data engineering",
    "data science",
    "etl",
    "data pipeline",
    # Databases
    "postgresql",
    "mysql",
    "mongodb",
    "redis",
    "elasticsearch",
    "cassandra",
    "dynamodb",
    "sqlite",
    "oracle",
    "sql server",
    "snowflake",
    "bigquery",
    "clickhouse",
    "duckdb",
    # Cloud & DevOps
    "aws",
    "azure",
    "gcp",
    "google cloud",
    "docker",
    "kubernetes",
    "terraform",
    "ansible",
    "jenkins",
    "gitlab ci",
    "github actions",
    "ci/cd",
    "linux",
    "bash",
    "shell scripting",
    "nginx",
    "apache",
    # Other
    "git",
    "rest api",
    "graphql",
    "microservices",
    "agile",
    "scrum",
    "jira",
    "confluence",
    "api design",
    "system design",
    "testing",
    "unit testing",
    "pytest",
    "jest",
    "selenium",
    "cypress",
}

SOFT_SKILLS = {
    "communication",
    "teamwork",
    "problem solving",
    "critical thinking",
    "leadership",
    "time management",
    "adaptability",
    "creativity",
    "attention to detail",
    "analytical thinking",
    "collaboration",
    "presentation skills",
    "project management",
    "stakeholder management",
}

TOOLS = {
    "vs code",
    "visual studio",
    "intellij",
    "pycharm",
    "jupyter",
    "postman",
    "figma",
    "tableau",
    "power bi",
    "looker",
    "metabase",
    "grafana",
    "prometheus",
    "datadog",
    "splunk",
    "new relic",
    "sentry",
}

LANGUAGES = {
    "english",
    "polish",
    "german",
    "french",
    "spanish",
    "mandarin",
    "japanese",
    "korean",
    "russian",
    "portuguese",
    "italian",
}

CERTIFICATIONS = {
    "aws certified",
    "azure certified",
    "gcp certified",
    "kubernetes certified",
    "pmp",
    "scrum master",
    "data engineer",
    "machine learning engineer",
    "solutions architect",
    "devops engineer",
    "security+",
    "cissp",
}


def normalize_text(text: str) -> str:
    """Normalize text for skill matching."""
    text = text.lower()
    text = re.sub(r"[^\w\s\+\#\.]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_skills_rule_based(text: str) -> ExtractedSkills:
    """
    Extract skills using rule-based keyword matching.

    Uses a predefined taxonomy of skills and fuzzy matching
    to identify skills mentioned in the text.
    """
    normalized = normalize_text(text)

    found_technical = []
    found_soft = []
    found_tools = []
    found_languages = []
    found_certs = []

    # Match against skill taxonomies
    for skill in TECHNICAL_SKILLS:
        # Create pattern that matches whole words
        pattern = r"\b" + re.escape(skill) + r"\b"
        if re.search(pattern, normalized):
            found_technical.append(skill.title() if len(skill) > 3 else skill.upper())

    for skill in SOFT_SKILLS:
        pattern = r"\b" + re.escape(skill) + r"\b"
        if re.search(pattern, normalized):
            found_soft.append(skill.title())

    for tool in TOOLS:
        pattern = r"\b" + re.escape(tool) + r"\b"
        if re.search(pattern, normalized):
            found_tools.append(tool.title())

    for lang in LANGUAGES:
        pattern = r"\b" + re.escape(lang) + r"\b"
        if re.search(pattern, normalized):
            found_languages.append(lang.title())

    for cert in CERTIFICATIONS:
        pattern = r"\b" + re.escape(cert) + r"\b"
        if re.search(pattern, normalized):
            found_certs.append(cert.title())

    return ExtractedSkills(
        technical_skills=sorted(set(found_technical)),
        soft_skills=sorted(set(found_soft)),
        tools=sorted(set(found_tools)),
        languages=sorted(set(found_languages)),
        certifications=sorted(set(found_certs)),
    )


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """Load and cache the sentence transformer model."""
    settings = get_settings()
    return SentenceTransformer(settings.embedding_model)


def get_skill_embeddings() -> dict[str, list[float]]:
    """
    Get embeddings for all known skills.

    Used for semantic skill matching when exact matches fail.
    """
    model = get_embedding_model()
    all_skills = list(TECHNICAL_SKILLS | SOFT_SKILLS | TOOLS)
    embeddings = model.encode(all_skills, convert_to_numpy=True)
    return dict(zip(all_skills, embeddings.tolist(), strict=False))


def extract_skills_semantic(
    text: str,
    threshold: float = 0.6,
) -> list[str]:
    """
    Extract skills using semantic similarity.

    Finds skills that are semantically similar to phrases in the text,
    even if not exactly matching the taxonomy.
    """
    import numpy as np

    model = get_embedding_model()

    # Split text into chunks for embedding
    sentences = re.split(r"[.!?\n]", text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 10]

    if not sentences:
        return []

    # Embed text chunks
    text_embeddings = model.encode(sentences, convert_to_numpy=True)

    # Get skill embeddings
    all_skills = list(TECHNICAL_SKILLS | SOFT_SKILLS | TOOLS)
    skill_embeddings = model.encode(all_skills, convert_to_numpy=True)

    # Compute similarities
    found_skills = set()
    for text_emb in text_embeddings:
        # Cosine similarity
        similarities = np.dot(skill_embeddings, text_emb) / (
            np.linalg.norm(skill_embeddings, axis=1) * np.linalg.norm(text_emb)
        )

        # Find skills above threshold
        for idx, sim in enumerate(similarities):
            if sim >= threshold:
                found_skills.add(all_skills[idx])

    return sorted(found_skills)


def extract_skills_hybrid(text: str) -> ExtractedSkills:
    """
    Extract skills using both rule-based and semantic approaches.

    Combines exact matching with embedding similarity for robust detection.
    """
    # First, get rule-based matches
    rule_based = extract_skills_rule_based(text)

    # Then, get semantic matches for additional coverage
    try:
        semantic_skills = extract_skills_semantic(text, threshold=0.65)

        # Add semantic matches that weren't caught by rules
        all_rule_skills = {s.lower() for s in rule_based.all_skills()}

        for skill in semantic_skills:
            if skill.lower() not in all_rule_skills:
                # Categorize the new skill
                if skill in TECHNICAL_SKILLS:
                    rule_based.technical_skills.append(skill.title())
                elif skill in SOFT_SKILLS:
                    rule_based.soft_skills.append(skill.title())
                elif skill in TOOLS:
                    rule_based.tools.append(skill.title())

        # Deduplicate and sort
        rule_based.technical_skills = sorted(set(rule_based.technical_skills))
        rule_based.soft_skills = sorted(set(rule_based.soft_skills))
        rule_based.tools = sorted(set(rule_based.tools))
    except Exception:
        # If semantic extraction fails, return rule-based only
        pass

    return rule_based


def calculate_skill_overlap(
    skills1: list[str],
    skills2: list[str],
) -> tuple[list[str], list[str], float]:
    """
    Calculate overlap between two skill sets.

    Returns:
        Tuple of (matched_skills, missing_skills, overlap_score)
    """
    set1 = {s.lower() for s in skills1}
    set2 = {s.lower() for s in skills2}

    matched = set1 & set2
    missing = set2 - set1

    if not set2:
        return [], [], 1.0

    overlap_score = len(matched) / len(set2)

    # Preserve original casing
    matched_original = [s for s in skills2 if s.lower() in matched]
    missing_original = [s for s in skills2 if s.lower() in missing]

    return matched_original, missing_original, overlap_score
