"""
Database operations using DuckDB for job postings storage.

DuckDB provides fast analytical queries and easy pandas integration.
"""

from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from .config import get_settings
from .models import JobPosting


class JobDatabase:
    """DuckDB-based storage for job postings."""

    def __init__(self, db_path: Path | None = None):
        """Initialize database connection."""
        settings = get_settings()
        self.db_path = db_path or settings.database_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = duckdb.connect(str(self.db_path))
        self._init_schema()

    def _init_schema(self) -> None:
        """Create tables if they don't exist."""
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS job_postings (
                id VARCHAR PRIMARY KEY,
                title VARCHAR NOT NULL,
                company VARCHAR NOT NULL,
                location VARCHAR NOT NULL,
                seniority VARCHAR NOT NULL,
                employment_type VARCHAR DEFAULT 'full-time',
                description VARCHAR NOT NULL,
                requirements VARCHAR[],
                skills VARCHAR[],
                salary_min DOUBLE,
                salary_max DOUBLE,
                posted_date DATE,
                source VARCHAR DEFAULT 'sample',
                url VARCHAR
            )
        """)

    def insert_posting(self, posting: JobPosting) -> None:
        """Insert a single job posting."""
        self.conn.execute(
            """
            INSERT OR REPLACE INTO job_postings
            (id, title, company, location, seniority, employment_type,
             description, requirements, skills, salary_min, salary_max,
             posted_date, source, url)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                posting.id,
                posting.title,
                posting.company,
                posting.location,
                posting.seniority,
                posting.employment_type,
                posting.description,
                posting.requirements,
                posting.skills,
                posting.salary_min,
                posting.salary_max,
                posting.posted_date,
                posting.source,
                posting.url,
            ],
        )

    def insert_postings_batch(self, postings: list[JobPosting]) -> int:
        """Insert multiple job postings efficiently."""
        if not postings:
            return 0

        pd.DataFrame([p.model_dump() for p in postings])

        # Create a temporary table and insert
        self.conn.execute("DROP TABLE IF EXISTS temp_postings")
        self.conn.execute("CREATE TEMP TABLE temp_postings AS SELECT * FROM df")

        self.conn.execute("""
            INSERT OR REPLACE INTO job_postings
            SELECT * FROM temp_postings
        """)

        self.conn.execute("DROP TABLE temp_postings")

        return len(postings)

    def get_posting(self, posting_id: str) -> JobPosting | None:
        """Get a single posting by ID."""
        result = self.conn.execute(
            "SELECT * FROM job_postings WHERE id = ?",
            [posting_id],
        ).fetchone()

        if not result:
            return None

        return self._row_to_posting(result)

    def get_all_postings(self) -> list[JobPosting]:
        """Get all job postings."""
        results = self.conn.execute("SELECT * FROM job_postings").fetchall()
        return [self._row_to_posting(row) for row in results]

    def search_postings(
        self,
        query: str | None = None,
        location: str | None = None,
        seniority: str | None = None,
        skills: list[str] | None = None,
        min_salary: float | None = None,
        limit: int = 100,
    ) -> list[JobPosting]:
        """Search postings with filters."""
        conditions = []
        params: list[Any] = []

        if query:
            conditions.append(
                "(LOWER(title) LIKE ? OR LOWER(description) LIKE ? OR LOWER(company) LIKE ?)"
            )
            q = f"%{query.lower()}%"
            params.extend([q, q, q])

        if location:
            conditions.append("LOWER(location) LIKE ?")
            params.append(f"%{location.lower()}%")

        if seniority:
            conditions.append("LOWER(seniority) = ?")
            params.append(seniority.lower())

        if skills:
            # Match any of the provided skills
            skill_conditions = []
            for skill in skills:
                skill_conditions.append("array_contains(skills, ?)")
                params.append(skill)
            conditions.append(f"({' OR '.join(skill_conditions)})")

        if min_salary is not None:
            conditions.append("(salary_min >= ? OR salary_max >= ?)")
            params.extend([min_salary, min_salary])

        where_clause = " AND ".join(conditions) if conditions else "1=1"

        results = self.conn.execute(
            f"SELECT * FROM job_postings WHERE {where_clause} LIMIT ?",
            params + [limit],
        ).fetchall()

        return [self._row_to_posting(row) for row in results]

    def get_skill_statistics(self) -> pd.DataFrame:
        """Get skill frequency statistics."""
        return self.conn.execute("""
            SELECT
                skill,
                COUNT(*) as count,
                ROUND(COUNT(*) * 100.0 / (SELECT COUNT(*) FROM job_postings), 2) as percentage
            FROM (
                SELECT UNNEST(skills) as skill
                FROM job_postings
            )
            GROUP BY skill
            ORDER BY count DESC
        """).df()

    def get_location_statistics(self) -> pd.DataFrame:
        """Get job distribution by location."""
        return self.conn.execute("""
            SELECT
                location,
                COUNT(*) as count,
                ROUND(AVG(salary_min), 0) as avg_min_salary,
                ROUND(AVG(salary_max), 0) as avg_max_salary
            FROM job_postings
            GROUP BY location
            ORDER BY count DESC
        """).df()

    def get_salary_statistics(self) -> pd.DataFrame:
        """Get salary range statistics by role."""
        return self.conn.execute("""
            SELECT
                title,
                seniority,
                COUNT(*) as job_count,
                ROUND(AVG(salary_min), 0) as avg_min_salary,
                ROUND(AVG(salary_max), 0) as avg_max_salary,
                ROUND(MIN(salary_min), 0) as min_salary,
                ROUND(MAX(salary_max), 0) as max_salary
            FROM job_postings
            WHERE salary_min IS NOT NULL OR salary_max IS NOT NULL
            GROUP BY title, seniority
            ORDER BY avg_max_salary DESC
        """).df()

    def get_seniority_distribution(self) -> dict[str, int]:
        """Get job count by seniority level."""
        result = self.conn.execute("""
            SELECT seniority, COUNT(*) as count
            FROM job_postings
            GROUP BY seniority
        """).fetchall()
        return {row[0]: row[1] for row in result}

    def count_postings(self) -> int:
        """Get total number of postings."""
        result = self.conn.execute("SELECT COUNT(*) FROM job_postings").fetchone()
        return result[0] if result else 0

    def clear(self) -> None:
        """Remove all postings."""
        self.conn.execute("DELETE FROM job_postings")

    def _row_to_posting(self, row: tuple) -> JobPosting:
        """Convert database row to JobPosting model."""
        return JobPosting(
            id=row[0],
            title=row[1],
            company=row[2],
            location=row[3],
            seniority=row[4],
            employment_type=row[5],
            description=row[6],
            requirements=row[7] or [],
            skills=row[8] or [],
            salary_min=row[9],
            salary_max=row[10],
            posted_date=row[11],
            source=row[12],
            url=row[13],
        )

    def close(self) -> None:
        """Close database connection."""
        self.conn.close()

    def __enter__(self) -> "JobDatabase":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
