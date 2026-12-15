# Sample Job Postings Data

This directory contains **synthetic sample data** for demonstration and testing purposes.

## Important Notice

**This data is entirely synthetic/fictional.** No real company information, PII, or actual job postings are included.

- Company names are fictional (e.g., "TechCo Alpha", "DataWorks Beta")
- All details are generated for educational purposes
- Salary ranges are approximate market estimates for Poland (2024)

## Files

- `junior_developer_jobs.json` - Software development roles
- `data_roles.json` - Data science, data engineering, and analytics roles
- `devops_cloud_jobs.json` - DevOps and cloud engineering roles

## Data Schema

Each job posting contains:
- `id`: Unique identifier
- `title`: Job title
- `company`: Company name (fictional)
- `location`: City or remote status
- `seniority`: intern, junior, mid, or senior
- `employment_type`: full-time, part-time, contract
- `description`: Full job description
- `requirements`: List of requirements
- `skills`: List of required/preferred skills
- `salary_min`, `salary_max`: Monthly salary in PLN (when available)
- `posted_date`: Date posted (ISO format)
- `source`: Data source identifier

## Usage

```python
from job_market_ai.ingestion import load_sample_data

postings = load_sample_data()
print(f"Loaded {len(postings)} sample job postings")
```
