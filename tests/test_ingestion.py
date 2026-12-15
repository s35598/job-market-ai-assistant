"""
Tests for data ingestion and parsing functionality.
"""


from job_market_ai.ingestion import (
    extract_salary_range,
    infer_seniority,
    normalize_location,
    normalize_title,
)


class TestNormalizeTitle:
    """Tests for job title normalization."""

    def test_basic_title(self):
        result = normalize_title("python developer")
        assert "Developer" in result

    def test_jr_abbreviation(self):
        result = normalize_title("Jr. Python Developer")
        assert "Junior" in result

    def test_sr_abbreviation(self):
        result = normalize_title("Sr. Software Engineer")
        assert "Senior" in result

    def test_dev_abbreviation(self):
        result = normalize_title("Python Dev")
        assert "Developer" in result

    def test_whitespace(self):
        result = normalize_title("  Python Developer  ")
        assert result == "Python Developer"


class TestNormalizeLocation:
    """Tests for location normalization."""

    def test_remote(self):
        assert normalize_location("Remote") == "Remote"

    def test_remote_eu(self):
        assert "EU" in normalize_location("Remote EU")

    def test_remote_poland(self):
        assert "Poland" in normalize_location("Remote Poland")

    def test_warsaw(self):
        result = normalize_location("warsaw")
        assert "Warsaw" in result
        assert "Poland" in result

    def test_warszawa(self):
        result = normalize_location("Warszawa")
        assert "Warsaw" in result

    def test_krakow(self):
        result = normalize_location("krakow")
        assert "Poland" in result

    def test_cracow(self):
        result = normalize_location("Cracow")
        assert "Poland" in result

    def test_wroclaw(self):
        result = normalize_location("wroclaw")
        assert "Poland" in result


class TestInferSeniority:
    """Tests for seniority level inference."""

    def test_intern_title(self):
        assert infer_seniority("Software Engineering Intern") == "intern"

    def test_internship_title(self):
        assert infer_seniority("Data Science Internship") == "intern"

    def test_junior_title(self):
        assert infer_seniority("Junior Python Developer") == "junior"

    def test_entry_level(self):
        assert infer_seniority("Entry Level Developer") == "junior"

    def test_graduate(self):
        assert infer_seniority("Graduate Software Engineer") == "junior"

    def test_senior_title(self):
        assert infer_seniority("Senior Backend Engineer") == "senior"

    def test_lead_title(self):
        assert infer_seniority("Lead Developer") == "senior"

    def test_mid_title(self):
        assert infer_seniority("Mid-Level Developer") == "mid"

    def test_ambiguous_defaults_to_junior(self):
        assert infer_seniority("Software Developer") == "junior"

    def test_uses_description(self):
        result = infer_seniority("Developer", "Looking for an intern to join our team")
        assert result == "intern"


class TestExtractSalaryRange:
    """Tests for salary extraction from text."""

    def test_basic_range_pln(self):
        text = "Salary: 8000-12000 PLN"
        min_sal, max_sal = extract_salary_range(text)

        assert min_sal == 8000
        assert max_sal == 12000

    def test_range_with_spaces(self):
        text = "8 000 - 12 000 PLN"
        min_sal, max_sal = extract_salary_range(text)

        assert min_sal == 8000
        assert max_sal == 12000

    def test_k_notation(self):
        text = "Salary 8k-12k PLN"
        min_sal, max_sal = extract_salary_range(text)

        assert min_sal == 8000
        assert max_sal == 12000

    def test_no_salary(self):
        text = "Competitive salary based on experience"
        min_sal, max_sal = extract_salary_range(text)

        assert min_sal is None
        assert max_sal is None

    def test_zl_currency(self):
        text = "Wynagrodzenie: 10000-15000 zł"
        min_sal, max_sal = extract_salary_range(text)

        assert min_sal == 10000
        assert max_sal == 15000
