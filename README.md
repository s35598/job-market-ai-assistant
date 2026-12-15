# 🎯 Job Market AI Assistant

> A RAG-powered tool for understanding the junior/intern tech job market and matching your skills to opportunities.

[![CI](https://github.com/s35598/job-market-ai-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/s35598/job-market-ai-assistant/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 📋 Project Overview

**Job Market AI Assistant** is a portfolio project that demonstrates practical AI/ML engineering skills through a useful application: helping students understand the tech job market and identify skill gaps.

### Key Features

- 🔍 **Semantic Job Search** - Find relevant jobs using natural language, not just keywords
- 💬 **RAG-Powered Q&A** - Ask questions like "What skills are most in demand for junior data engineers?"
- 📄 **CV Matching** - Upload your CV to find matching jobs and identify missing skills
- 📊 **Market Analytics** - Visualize skill demand, salary ranges, and job distribution
- 🔌 **Pluggable LLM** - Works with OpenAI, Anthropic, Ollama, or no API at all (fallback mode)

## 🏗️ Architecture

```mermaid
graph TB
    subgraph "User Interface"
        UI[Streamlit App]
        API[FastAPI Backend]
    end
    
    subgraph "Core Engine"
        RAG[RAG Engine]
        Match[CV Matcher]
        Analytics[Analytics]
    end
    
    subgraph "AI Services"
        Embed[Sentence Transformers<br/>Embedding Service]
        LLM[LLM Provider<br/>OpenAI / Anthropic / Ollama / Fallback]
    end
    
    subgraph "Storage"
        Vector[FAISS<br/>Vector Store]
        DB[(DuckDB<br/>Database)]
    end
    
    UI --> RAG
    UI --> Match
    UI --> Analytics
    API --> RAG
    API --> Match
    
    RAG --> Embed
    RAG --> LLM
    RAG --> Vector
    Match --> Embed
    Match --> Vector
    
    RAG --> DB
    Match --> DB
    Analytics --> DB
    Embed --> Vector
```

## 🛠️ Tech Stack

| Component | Technology | Why |
|-----------|------------|-----|
| **Embeddings** | sentence-transformers | Local, fast, good quality |
| **Vector Store** | FAISS / ChromaDB | Efficient similarity search |
| **Database** | DuckDB | Fast analytics, pandas integration |
| **LLM** | OpenAI / Anthropic / Ollama | Pluggable providers |
| **Web UI** | Streamlit | Rapid prototyping, clean UI |
| **API** | FastAPI | Modern async Python API |
| **Data** | pandas | Data manipulation |
| **Charts** | Plotly | Interactive visualizations |

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- pip or uv

### Installation

```bash
# Clone the repository
git clone https://github.com/s35598/job-market-ai-assistant.git
cd job-market-ai-assistant

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -e .

# Copy environment template
cp .env.example .env
```

### Running the App

```bash
# Start the Streamlit UI
make run-ui
# Or: streamlit run src/job_market_ai/app.py

# Open http://localhost:8501 in your browser
```

**No API key needed!** The app works in fallback mode with extractive summarization.

### Optional: Enable LLM

Edit `.env` to add your API key:

```bash
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-your-key-here
```

## 📱 Features in Detail

### 1. Semantic Search & RAG Q&A

Ask natural language questions about the job market:

- *"What skills are most requested for junior data engineers in Warsaw?"*
- *"What's the typical salary range for Python developers?"*
- *"Which cities have the most junior positions?"*

The system retrieves relevant job postings and generates answers with cited sources.

### 2. CV Matching

Upload your CV (PDF or text) to:

- Find the top matching job postings with match scores
- See which of your skills match each job
- Identify missing skills ranked by market demand
- Get personalized recommendations for skill development

### 3. Market Analytics

Interactive dashboards showing:

- Top 20 most in-demand skills
- Job distribution by location
- Salary ranges by role
- Seniority level distribution

## 📂 Project Structure

```
job-market-ai-assistant/
├── src/job_market_ai/
│   ├── __init__.py
│   ├── config.py          # Configuration management
│   ├── models.py          # Pydantic data models
│   ├── database.py        # DuckDB operations
│   ├── ingestion.py       # Data loading & normalization
│   ├── skills.py          # Skill extraction (rule + embedding)
│   ├── embeddings.py      # Embedding generation & vector store
│   ├── llm.py             # LLM provider abstraction
│   ├── rag.py             # RAG engine
│   ├── cv_parser.py       # CV parsing & analysis
│   ├── matcher.py         # CV to job matching
│   ├── analytics.py       # Market analytics & charts
│   ├── app.py             # Streamlit UI
│   ├── api.py             # FastAPI backend
│   └── cli.py             # Command-line interface
├── data/
│   └── sample/            # Synthetic job postings (150-300)
├── tests/                 # pytest tests
├── docs/
│   └── HOW_IT_WORKS.md    # Technical deep dive
├── .github/workflows/     # CI/CD
├── Dockerfile
├── Makefile
├── pyproject.toml
└── README.md
```

## 🧪 Development

### Running Tests

```bash
# Run all tests
make test

# Run with coverage
make test-cov
```

### Linting

```bash
# Check code style
make lint

# Auto-format code
make format
```

### CLI Commands

```bash
# Ingest sample data
python -m job_market_ai.cli ingest

# Ask a question
python -m job_market_ai.cli query "What Python frameworks are in demand?"

# Search jobs
python -m job_market_ai.cli search "data science intern"

# Show statistics
python -m job_market_ai.cli stats
```

## 🐳 Docker

```bash
# Build image
make docker-build

# Run container
make docker-run

# Or manually:
docker build -t job-market-ai:latest .
docker run -p 8501:8501 job-market-ai:latest
```

## 📖 Example Queries & Outputs

### Example: Skill Analysis

**Query:** *"What are the top 5 skills for junior backend developers?"*

**Answer:**
> Based on 45 junior backend developer postings:
> 
> 1. **Python** - 89% of postings
> 2. **SQL** - 82% of postings
> 3. **Git** - 78% of postings
> 4. **Docker** - 56% of postings
> 5. **PostgreSQL** - 51% of postings
> 
> *Sources: [1] Junior Python Developer at TechCorp, [2] Junior Backend Engineer at CloudFirst...*

### Example: CV Match

**Input:** CV with Python, SQL, Git, React skills

**Output:**
| Rank | Job | Match Score | Matched Skills | Missing Skills |
|------|-----|-------------|----------------|----------------|
| 1 | Junior Python Developer | 85% | Python, SQL, Git | Django |
| 2 | Junior Full Stack Dev | 78% | Python, React, Git | Node.js |
| 3 | Junior Data Analyst | 72% | Python, SQL | Tableau |

## ⚠️ Limitations & Next Steps

### Current Limitations

- Sample data only (~200 synthetic postings) - not real job data
- Skill extraction may miss domain-specific terms
- Fallback mode provides basic answers without LLM sophistication
- CV parsing works best with well-formatted documents

### Future Improvements

- [ ] Add real job data sources (public APIs)
- [ ] Implement skill taxonomy expansion via LLM
- [ ] Add interview question suggestions based on job requirements
- [ ] Support for more CV formats (LinkedIn export, etc.)
- [ ] User accounts and saved searches
- [ ] Job market trend analysis over time

## 📚 Learn More

- [HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md) - Technical deep dive for interviews
- [Sample Data README](data/sample/README.md) - About the synthetic dataset

## 👤 Author

**Eren Can Kilic**  
2nd-year Computer Science Student | Warsaw  
*Looking for Data/AI/Software internships*

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

<p align="center">
  Built with ❤️ as a portfolio project demonstrating AI/ML engineering skills
</p>
