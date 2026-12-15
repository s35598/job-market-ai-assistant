# How It Works: Technical Deep Dive

This document explains the key technical concepts behind the Job Market AI Assistant. It's written to help you understand and explain the project in interviews.

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Text Embeddings](#text-embeddings)
3. [Vector Search](#vector-search)
4. [RAG (Retrieval-Augmented Generation)](#rag-retrieval-augmented-generation)
5. [CV Matching Algorithm](#cv-matching-algorithm)
6. [Skill Extraction](#skill-extraction)

---

## Architecture Overview

The system has four main components:

```
┌─────────────────────────────────────────────────────────────────┐
│                        User Interface                            │
│                   (Streamlit / FastAPI)                          │
└───────────────────────────┬─────────────────────────────────────┘
                            │
        ┌───────────────────┼───────────────────┐
        ▼                   ▼                   ▼
┌───────────────┐  ┌───────────────┐  ┌───────────────┐
│   RAG Engine  │  │  CV Matcher   │  │  Analytics    │
│               │  │               │  │               │
│ • Query       │  │ • Parse CV    │  │ • Statistics  │
│ • Search      │  │ • Match Jobs  │  │ • Charts      │
│ • Answer      │  │ • Find Gaps   │  │ • Trends      │
└───────┬───────┘  └───────┬───────┘  └───────┬───────┘
        │                  │                   │
        └──────────────────┼───────────────────┘
                           ▼
            ┌─────────────────────────────┐
            │        Core Services        │
            │                             │
            │  ┌─────────┐  ┌──────────┐  │
            │  │Embedding│  │  Vector  │  │
            │  │ Service │  │  Store   │  │
            │  └────┬────┘  └────┬─────┘  │
            │       │            │        │
            │       └─────┬──────┘        │
            │             ▼               │
            │      ┌───────────┐          │
            │      │  Database │          │
            │      │  (DuckDB) │          │
            │      └───────────┘          │
            └─────────────────────────────┘
```

**Data Flow:**
1. Job postings are ingested, cleaned, and stored in DuckDB
2. Each posting is converted to an embedding vector
3. Vectors are stored in FAISS for fast similarity search
4. User queries are embedded and matched against stored vectors
5. Relevant postings are retrieved and used to generate answers

---

## Text Embeddings

### What are Embeddings?

An embedding is a **vector representation** of text - essentially a list of numbers that captures the "meaning" of the text in a mathematical form.

**Example:**
```
"Python developer" → [0.23, -0.15, 0.87, ..., 0.12]  (384 dimensions)
"Java programmer"  → [0.21, -0.18, 0.84, ..., 0.14]  (similar vector!)
"Marketing job"    → [-0.45, 0.72, -0.11, ..., 0.56] (very different)
```

### Why Use Embeddings?

Traditional keyword search fails when:
- User searches "ML engineer" but job posting says "Machine Learning Developer"
- User asks about "backend roles" but posting says "server-side development"

Embeddings capture **semantic meaning**, so similar concepts have similar vectors.

### How We Generate Embeddings

We use `sentence-transformers`, specifically the `all-MiniLM-L6-v2` model:

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')
embedding = model.encode("Python developer job in Warsaw")
# Returns a 384-dimensional vector
```

**Why this model?**
- Small and fast (can run on CPU)
- Good performance for semantic similarity
- Well-suited for job/skill matching

**What we embed for each job:**
```python
text = f"""
Title: {job.title}
Company: {job.company}
Location: {job.location}
Skills: {', '.join(job.skills)}
Description: {job.description[:1000]}
"""
```

---

## Vector Search

### The Problem

With thousands of job postings, we need to quickly find the most similar ones to a query. Comparing every posting one-by-one is too slow.

### The Solution: FAISS

FAISS (Facebook AI Similarity Search) is a library for efficient similarity search:

```python
import faiss
import numpy as np

# Create an index
dimension = 384  # embedding size
index = faiss.IndexFlatIP(dimension)  # Inner Product similarity

# Add vectors
index.add(job_embeddings)

# Search
query_vector = model.encode("Python data engineer")
distances, indices = index.search(query_vector, k=10)
```

### How Similarity is Calculated

We use **cosine similarity** (via inner product with normalized vectors):

```
similarity = cos(θ) = (A · B) / (||A|| × ||B||)
```

**Interpretation:**
- 1.0 = identical meaning
- 0.0 = unrelated
- Negative = opposite meaning (rare in practice)

### Why It's Fast

FAISS uses optimized algorithms:
- Flat index: O(n) but with SIMD optimizations
- For larger datasets: IVF (Inverted File Index) reduces to O(√n)

---

## RAG (Retrieval-Augmented Generation)

### What is RAG?

RAG combines **retrieval** (finding relevant documents) with **generation** (producing an answer). Instead of relying purely on the LLM's training data, we give it relevant context.

### Our RAG Pipeline

```
User Question
     │
     ▼
┌──────────────┐
│  Embed Query │
└──────┬───────┘
       │
       ▼
┌──────────────┐
│Vector Search │ ─► Retrieve top-k relevant job postings
└──────┬───────┘
       │
       ▼
┌──────────────┐
│Format Context│ ─► Convert postings to readable text
└──────┬───────┘
       │
       ▼
┌──────────────┐
│   LLM Call   │ ─► Generate answer using context
└──────┬───────┘
       │
       ▼
   Answer + Sources
```

### Example

**Question:** "What skills are most in demand for junior data engineers?"

**Retrieved Context (top 5 postings):**
```
[Job 1] Junior Data Engineer at DataCorp
Skills: Python, SQL, Apache Spark, AWS, Airflow
...

[Job 2] Junior Data Platform Engineer
Skills: SQL, Python, Snowflake, dbt
...
```

**Generated Answer:**
"Based on the job postings analyzed, the most requested skills for junior data engineers are:
1. Python - appears in 90% of postings
2. SQL - appears in 85% of postings
3. AWS - appears in 60% of postings
..."

### Fallback Mode (No API)

When no LLM API is configured, we use **extractive summarization**:

```python
def _answer_skill_question(self, context):
    # Parse skills from context
    skills = extract_skills_from_text(context)
    
    # Count frequencies
    skill_counts = Counter(skills)
    
    # Format response
    return f"Most requested skills:\n" + 
           "\n".join(f"- {s}: {c} times" for s, c in skill_counts.most_common(10))
```

This provides useful answers without requiring an API key!

---

## CV Matching Algorithm

### Overview

Matching a CV to jobs combines multiple signals:

```
Overall Score = 0.4 × Skill Match + 0.4 × Semantic Similarity + 0.2 × Seniority Fit
```

### 1. Skill Match Score

Exact skill overlap between CV and job requirements:

```python
def calculate_skill_overlap(cv_skills, job_skills):
    cv_set = set(skill.lower() for skill in cv_skills)
    job_set = set(skill.lower() for skill in job_skills)
    
    matched = cv_set & job_set
    missing = job_set - cv_set
    
    score = len(matched) / len(job_set) if job_set else 1.0
    
    return matched, missing, score
```

**Example:**
- CV skills: Python, SQL, Git, React
- Job requires: Python, SQL, Django, AWS
- Matched: Python, SQL (2/4 = 0.5 score)
- Missing: Django, AWS

### 2. Semantic Similarity

Even if exact skills don't match, the CV might be a good fit:

```python
cv_embedding = model.encode(cv_text)
job_embedding = model.encode(job_text)

similarity = cosine_similarity(cv_embedding, job_embedding)
```

This catches cases like:
- CV mentions "FastAPI" but job wants "Django" (both Python web frameworks)
- CV has "neural networks" but job wants "deep learning"

### 3. Seniority Fit

Aligning experience level:

```python
def seniority_match_score(cv_experience_years, job_seniority):
    ranges = {
        "intern": (0, 1),
        "junior": (0, 2),
        "mid": (2, 5),
        "senior": (5, 15),
    }
    min_exp, max_exp = ranges[job_seniority]
    
    if min_exp <= cv_experience_years <= max_exp:
        return 1.0  # Perfect fit
    else:
        # Partial score based on distance
        return max(0.3, 1 - abs(cv_experience_years - midpoint) * 0.1)
```

---

## Skill Extraction

### Hybrid Approach

We combine **rule-based** and **embedding-based** extraction:

```
              Input Text
                  │
        ┌─────────┴─────────┐
        ▼                   ▼
┌───────────────┐   ┌───────────────┐
│  Rule-Based   │   │   Semantic    │
│  Extraction   │   │  Extraction   │
│               │   │               │
│ • Keyword     │   │ • Embedding   │
│   matching    │   │   similarity  │
│ • Regex       │   │ • Threshold   │
│   patterns    │   │   filtering   │
└───────┬───────┘   └───────┬───────┘
        │                   │
        └───────┬───────────┘
                ▼
         Merged Results
```

### Rule-Based Extraction

We maintain a taxonomy of known skills:

```python
TECHNICAL_SKILLS = {
    "python", "java", "javascript", "typescript",
    "react", "django", "spring boot",
    "sql", "postgresql", "mongodb",
    "aws", "docker", "kubernetes",
    # ... 100+ skills
}

def extract_skills_rule_based(text):
    normalized = text.lower()
    found = []
    
    for skill in TECHNICAL_SKILLS:
        # Match whole words only
        if re.search(rf"\b{re.escape(skill)}\b", normalized):
            found.append(skill)
    
    return found
```

**Pros:** Precise, no false positives
**Cons:** Misses variations and new skills

### Semantic Extraction

For skills not in our taxonomy:

```python
def extract_skills_semantic(text, threshold=0.65):
    # Embed sentences from the text
    sentences = split_into_sentences(text)
    text_embeddings = model.encode(sentences)
    
    # Embed known skills
    skill_embeddings = model.encode(list(SKILLS_TAXONOMY))
    
    # Find matches above threshold
    for text_emb in text_embeddings:
        similarities = cosine_similarity(text_emb, skill_embeddings)
        matches = [skill for skill, sim in zip(SKILLS, similarities) if sim > threshold]
```

**Pros:** Catches variations ("ML" = "Machine Learning")
**Cons:** May have false positives

---

## Key Takeaways for Interviews

1. **Embeddings** convert text to vectors that capture semantic meaning
2. **Vector search** (FAISS) enables fast similarity search at scale
3. **RAG** combines retrieval with generation for grounded answers
4. **Hybrid approaches** (rule + ML) often work better than pure ML
5. **Fallback modes** ensure the system works without external APIs

## Questions You Might Be Asked

**Q: Why use embeddings instead of keyword search?**
A: Embeddings capture semantic similarity, so "ML engineer" matches "Machine Learning Developer" even without exact keyword overlap.

**Q: How does the matching score work?**
A: We combine skill overlap (40%), semantic similarity (40%), and seniority fit (20%) for a balanced score that considers both hard skills and overall profile fit.

**Q: What happens without an LLM API key?**
A: The fallback provider uses extractive summarization and templates to generate useful answers from the retrieved context, so the system is fully functional without any API keys.

**Q: How would you scale this to millions of jobs?**
A: Use FAISS's IVF index for approximate nearest neighbor search, batch embedding generation, and potentially distributed vector stores like Milvus or Pinecone.
