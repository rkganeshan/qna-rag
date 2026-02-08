# RAG Q&A Support Bot (Retrieval-First)

A **Retrieval-Augmented Generation (RAG)–style Q&A support system** built from first principles.

This project focuses on **correctness, transparency, and debuggability** by prioritizing **retrieval quality before generation**. The system crawls a website, structures and chunks content intelligently, generates embeddings, retrieves the most relevant chunks for a query, and exposes everything via a FastAPI endpoint.

> ⚠️ **Important Design Choice**
> This implementation is intentionally **retrieval-only** (no LLM in the final API response).
>
> This avoids hallucinations, makes debugging easier, and keeps costs predictable. A local or hosted LLM can be plugged in later without changing the retrieval pipeline.

---

## Table of Contents

1. [What This Project Does](#what-this-project-does)
2. [What Is RAG (In Simple Terms)](#what-is-rag-in-simple-terms)
3. [High-Level Architecture](#high-level-architecture)
4. [Project Structure](#project-structure)
5. [Tech Stack](#tech-stack)
6. [Setup Instructions](#setup-instructions)
7. [Running the Application](#running-the-application)
8. [Using the API](#using-the-api)
9. [Testing with curl](#testing-with-curl)
10. [How to Evaluate Results](#how-to-evaluate-results)
11. [Configuration](#configuration)
12. [Limitations & Trade-offs](#limitations--trade-offs)
13. [Future Improvements](#future-improvements)
14. [Troubleshooting](#troubleshooting)

---

## What This Project Does

This system:

1. Fetches HTML from a website
2. Removes non-content elements (navigation, scripts, metadata, etc.)
3. Chunks content **by document structure (headings + paragraphs)**
4. Converts chunks into semantic embeddings
5. Stores embeddings in memory
6. Retrieves the **top-k most relevant chunks** for a user query
7. Returns **evidence-backed results** via a REST API

It **does not**:

- Guess or hallucinate answers
- Rely on keyword matching
- Hide retrieval logic behind an LLM

---

## What Is RAG (In Simple Terms)

Large Language Models (LLMs):

- Do not know your data
- Can hallucinate
- Cannot explain where answers come from

**Retrieval-Augmented Generation (RAG)** fixes this by:

1. Retrieving relevant information **first**
2. Providing that information as **context**
3. Generating answers **only from retrieved data**

In this project, we stop after step 1 (retrieval) to ensure the foundation is rock-solid.

---

## High-Level Architecture

```
Website URL
   ↓
HTML Fetching
   ↓
DOM Cleanup (remove nav, TOC, metadata)
   ↓
Section-Aware Chunking (headings + paragraphs)
   ↓
Embedding Generation (sentence-transformers)
   ↓
Semantic Retrieval (cosine similarity)
   ↓
FastAPI /ask endpoint
```

---

## Project Structure

```
qna-support-bot-rag/
├── api.py                 # FastAPI app (retrieval-only API)
├── sample_crawl.py        # Step-by-step local experimentation script
├── section_chunker.py     # Section-aware HTML chunking logic
├── cleaner.py             # Text cleaning utilities (used in experiments)
├── embeddings.py          # Embedding model wrapper
├── retriever.py           # Similarity search & ranking logic
├── requirements.txt       # Python dependencies
└── README.md              # This file
```

---

## Tech Stack

- **Python 3.9+**
- **requests** – HTTP fetching
- **BeautifulSoup4** – HTML parsing
- **sentence-transformers** – Local embedding model
- **NumPy** – Vector math
- **FastAPI** – API framework
- **Uvicorn** – ASGI server

No API keys are required for the core system.

---

## Setup Instructions

### 1. Clone the Repository

```bash
git clone <your-repo-url>
cd qna-support-bot-rag
```

### 2. Create a Virtual Environment (Recommended)

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Application

Start the FastAPI server using:

```bash
python3 -m uvicorn api:app --reload
```

If successful, you will see:

```
Uvicorn running on http://127.0.0.1:8000
```

Open your browser at:

```
http://127.0.0.1:8000/docs
```

This opens Swagger UI for interactive testing.

---

## Using the API

### Endpoint

`POST /ask`

### Request Body

```json
{
  "question": "How to create a new policy?",
  "top_k": 3
}
```

### Response

```json
{
  "question": "How to create a new policy?",
  "results": [
    {
      "score": 0.58,
      "section": "Manage your policies",
      "text": "...retrieved chunk text...",
      "source": "https://docs.example.com/..."
    }
  ]
}
```

### What This Means

- `score` → semantic similarity score
- `section` → document section title
- `text` → retrieved evidence
- `source` → original URL

No answers are fabricated. If relevant content is not found, results may be empty.

---

## Testing with curl

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "question": "How to create a new policy?",
    "top_k": 3
  }'
```

---

## How to Evaluate Results

Good retrieval results should:

- Be topically aligned with the question
- Contain actionable or explanatory content
- Come from the correct section of the document

If results feel vague:

- Improve chunking
- Adjust `top_k`
- Add score thresholds
- Remove navigation-heavy content

---

## Configuration

Current configuration is code-based for clarity:

- Chunk size: `500 characters`
- Chunk overlap: `100 characters`
- Embedding model: `all-MiniLM-L6-v2`
- Retrieval: cosine similarity

These can be moved to environment variables if needed.

---

## Limitations & Trade-offs

- Single-page ingestion (no recursive crawling yet)
- In-memory embeddings (no persistent vector DB)
- Retrieval-only (no answer generation)

These choices are **intentional** for learning and transparency.

---

## Future Improvements

- Multi-page crawling with link filtering
- Persistent vector store (FAISS / Chroma)
- Query intent detection (create / edit / delete)
- Score-based filtering
- Local LLM integration
- Streaming responses
- Monitoring latency and retrieval quality

---

## Troubleshooting

### `results` is empty

- Ensure chunks are being created at startup
- Check logs for chunk count
- Verify HTML is passed to the chunker (not plain text)

### `uvicorn: command not found`

Use:

```bash
python3 -m uvicorn api:app --reload
```

### Retrieval feels vague

- Improve section-aware chunking
- Remove table-of-contents text
- Increase `top_k`

---

## Final Notes

This project intentionally demonstrates **how to build RAG systems correctly**, not quickly.

Retrieval quality determines answer quality.

LLMs are optional.
