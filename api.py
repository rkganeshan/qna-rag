from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
import requests

# Import your existing logic
from section_chunker import section_aware_chunking
from embeddings import EmbeddingModel
from retriever import retrieve_top_k

# ---------------------------
# API setup
# ---------------------------

app = FastAPI(
    title="RAG Retrieval API",
    description="Retrieval-only RAG system (no LLM)",
    version="1.0"
)

# ---------------------------
# Helper: fetch raw HTML
# ---------------------------

def fetch_page_html(url: str) -> str:
    """
    Fetch raw HTML for section-aware chunking.
    IMPORTANT: Do NOT clean or extract text here.
    """
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        )
    }

    response = requests.get(url, headers=headers, timeout=10)
    response.raise_for_status()
    return response.text


# ---------------------------
# Load & index data ONCE
# ---------------------------

SOURCE_URL = "https://docs.newrelic.com/docs/alerts/organize-alerts/create-edit-or-find-alert-policy/"

print("🔄 Initializing RAG pipeline...")

# 1. Fetch raw HTML (CRITICAL FIX)
html = fetch_page_html(SOURCE_URL)

# 2. Section-aware chunking (HTML → structured chunks)
chunks = section_aware_chunking(
    html=html,
    source_url=SOURCE_URL
)

print(f"🧩 Total chunks created: {len(chunks)}")

# 3. Prepare text for embeddings
texts = [chunk["text"] for chunk in chunks]

# 4. Generate embeddings
embedder = EmbeddingModel()
embeddings = embedder.embed_texts(texts)

print(f"✅ Loaded {len(chunks)} chunks into memory")


# ---------------------------
# Request / Response models
# ---------------------------

class QuestionRequest(BaseModel):
    question: str
    top_k: int = 3


class RetrievedChunk(BaseModel):
    score: float
    section: str
    text: str
    source: str


class AskResponse(BaseModel):
    question: str
    results: List[RetrievedChunk]


# ---------------------------
# API endpoint
# ---------------------------

@app.post("/ask", response_model=AskResponse)
def ask_question(request: QuestionRequest):
    """
    Retrieval-only RAG endpoint.

    This endpoint:
    - embeds the query
    - retrieves top-k relevant chunks
    - returns them transparently
    """

    MIN_SCORE = 0.57

    query_embedding = embedder.embed_query(request.question)

    top_chunks = retrieve_top_k(
        query_embedding=query_embedding,
        chunk_embeddings=embeddings,
        chunks=chunks,
        top_k=request.top_k,
        keyword_bias="create"
    )

    results = [
    {
        "score": chunk["score"],
        "section": chunk.get("section", ""),
        "text": chunk["text"],
        "source": chunk["source"]
    }
    for chunk in top_chunks
    # if chunk["score"] >= MIN_SCORE
]

    return {
        "question": request.question,
        "results": results
    }
