import requests
from bs4 import BeautifulSoup

from cleaner import clean_text
from chunker import chunk_text
from embeddings import EmbeddingModel
from retriever import retrieve_top_k
from section_chunker import section_aware_chunking
from generator import AnswerGenerator




def fetch_page_text(url: str) -> str:
    """
    Step 1 of RAG:
    Fetch a single web page and extract visible text.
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

    soup = BeautifulSoup(response.text, "html.parser")

    for tag in soup(["script", "style", "noscript", "iframe"]):
        tag.decompose()

    raw_text = soup.get_text(separator=" ")
    clean_text_result = " ".join(raw_text.split())

    return clean_text_result


if __name__ == "__main__":
    url = "https://docs.newrelic.com/docs/alerts/organize-alerts/create-edit-or-find-alert-policy/"

    # Step 1: Crawl
    raw_text = fetch_page_text(url)

    # Step 2,3: Clean and Chunk
    html_response = requests.get(url, headers={
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
    }).text

    chunks = section_aware_chunking(
        html=html_response,
        source_url=url
    )

    texts = [chunk["text"] for chunk in chunks]

    # Step 4: Embed chunks
    embedder = EmbeddingModel()
    embeddings = embedder.embed_texts(texts)

    print("Embeddings shape:", embeddings.shape)
    
    # STEP 5: RETRIEVAL

    query = "How do I create a new policy?"

    # Embed the query (same vector space as chunks)
    query_embedding = embedder.embed_query(query)

    # Retrieve top matching chunks
    top_chunks = retrieve_top_k(
        query_embedding=query_embedding,
        chunk_embeddings=embeddings,
        chunks=chunks,
        top_k=3
    )

    print("\nTop Retrieved Chunks:\n")

    for chunk in top_chunks:
        print(f"Score: {chunk['score']}")
        print(chunk["text"][:300])
        print("-" * 40)
    
    # STEP 6: GENERATION
    generator = AnswerGenerator()
    answer = generator.generate_answer(query, top_chunks)

    print("\nFinal Answer:\n")
    print(answer)

