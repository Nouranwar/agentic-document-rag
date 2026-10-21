import requests
from typing import List, Dict

def rerank_chunks(query: str, chunks: List[Dict], cohere_api_key: str) -> List[Dict]:
    """
    Reranks chunks using the Cohere rerank API.
    
    Args:
        query: The user's search query.
        chunks: A list of dictionaries, each containing 'id' and 'text'.
        cohere_api_key: The Cohere API key.
        
    Returns:
        A list of reranked chunks sorted by relevance score.
    """
    payload = {
        "query": query,
        "documents": [chunk["text"] for chunk in chunks],
        "top_n": len(chunks),
        "query_type": "semantic"
    }
    headers = {
        "Authorization": f"Bearer {cohere_api_key}",
        "Content-Type": "application/json"
    }
    
    response = requests.post(
        "https://api.cohere.com/v1/rerank",
        json=payload,
        headers=headers
    )
    response.raise_for_status()
    
    results = response.json()
    reranked_chunks = []
    
    # Cohere returns records in the order of the provided documents
    # We need to map them back to our original chunk objects
    for i, record in enumerate(results["results"]):
        chunk = chunks[i]
        chunk["score"] = record["relevance_score"]
        reranked_chunks.append(chunk)
        
    # Sort by score descending
    reranked_chunks.sort(key=lambda x: x["score"], reverse=True)
    
    return reranked_chunks
