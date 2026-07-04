from typing import Any, List

import chromadb
import requests

from config import Config
from documents import DocumentChunk


def get_chroma_client():
    """
    Create and return a persistent Chroma client.
    """
    return chromadb.PersistentClient(path=Config.CHROMA_PATH)


def get_or_create_collection():
    """
    Get or create the Chroma collection for the knowledge assistant.
    """
    client = get_chroma_client()
    return client.get_or_create_collection(name=Config.COLLECTION_NAME)


def get_embedding(text: str) -> list[float]:
    """
    Create an embedding for a piece of text using the local model service.
    """
    url = f"{Config.OLLAMA_BASE_URL.rstrip('/')}/api/embed"
    payload = {
        "model": Config.EMBEDDING_MODEL,
        "input": text
    }
    
    try:
        response = requests.post(url, json=payload, timeout=15)
        response.raise_for_status()
        data = response.json()
        if "embeddings" in data:
            return data["embeddings"][0]
        elif "embedding" in data:
            return data["embedding"]
        else:
            raise ValueError("No embedding or embeddings field in response.")
    except Exception as e:
        # Fallback to try prompt if input fails or has issues
        payload_fallback = {
            "model": Config.EMBEDDING_MODEL,
            "prompt": text
        }
        try:
            response = requests.post(url, json=payload_fallback, timeout=15)
            response.raise_for_status()
            data = response.json()
            if "embeddings" in data:
                return data["embeddings"][0]
            elif "embedding" in data:
                return data["embedding"]
        except Exception:
            pass
        raise e


def seed_vector_store(chunks: List[DocumentChunk]) -> int:
    """
    Add document chunks to the Chroma collection.
    """
    collection = get_or_create_collection()
    
    ids = []
    documents = []
    metadatas = []
    embeddings = []
    
    for chunk in chunks:
        ids.append(chunk.id)
        documents.append(chunk.text)
        metadatas.append({
            "source": chunk.source,
            "title": chunk.title,
            "chunk_index": chunk.chunk_index
        })
        embeddings.append(get_embedding(chunk.text))
        
    if ids:
        collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings
        )
        
    return len(ids)


def retrieve_relevant_chunks(question: str, top_k: int | None = None) -> list[dict[str, Any]]:
    """
    Retrieve relevant chunks for a user question.
    """
    if top_k is None:
        top_k = Config.TOP_K
        
    collection = get_or_create_collection()
    query_emb = get_embedding(question)
    
    results = collection.query(
        query_embeddings=[query_emb],
        n_results=top_k
    )
    
    retrieved = []
    if results and "documents" in results and results["documents"]:
        docs = results["documents"][0]
        metas = results["metadatas"][0] if "metadatas" in results and results["metadatas"] else [{} for _ in docs]
        distances = results["distances"][0] if "distances" in results and results["distances"] else [0.0 for _ in docs]
        
        for i in range(len(docs)):
            meta = metas[i] if metas[i] else {}
            retrieved.append({
                "text": docs[i],
                "source": meta.get("source", "unknown"),
                "title": meta.get("title", "Unknown Source"),
                "chunk_index": int(meta.get("chunk_index", 0)),
                "distance": float(distances[i]) if distances else 0.0
            })
            
    return retrieved
