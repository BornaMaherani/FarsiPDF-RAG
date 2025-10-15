from typing import Dict, List, Optional
from .base import VectorStore
import chromadb

class ChromaVectorStore(VectorStore):
    def __init__(self, persist_directory: str = "chroma_db", embedding_model=None):
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection = self.client.get_or_create_collection(
            name="embeddings",
            embedding_function=None  # We handle embeddings externally
        )
        self.embedding_model = embedding_model

    def add_embeddings(
        self,
        embeddings: List[float],
        metadata: Dict,
        document_id: str
    ) -> str:
        try:
            self.collection.upsert(
                ids=[document_id],  # Fixed: should be a list
                embeddings=[embeddings],
                metadatas=[metadata],
            )
            return document_id
        except Exception as e:
            raise RuntimeError(f"Failed to add embeddings: {str(e)}") from e

    def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        filters: Optional[Dict] = None
    ) -> List[Dict]:
        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=filters,
                include=["metadatas", "distances", "documents"]
            ) or {}

            # Safely extract and validate nested results
            ids = results.get("ids", [[]])
            ids = ids[0] if ids and len(ids) > 0 else []
            
            metadatas = results.get("metadatas", [[]])
            metadatas = metadatas[0] if metadatas and len(metadatas) > 0 else []
            
            distances = results.get("distances", [[]])
            distances = distances[0] if distances and len(distances) > 0 else []

            return [
                {
                    "metadata": meta or {},
                    "score": 1 - (distance or 0.0),
                    "document_id": doc_id or "unknown"
                }
                for doc_id, meta, distance in zip(
                    ids,
                    metadatas,
                    distances
                )
            ]
        except Exception as e:
            raise RuntimeError(f"Search failed: {str(e)}") from e

    def delete(self, document_id: str) -> bool:
        try:
            self.collection.delete(ids=[document_id])
            return True
        except Exception as e:
            # If document doesn't exist, consider it successfully deleted
            if "not found" in str(e).lower():
                return True
            raise RuntimeError(f"Deletion failed: {str(e)}") from e