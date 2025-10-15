from typing import Dict, List, Optional
from .base import VectorStore
from threading import Lock
import numpy as np
from collections import OrderedDict

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    dot_product = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    return dot_product / (norm_a * norm_b + 1e-9)  # Prevent division by zero

class InMemoryVectorStore(VectorStore):
    def __init__(self, max_size: int = 10000, embedding_model=None):
        self.store = OrderedDict()
        self.lock = Lock()
        self.max_size = max_size
        self.embedding_model = embedding_model
        
    def add_embeddings(
        self,
        embeddings: List[float],
        metadata: Dict,
        document_id: str
    ) -> str:
        with self.lock:
            if document_id in self.store:
                # Update existing item and move to end
                self.store[document_id] = {
                    "embedding": np.array(embeddings),
                    "metadata": metadata
                }
                # Move to end to mark as recently used
                self.store.move_to_end(document_id)
            else:
                # Add new item at end
                self.store[document_id] = {
                    "embedding": np.array(embeddings),
                    "metadata": metadata
                }
            
            # Maintain LRU cache size
            if len(self.store) > self.max_size:
                self.store.popitem(last=False)
                
            return document_id

    def _update_access(self, document_id: str):
        """Update document position in LRU cache"""
        with self.lock:
            if document_id in self.store:
                self.store.move_to_end(document_id)

    def search(
        self, 
        query_embedding: List[float],
        top_k: int = 5,
        filters: Optional[Dict] = None
    ) -> List[Dict]:
        query_vec = np.array(query_embedding)
        results = []
        
        with self.lock:
            for doc_id, doc in self.store.items():
                # Apply metadata filters
                if filters:
                    filter_match = True
                    for key, value in filters.items():
                        if doc["metadata"].get(key) != value:
                            filter_match = False
                            break
                    if not filter_match:
                        continue
                
                similarity = cosine_similarity(query_vec, doc["embedding"])
                results.append({
                    "document_id": doc_id,
                    "metadata": doc["metadata"],
                    "score": float(similarity)  # Convert numpy float to Python float
                })
        
        # Sort by score descending and update LRU for top results
        results.sort(key=lambda x: x["score"], reverse=True)
        top_results = results[:top_k]
        
        # Update LRU for accessed items
        for result in top_results:
            self._update_access(result["document_id"])
            
        return top_results

    def delete(self, document_id: str) -> bool:
        with self.lock:
            if document_id in self.store:
                del self.store[document_id]
                return True
            return False