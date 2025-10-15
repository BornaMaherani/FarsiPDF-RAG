from abc import ABC, abstractmethod
from typing import Dict, List, Optional

class VectorStore(ABC):
    @abstractmethod
    def add_embeddings(
        self,
        embeddings: List[float],
        metadata: Dict,
        document_id: str
    ) -> str:
        """Store embedding vector with associated metadata.
        
        Args:
            embeddings: The vector embedding to store
            metadata: Associated document metadata
            document_id: Unique identifier for the document
            
        Returns:
            str: Storage identifier for the embedding
        """
        
    @abstractmethod
    def search(
        self, 
        query_embedding: List[float],
        top_k: int = 5,
        filters: Optional[Dict] = None
    ) -> List[Dict]:
        """Perform nearest neighbor search with optional metadata filtering.
        
        Args:
            query_embedding: Query vector for similarity search
            top_k: Number of results to return
            filters: Optional metadata filters to apply
            
        Returns:
            List of results with scores and metadata, sorted by relevance
        """
        
    @abstractmethod 
    def delete(self, document_id: str) -> bool:
        """Remove a stored embedding by its document ID.
        
        Args:
            document_id: Identifier of the document to remove
            
        Returns:
            bool: True if deletion succeeded, False if document not found
        """