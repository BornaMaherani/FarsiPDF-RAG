from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
import numpy as np

class EmbeddingProvider(ABC):
    """Abstract base class for all embedding providers"""
    
    @abstractmethod
    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for a list of texts.
        
        Args:
            texts: List of input texts to embed
            
        Returns:
            List of embedding vectors
        """
        pass
    
    @abstractmethod
    def get_dimensions(self) -> int:
        """
        Get the dimensionality of the embeddings.
        
        Returns:
            Integer representing embedding dimensions
        """
        pass
    
    @abstractmethod
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the embedding model.
        
        Returns:
            Dictionary with model information
        """
        pass
    
    def validate_texts(self, texts: List[str]) -> None:
        """
        Validate input texts before processing.
        
        Args:
            texts: List of texts to validate
            
        Raises:
            ValueError: If texts are invalid
        """
        if not texts:
            raise ValueError("Texts list cannot be empty")
        
        for i, text in enumerate(texts):
            if not isinstance(text, str):
                raise ValueError(f"Text at index {i} must be a string, got {type(text)}")
            if not text.strip():
                raise ValueError(f"Text at index {i} is empty or contains only whitespace")
    
    def preprocess_texts(self, texts: List[str]) -> List[str]:
        """
        Preprocess texts before embedding generation.
        Override this method for language-specific preprocessing.
        
        Args:
            texts: List of input texts
            
        Returns:
            List of preprocessed texts
        """
        # Farsi-specific preprocessing
        processed_texts = []
        for text in texts:
            # Normalize Farsi text (remove extra spaces, normalize characters)
            processed = text.strip()
            # Additional Farsi normalization can be added here
            processed_texts.append(processed)
        
        return processed_texts