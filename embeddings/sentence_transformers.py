from typing import List, Dict, Any
import numpy as np
from .base import EmbeddingProvider

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False

class SentenceTransformersEmbeddingProvider(EmbeddingProvider):
    """
    Embedding provider using SentenceTransformers models.
    Supports multilingual models that work well with Farsi.
    """
    
    def __init__(self, model_name: str = "paraphrase-multilingual-MiniLM-L12-v2", **kwargs):
        """
        Initialize the SentenceTransformers provider.
        
        Args:
            model_name: Name of the SentenceTransformers model
            **kwargs: Additional arguments for SentenceTransformer
        """
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            raise ImportError(
                "sentence-transformers is not installed. "
                "Install it with: pip install sentence-transformers"
            )
        
        self.model_name = model_name
        self.model = SentenceTransformer(model_name, **kwargs)
        self._dimensions = self.model.get_sentence_embedding_dimension()
        
    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings using SentenceTransformers"""
        self.validate_texts(texts)
        processed_texts = self.preprocess_texts(texts)
        
        # Generate embeddings
        embeddings = self.model.encode(processed_texts, convert_to_numpy=True)
        
        # Convert to list of lists
        return [embedding.tolist() for embedding in embeddings]
    
    def get_dimensions(self) -> int:
        return self._dimensions
    
    def get_model_info(self) -> Dict[str, Any]:
        return {
            "provider": "sentence_transformers",
            "model_name": self.model_name,
            "dimensions": self._dimensions,
            "max_seq_length": self.model.max_seq_length,
            "languages_supported": "multilingual (including Farsi)"
        }
    
    def preprocess_texts(self, texts: List[str]) -> List[str]:
        """
        Farsi-specific preprocessing for SentenceTransformers.
        """
        processed_texts = []
        for text in texts:
            # Basic normalization for Farsi text
            processed = text.strip()
            
            # SentenceTransformers multilingual models handle Farsi well,
            # but we can add additional normalization if needed
            processed = processed.replace('ي', 'ی')  # Normalize Farsi yeh
            processed = processed.replace('ك', 'ک')  # Normalize Farsi kaf
            
            processed_texts.append(processed)
        
        return processed_texts