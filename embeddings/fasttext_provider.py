from typing import List, Dict, Any, Optional
import numpy as np
from .base import EmbeddingProvider

try:
    import fasttext
    import fasttext.util
    FASTTEXT_AVAILABLE = True
except ImportError:
    FASTTEXT_AVAILABLE = False

class FastTextEmbeddingProvider(EmbeddingProvider):
    """
    Embedding provider using FastText models.
    Good for Farsi with its subword information.
    """
    
    def __init__(self, model_path: Optional[str] = None, language: str = "fa"):
        """
        Initialize FastText provider.
        
        Args:
            model_path: Path to FastText model file (.bin)
            language: Language code (default: 'fa' for Farsi)
        """
        if not FASTTEXT_AVAILABLE:
            raise ImportError(
                "fasttext is not installed. "
                "Install it with: pip install fasttext"
            )
        
        self.language = language
        self.model_path = model_path or self._download_model()
        self.model = fasttext.load_model(self.model_path)
        self._dimensions = self.model.get_dimension()
        
    def _download_model(self) -> str:
        """Download FastText model for Farsi"""
        # This would download the Farsi model
        # In practice, you might want to download it separately
        model_name = f"cc.{self.language}.300.bin"
        fasttext.util.download_model(self.language, if_exists='ignore')
        return model_name
    
    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings using FastText"""
        self.validate_texts(texts)
        processed_texts = self.preprocess_texts(texts)
        
        embeddings = []
        for text in processed_texts:
            # Get sentence embedding by averaging word vectors
            words = text.split()
            if not words:
                # Return zero vector for empty text
                embeddings.append([0.0] * self._dimensions)
                continue
                
            word_vectors = []
            for word in words:
                word_vector = self.model.get_word_vector(word)
                word_vectors.append(word_vector)
            
            # Average word vectors to get sentence embedding
            sentence_vector = np.mean(word_vectors, axis=0)
            embeddings.append(sentence_vector.tolist())
        
        return embeddings
    
    def get_dimensions(self) -> int:
        return self._dimensions
    
    def get_model_info(self) -> Dict[str, Any]:
        return {
            "provider": "fasttext",
            "model_path": self.model_path,
            "language": self.language,
            "dimensions": self._dimensions,
            "note": "Word-level embeddings averaged for sentences"
        }
    
    def preprocess_texts(self, texts: List[str]) -> List[str]:
        """
        Farsi-specific preprocessing for FastText.
        """
        processed_texts = []
        for text in texts:
            processed = text.strip()
            
            # FastText specific preprocessing for Farsi
            processed = processed.replace('ي', 'ی')  # Normalize Farsi yeh
            processed = processed.replace('ك', 'ک')  # Normalize Farsi kaf
            processed = processed.replace('ٰ', '')   # Remove some diacritics
            processed = processed.replace('ّ', '')   # Remove shadda
            
            # Remove extra spaces
            processed = ' '.join(processed.split())
            
            processed_texts.append(processed)
        
        return processed_texts