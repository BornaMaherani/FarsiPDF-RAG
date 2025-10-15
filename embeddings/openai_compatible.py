from typing import List, Dict, Any, Optional
import requests
import json
from .base import EmbeddingProvider

class OpenAICompatibleEmbeddingProvider(EmbeddingProvider):
    """
    Embedding provider for OpenAI-compatible APIs.
    Can be used with local models or other compatible services.
    """
    
    def __init__(self, 
                 base_url: str = "http://localhost:8080/v1",
                 model_name: str = "text-embedding-ada-002",
                 api_key: Optional[str] = None,
                 timeout: int = 30):
        """
        Initialize OpenAI-compatible provider.
        
        Args:
            base_url: Base URL for the API
            model_name: Name of the model to use
            api_key: API key for authentication
            timeout: Request timeout in seconds
        """
        self.base_url = base_url.rstrip('/')
        self.model_name = model_name
        self.api_key = api_key
        self.timeout = timeout
        self._dimensions = self._get_model_dimensions()
        
    def _get_model_dimensions(self) -> int:
        """Get embedding dimensions from the model"""
        # For common models, we can return known dimensions
        known_dimensions = {
            "text-embedding-ada-002": 1536,
            "text-embedding-3-small": 1536,
            "text-embedding-3-large": 3072,
        }
        
        if self.model_name in known_dimensions:
            return known_dimensions[self.model_name]
        
        # Try to get dimensions from API
        try:
            test_embedding = self._make_api_request(["test"])
            return len(test_embedding[0])
        except Exception:
            # Default fallback
            return 768
    
    def _make_api_request(self, texts: List[str]) -> List[List[float]]:
        """Make API request to generate embeddings"""
        headers = {
            "Content-Type": "application/json",
        }
        
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        
        data = {
            "model": self.model_name,
            "input": texts,
        }
        
        response = requests.post(
            f"{self.base_url}/embeddings",
            headers=headers,
            json=data,
            timeout=self.timeout
        )
        
        if response.status_code != 200:
            raise RuntimeError(f"API request failed: {response.status_code} - {response.text}")
        
        result = response.json()
        return [item["embedding"] for item in result["data"]]
    
    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings using OpenAI-compatible API"""
        self.validate_texts(texts)
        processed_texts = self.preprocess_texts(texts)
        
        return self._make_api_request(processed_texts)
    
    def get_dimensions(self) -> int:
        return self._dimensions
    
    def get_model_info(self) -> Dict[str, Any]:
        return {
            "provider": "openai_compatible",
            "model_name": self.model_name,
            "base_url": self.base_url,
            "dimensions": self._dimensions,
            "timeout": self.timeout
        }