from typing import List, Dict, Any, Optional
import hashlib
import json
from threading import Lock
from .base import EmbeddingProvider

class CachedEmbeddingProvider(EmbeddingProvider):
    """
    Decorator that adds caching to any embedding provider.
    Uses in-memory cache with optional persistence.
    """
    
    def __init__(self, 
                 provider: EmbeddingProvider,
                 max_cache_size: int = 10000,
                 persist_path: Optional[str] = None):
        """
        Initialize cached provider.
        
        Args:
            provider: The underlying embedding provider
            max_cache_size: Maximum number of items to cache
            persist_path: Optional path to persist cache to disk
        """
        self.provider = provider
        self.max_cache_size = max_cache_size
        self.persist_path = persist_path
        
        # Thread-safe cache
        self.cache: Dict[str, List[float]] = {}
        self.lock = Lock()
        
        # Load persistent cache if exists
        if persist_path:
            self._load_cache()
    
    def _get_text_hash(self, text: str) -> str:
        """Generate hash for text for cache key"""
        return hashlib.md5(text.encode('utf-8')).hexdigest()
    
    def _load_cache(self) -> None:
        """Load cache from disk"""
        if not self.persist_path:
            return
            
        try:
            with open(self.persist_path, 'r', encoding='utf-8') as f:
                self.cache = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            self.cache = {}
    
    def _save_cache(self) -> None:
        """Save cache to disk"""
        if not self.persist_path:
            return
            
        with open(self.persist_path, 'w', encoding='utf-8') as f:
            json.dump(self.cache, f, ensure_ascii=False)
    
    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings with caching"""
        self.validate_texts(texts)
        processed_texts = self.preprocess_texts(texts)
        
        results = []
        uncached_texts = []
        uncached_indices = []
        
        with self.lock:
            # Check cache for each text
            for i, text in enumerate(processed_texts):
                text_hash = self._get_text_hash(text)
                if text_hash in self.cache:
                    results.append((i, self.cache[text_hash]))
                else:
                    uncached_texts.append(text)
                    uncached_indices.append(i)
            
            # Generate embeddings for uncached texts
            if uncached_texts:
                new_embeddings = self.provider.embed_texts(uncached_texts)
                
                # Update cache with new embeddings
                for text, embedding in zip(uncached_texts, new_embeddings):
                    text_hash = self._get_text_hash(text)
                    self.cache[text_hash] = embedding
                    
                    # Maintain cache size
                    if len(self.cache) > self.max_cache_size:
                        # Remove oldest item (simple strategy)
                        first_key = next(iter(self.cache))
                        del self.cache[first_key]
                
                # Save cache if persistence is enabled
                if self.persist_path:
                    self._save_cache()
                
                # Add new results
                for idx, embedding in zip(uncached_indices, new_embeddings):
                    results.append((idx, embedding))
        
        # Sort results by original index
        results.sort(key=lambda x: x[0])
        return [embedding for _, embedding in results]
    
    def get_dimensions(self) -> int:
        return self.provider.get_dimensions()
    
    def get_model_info(self) -> Dict[str, Any]:
        info = self.provider.get_model_info()
        info["cached"] = True
        info["cache_size"] = len(self.cache)
        info["max_cache_size"] = self.max_cache_size
        info["persist_path"] = self.persist_path
        return info
    
    def preprocess_texts(self, texts: List[str]) -> List[str]:
        return self.provider.preprocess_texts(texts)
    
    def clear_cache(self) -> None:
        """Clear the cache"""
        with self.lock:
            self.cache.clear()
            if self.persist_path:
                self._save_cache()
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        with self.lock:
            return {
                "cache_size": len(self.cache),
                "max_cache_size": self.max_cache_size,
                "cache_usage_percent": (len(self.cache) / self.max_cache_size) * 100
            }