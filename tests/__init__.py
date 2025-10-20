"""
Test suite for the RAG System.

This package contains comprehensive tests for:
- Persian text processing and PDF extraction
- Integration with embedding providers
- Integration with vector databases
- Performance benchmarking
- End-to-end RAG pipeline validation
"""

import os
import sys

# Add the parent directory to Python path to import project modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Test configuration
TEST_CONFIG = {
    "pdf_paths": ["input.pdf", "Documents/input.pdf"],  # Multiple possible paths
    "max_test_chunks": 20,  # Reduced for faster tests
    "performance_thresholds": {
        "pdf_processing_time": 60.0,  # More generous seconds
        "embedding_generation_time": 30.0,  # seconds for 20 chunks
        "search_response_time": 1.0,  # seconds
    },
    "expected_chunk_count": {
        "min_chunks": 1,  # More flexible
        "max_chunks": 1000
    }
}

# Export main test classes and functions
from .test_processors import (
    TestPersianTextProcessor,
    TestPDFProcessor, 
    TestIntegrationWithEmbeddings,
    TestIntegrationWithVectorDB,
    run_performance_benchmark
)

__all__ = [
    'TestPersianTextProcessor',
    'TestPDFProcessor', 
    'TestIntegrationWithEmbeddings',
    'TestIntegrationWithVectorDB',
    'run_performance_benchmark',
    'TEST_CONFIG'
]