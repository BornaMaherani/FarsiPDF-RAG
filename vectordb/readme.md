
VectorDB

A lightweight, flexible vector store library for RAG (Retrieval-Augmented Generation) systems and semantic search applications. Provides both persistent and in-memory vector storage with a unified interface.
Features

    Dual Storage Backends: Choose between persistent ChromaDB storage or high-performance in-memory storage

    Unified API: Consistent interface across both storage implementations

    Metadata Filtering: Advanced search with metadata-based filtering

    LRU Caching: Automatic memory management with configurable cache size

    Thread-Safe: Built-in thread safety for concurrent operations

    Cosine Similarity: Accurate similarity search using cosine distance

    Easy Integration: Simple API designed for RAG systems and semantic search

Installation
bash

pip install chromadb numpy

Quick Start
python

from vectordb import ChromaVectorStore, InMemoryVectorStore
import numpy as np

# Choose your storage backend
# store = ChromaVectorStore(persist_directory="my_database")
store = InMemoryVectorStore(max_size=1000)

# Add documents with embeddings
store.add_embeddings(
    embeddings=[0.1, 0.2, 0.3, 0.4, 0.5],
    metadata={"title": "Document 1", "category": "science", "content": "Machine learning overview"},
    document_id="doc1"
)

store.add_embeddings(
    embeddings=[0.6, 0.7, 0.8, 0.9, 1.0],
    metadata={"title": "Document 2", "category": "technology", "content": "Python programming"},
    document_id="doc2"
)

# Search for similar documents
query_embedding = [0.12, 0.22, 0.32, 0.42, 0.52]
results = store.search(
    query_embedding=query_embedding,
    top_k=5,
    filters={"category": "science"}  # Optional metadata filters
)

for result in results:
    print(f"Document: {result['document_id']}, Score: {result['score']:.4f}")
    print(f"Metadata: {result['metadata']}")

Architecture
Storage Backends
1. ChromaVectorStore

    Purpose: Persistent vector storage for production use

    Storage: Disk-based using ChromaDB

    Persistence: Data survives application restarts

    Use Case: Production systems, large datasets, long-term storage

2. InMemoryVectorStore

    Purpose: High-performance, transient storage

    Storage: RAM with LRU eviction policy

    Persistence: Data lost on application exit

    Use Case: Development, testing, caching, small datasets

Core Components
API Reference
VectorStore Base Class

All vector stores implement this common interface:
add_embeddings(embeddings, metadata, document_id)

Store a vector embedding with associated metadata.

Parameters:

    embeddings: List[float] - The vector embedding to store

    metadata: Dict - Associated document metadata

    document_id: str - Unique identifier for the document

Returns:

    str: The document ID

Example:
python

document_id = store.add_embeddings(
    embeddings=[0.1, 0.2, 0.3],
    metadata={"title": "My Doc", "source": "wiki"},
    document_id="doc_123"
)

search(query_embedding, top_k=5, filters=None)

Perform similarity search with optional metadata filtering.

Parameters:

    query_embedding: List[float] - Query vector for similarity search

    top_k: int - Number of results to return (default: 5)

    filters: Optional[Dict] - Metadata filters to apply

Returns:

    List[Dict]: Search results with scores and metadata

Example:
python

results = store.search(
    query_embedding=[0.1, 0.2, 0.3],
    top_k=10,
    filters={"source": "wiki", "category": "science"}
)

delete(document_id)

Remove a stored embedding by document ID.

Parameters:

    document_id: str - Identifier of the document to remove

Returns:

    bool: True if deletion succeeded, False if document not found

Example:
python

success = store.delete("doc_123")

ChromaVectorStore

Persistent vector storage using ChromaDB.
python

from vectordb import ChromaVectorStore

# Initialize with persistent storage
store = ChromaVectorStore(
    persist_directory="./chroma_db",  # Storage directory
    embedding_model=None              # External embedding model (optional)
)

Features:

    ✅ Persistent storage

    ✅ Scalable to large datasets

    ✅ ACID transactions

    ✅ Advanced filtering capabilities

InMemoryVectorStore

High-performance in-memory storage with LRU caching.
python

from vectordb import InMemoryVectorStore

# Initialize with memory limits
store = InMemoryVectorStore(
    max_size=10000,      # Maximum documents in cache
    embedding_model=None # External embedding model (optional)
)

Features:

    ✅ Ultra-fast performance

    ✅ Automatic memory management (LRU)

    ✅ Thread-safe operations

    ✅ Cosine similarity scoring

RAG System Integration
Complete RAG Workflow Example
python

from vectordb import ChromaVectorStore
import numpy as np

class RAGSystem:
    def __init__(self, persist_dir="./vector_db"):
        self.vector_store = ChromaVectorStore(persist_directory=persist_dir)
        
    def ingest_documents(self, documents):
        """Ingest documents into the vector store"""
        for doc in documents:
            # In production, use a proper embedding model
            embedding = self._generate_embedding(doc["content"])
            
            self.vector_store.add_embeddings(
                embeddings=embedding,
                metadata={
                    "content": doc["content"],
                    "source": doc["source"],
                    "category": doc["category"]
                },
                document_id=doc["id"]
            )
    
    def search(self, query, top_k=5, filters=None):
        """Search for relevant documents"""
        query_embedding = self._generate_embedding(query)
        
        results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k,
            filters=filters
        )
        
        return self._format_results(results)
    
    def _generate_embedding(self, text):
        """Generate embedding for text (simplified example)"""
        # Replace with actual embedding model like OpenAI, SentenceTransformers, etc.
        return np.random.rand(384).tolist()  # Example 384-dimensional embedding
    
    def _format_results(self, results):
        """Format search results for LLM consumption"""
        return [
            {
                "content": result["metadata"]["content"],
                "score": result["score"],
                "source": result["metadata"]["source"]
            }
            for result in results
        ]

# Usage
rag = RAGSystem()

# Ingest documents
documents = [
    {
        "id": "doc1",
        "content": "Machine learning is a subset of artificial intelligence...",
        "source": "wiki",
        "category": "ai"
    },
    {
        "id": "doc2", 
        "content": "Python is a high-level programming language...",
        "source": "docs",
        "category": "programming"
    }
]

rag.ingest_documents(documents)

# Search with filters
results = rag.search(
    query="What is machine learning?",
    top_k=3,
    filters={"category": "ai"}
)

Advanced Usage
Metadata Filtering
python

# Multiple filter conditions
results = store.search(
    query_embedding=query_embedding,
    top_k=10,
    filters={
        "category": "science",
        "year": "2023",
        "language": "english"
    }
)

# Partial matching (ChromaDB only)
results = store.search(
    query_embedding=query_embedding,
    filters={"source": {"$contains": "wiki"}}  # ChromaDB-specific syntax
)

Batch Operations
python

# Batch ingestion
def batch_ingest(documents, batch_size=100):
    for i in range(0, len(documents), batch_size):
        batch = documents[i:i + batch_size]
        for doc in batch:
            store.add_embeddings(
                embeddings=doc["embedding"],
                metadata=doc["metadata"],
                document_id=doc["id"]
            )

Performance Optimization
python

# For high-throughput applications
store = InMemoryVectorStore(
    max_size=50000,  # Adjust based on available memory
    embedding_model=embedding_model
)

# For production with persistence
store = ChromaVectorStore(
    persist_directory="/path/to/ssd/storage",  # Use SSD for better performance
    embedding_model=embedding_model
)

Testing

Run the comprehensive test suite:
bash

pytest test_vectordb.py -v

The test suite covers:

    ✅ Basic CRUD operations

    ✅ Similarity search accuracy

    ✅ Metadata filtering

    ✅ LRU cache eviction

    ✅ Thread safety

    ✅ RAG workflow integration

Performance Characteristics
InMemoryVectorStore

    Operation Speed: O(1) for lookups, O(n) for searches

    Memory Usage: Proportional to max_size and embedding dimensions

    Best For: < 100K documents, development, caching

ChromaVectorStore

    Operation Speed: O(log n) for searches with indexing

    Storage: Disk-based, scalable to millions of documents

    Best For: Production, large datasets, persistence

Best Practices
1. Embedding Dimensions

    Use consistent embedding dimensions across your application

    Common dimensions: 384 (SentenceTransformers), 768 (BERT), 1536 (OpenAI)

2. Metadata Design
python

# Good metadata structure
metadata = {
    "content": "Full document text",
    "source": "document_source",
    "category": "topic_category", 
    "timestamp": "2024-01-01",
    "language": "en",
    "version": "1.0"
}

3. Error Handling
python

try:
    results = store.search(
        query_embedding=query_embedding,
        top_k=top_k,
        filters=filters
    )
except RuntimeError as e:
    print(f"Search failed: {e}")
    # Fallback to keyword search or other retrieval method

Troubleshooting
Common Issues

    ChromaDB file locks on Windows

        Use manual cleanup as shown in tests

        Consider WSL for development

    Memory issues with large datasets

        Use ChromaVectorStore for large datasets

        Reduce max_size for InMemoryVectorStore

    Low similarity scores

        Ensure consistent embedding models

        Normalize embeddings if needed

Contributing

    Fork the repository

    Create a feature branch

    Add tests for new functionality

    Ensure all tests pass

    Submit a pull request

License

MIT License - feel free to use in commercial and personal projects.
Support

For issues and questions:

    Check the troubleshooting section

    Review test examples

    Open an issue on GitHub

VectorDB - Making semantic search accessible and efficient for every application.