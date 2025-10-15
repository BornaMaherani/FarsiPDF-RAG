import pytest
import numpy as np
import tempfile
import os
import shutil
from vectordb import VectorStore, ChromaVectorStore, InMemoryVectorStore

class TestChromaVectorStore:
    """Test ChromaDB implementation"""
    
    @pytest.fixture
    def vector_store(self):
        """Create a temporary ChromaDB instance with manual cleanup"""
        temp_dir = tempfile.mkdtemp()
        store = ChromaVectorStore(persist_directory=temp_dir)
        yield store
        # Manual cleanup for ChromaDB on Windows
        try:
            if hasattr(store, 'client'):
                del store.client
            if hasattr(store, 'collection'):
                del store.collection
            shutil.rmtree(temp_dir, ignore_errors=True)
        except:
            pass
    
    @pytest.fixture
    def sample_embeddings(self):
        """Generate sample embeddings for testing"""
        embedding1 = [0.1, 0.2, 0.3, 0.4, 0.5]
        embedding2 = [0.6, 0.7, 0.8, 0.9, 1.0]
        embedding3 = [0.1, 0.1, 0.1, 0.1, 0.1]
        query_embedding = [0.1, 0.2, 0.3, 0.4, 0.5]
        
        return {
            'embedding1': embedding1,
            'embedding2': embedding2,
            'embedding3': embedding3,
            'query': query_embedding
        }
    
    @pytest.fixture
    def sample_metadata(self):
        """Generate sample metadata for testing"""
        return {
            'doc1': {'title': 'Document 1', 'source': 'wiki', 'category': 'science'},
            'doc2': {'title': 'Document 2', 'source': 'news', 'category': 'technology'},
            'doc3': {'title': 'Document 3', 'source': 'wiki', 'category': 'history'}
        }
    
    def test_add_embeddings(self, vector_store, sample_embeddings, sample_metadata):
        """Test adding embeddings to the vector store"""
        doc_id1 = vector_store.add_embeddings(
            embeddings=sample_embeddings['embedding1'],
            metadata=sample_metadata['doc1'],
            document_id='doc1'
        )
        
        doc_id2 = vector_store.add_embeddings(
            embeddings=sample_embeddings['embedding2'],
            metadata=sample_metadata['doc2'],
            document_id='doc2'
        )
        
        assert doc_id1 == 'doc1'
        assert doc_id2 == 'doc2'
    
    def test_search_similarity(self, vector_store, sample_embeddings, sample_metadata):
        """Test similarity search functionality"""
        # Add embeddings
        vector_store.add_embeddings(
            embeddings=sample_embeddings['embedding1'],
            metadata=sample_metadata['doc1'],
            document_id='doc1'
        )
        vector_store.add_embeddings(
            embeddings=sample_embeddings['embedding2'],
            metadata=sample_metadata['doc2'],
            document_id='doc2'
        )
        vector_store.add_embeddings(
            embeddings=sample_embeddings['embedding3'],
            metadata=sample_metadata['doc3'],
            document_id='doc3'
        )
        
        # Search with query similar to embedding1
        results = vector_store.search(
            query_embedding=sample_embeddings['query'],
            top_k=2
        )
        
        # Should return results sorted by similarity
        assert len(results) == 2
        # The most similar should be doc1 (identical embeddings)
        assert results[0]['document_id'] == 'doc1'
        # Score should be very close to 1.0 for identical vectors
        assert results[0]['score'] > 0.99
    
    def test_search_with_filters(self, vector_store, sample_embeddings, sample_metadata):
        """Test search with metadata filters"""
        # Add embeddings
        vector_store.add_embeddings(
            embeddings=sample_embeddings['embedding1'],
            metadata=sample_metadata['doc1'],
            document_id='doc1'
        )
        vector_store.add_embeddings(
            embeddings=sample_embeddings['embedding2'],
            metadata=sample_metadata['doc2'],
            document_id='doc2'
        )
        vector_store.add_embeddings(
            embeddings=sample_embeddings['embedding3'],
            metadata=sample_metadata['doc3'],
            document_id='doc3'
        )
        
        # Search with source filter
        results = vector_store.search(
            query_embedding=sample_embeddings['query'],
            top_k=5,
            filters={'source': 'wiki'}
        )
        
        # Should only return documents from wiki source
        assert len(results) == 2  # doc1 and doc3 are from wiki
        for result in results:
            assert result['metadata']['source'] == 'wiki'
    
    def test_search_top_k(self, vector_store, sample_embeddings, sample_metadata):
        """Test that top_k parameter works correctly"""
        # Add multiple embeddings
        for i in range(10):
            vector_store.add_embeddings(
                embeddings=[float(i), float(i+1), float(i+2), float(i+3), float(i+4)],
                metadata={'doc_id': f'doc{i}'},
                document_id=f'doc{i}'
            )
        
        # Search with different top_k values
        for top_k in [1, 3, 5]:
            results = vector_store.search(
                query_embedding=[0.0, 1.0, 2.0, 3.0, 4.0],
                top_k=top_k
            )
            assert len(results) == top_k
    
    def test_delete_embedding(self, vector_store, sample_embeddings, sample_metadata):
        """Test deleting embeddings from the vector store"""
        # Add embeddings
        vector_store.add_embeddings(
            embeddings=sample_embeddings['embedding1'],
            metadata=sample_metadata['doc1'],
            document_id='doc1'
        )
        vector_store.add_embeddings(
            embeddings=sample_embeddings['embedding2'],
            metadata=sample_metadata['doc2'],
            document_id='doc2'
        )
        
        # Verify documents exist
        results_before = vector_store.search(
            query_embedding=sample_embeddings['query'],
            top_k=5
        )
        doc_ids_before = {result['document_id'] for result in results_before}
        assert 'doc1' in doc_ids_before
        assert 'doc2' in doc_ids_before
        
        # Delete one document
        delete_result = vector_store.delete('doc1')
        assert delete_result is True
        
        # Verify document was deleted
        results_after = vector_store.search(
            query_embedding=sample_embeddings['query'],
            top_k=5
        )
        doc_ids_after = {result['document_id'] for result in results_after}
        assert 'doc1' not in doc_ids_after
        assert 'doc2' in doc_ids_after
    
    def test_delete_nonexistent(self, vector_store):
        """Test deleting a non-existent document"""
        result = vector_store.delete('nonexistent_id')
        # Should return True (ChromaDB considers deletion of non-existent as success)
        assert result is True
    
    def test_update_existing(self, vector_store, sample_embeddings, sample_metadata):
        """Test updating existing embeddings (upsert behavior)"""
        # Add initial embedding
        vector_store.add_embeddings(
            embeddings=sample_embeddings['embedding1'],
            metadata=sample_metadata['doc1'],
            document_id='doc1'
        )
        
        # Update with new embedding and metadata
        vector_store.add_embeddings(
            embeddings=sample_embeddings['embedding2'],
            metadata={'title': 'Updated Document', 'source': 'updated'},
            document_id='doc1'
        )
        
        # Search and verify update
        results = vector_store.search(
            query_embedding=sample_embeddings['embedding2'],
            top_k=1
        )
        
        assert len(results) == 1
        assert results[0]['document_id'] == 'doc1'
        assert results[0]['metadata']['title'] == 'Updated Document'
    
    def test_persistence(self, sample_embeddings, sample_metadata):
        """Test that ChromaDB persists data across instances"""
        temp_dir = tempfile.mkdtemp()
        try:
            # Create first instance and add data
            store1 = ChromaVectorStore(persist_directory=temp_dir)
            store1.add_embeddings(
                embeddings=sample_embeddings['embedding1'],
                metadata=sample_metadata['doc1'],
                document_id='doc1'
            )
            
            # Explicitly cleanup first store
            del store1.collection
            del store1.client
            
            # Create second instance and verify data exists
            store2 = ChromaVectorStore(persist_directory=temp_dir)
            results = store2.search(
                query_embedding=sample_embeddings['query'],
                top_k=1
            )
            
            assert len(results) == 1
            assert results[0]['document_id'] == 'doc1'
            
            # Cleanup second store
            del store2.collection
            del store2.client
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


class TestInMemoryVectorStore:
    """Test In-Memory implementation"""
    
    @pytest.fixture
    def vector_store(self):
        """Create an in-memory vector store"""
        return InMemoryVectorStore(max_size=1000)
    
    @pytest.fixture
    def sample_embeddings(self):
        """Generate sample embeddings for testing"""
        embedding1 = [0.1, 0.2, 0.3, 0.4, 0.5]
        embedding2 = [0.6, 0.7, 0.8, 0.9, 1.0]
        embedding3 = [0.1, 0.1, 0.1, 0.1, 0.1]
        query_embedding = [0.1, 0.2, 0.3, 0.4, 0.5]
        
        return {
            'embedding1': embedding1,
            'embedding2': embedding2,
            'embedding3': embedding3,
            'query': query_embedding
        }
    
    @pytest.fixture
    def sample_metadata(self):
        """Generate sample metadata for testing"""
        return {
            'doc1': {'title': 'Document 1', 'source': 'wiki', 'category': 'science'},
            'doc2': {'title': 'Document 2', 'source': 'news', 'category': 'technology'},
            'doc3': {'title': 'Document 3', 'source': 'wiki', 'category': 'history'}
        }
    
    def test_add_embeddings(self, vector_store, sample_embeddings, sample_metadata):
        """Test adding embeddings to the vector store"""
        doc_id1 = vector_store.add_embeddings(
            embeddings=sample_embeddings['embedding1'],
            metadata=sample_metadata['doc1'],
            document_id='doc1'
        )
        
        doc_id2 = vector_store.add_embeddings(
            embeddings=sample_embeddings['embedding2'],
            metadata=sample_metadata['doc2'],
            document_id='doc2'
        )
        
        assert doc_id1 == 'doc1'
        assert doc_id2 == 'doc2'
    
    def test_search_similarity(self, vector_store, sample_embeddings, sample_metadata):
        """Test similarity search functionality"""
        # Add embeddings
        vector_store.add_embeddings(
            embeddings=sample_embeddings['embedding1'],
            metadata=sample_metadata['doc1'],
            document_id='doc1'
        )
        vector_store.add_embeddings(
            embeddings=sample_embeddings['embedding2'],
            metadata=sample_metadata['doc2'],
            document_id='doc2'
        )
        vector_store.add_embeddings(
            embeddings=sample_embeddings['embedding3'],
            metadata=sample_metadata['doc3'],
            document_id='doc3'
        )
        
        # Search with query similar to embedding1
        results = vector_store.search(
            query_embedding=sample_embeddings['query'],
            top_k=2
        )
        
        # Should return results sorted by similarity
        assert len(results) == 2
        assert results[0]['score'] >= results[1]['score']
        
        # The most similar should be doc1 (identical embeddings)
        assert results[0]['document_id'] == 'doc1'
        assert results[0]['score'] == pytest.approx(1.0, rel=1e-5)
    
    def test_search_with_filters(self, vector_store, sample_embeddings, sample_metadata):
        """Test search with metadata filters"""
        # Add embeddings
        vector_store.add_embeddings(
            embeddings=sample_embeddings['embedding1'],
            metadata=sample_metadata['doc1'],
            document_id='doc1'
        )
        vector_store.add_embeddings(
            embeddings=sample_embeddings['embedding2'],
            metadata=sample_metadata['doc2'],
            document_id='doc2'
        )
        vector_store.add_embeddings(
            embeddings=sample_embeddings['embedding3'],
            metadata=sample_metadata['doc3'],
            document_id='doc3'
        )
        
        # Search with source filter
        results = vector_store.search(
            query_embedding=sample_embeddings['query'],
            top_k=5,
            filters={'source': 'wiki'}
        )
        
        # Should only return documents from wiki source
        assert len(results) == 2
        for result in results:
            assert result['metadata']['source'] == 'wiki'
    
    def test_search_top_k(self, vector_store, sample_embeddings, sample_metadata):
        """Test that top_k parameter works correctly"""
        # Add multiple embeddings
        for i in range(10):
            vector_store.add_embeddings(
                embeddings=[float(i), float(i+1), float(i+2), float(i+3), float(i+4)],
                metadata={'doc_id': f'doc{i}'},
                document_id=f'doc{i}'
            )
        
        # Search with different top_k values
        for top_k in [1, 3, 5]:
            results = vector_store.search(
                query_embedding=[0.0, 1.0, 2.0, 3.0, 4.0],
                top_k=top_k
            )
            assert len(results) == top_k
    
    def test_delete_embedding(self, vector_store, sample_embeddings, sample_metadata):
        """Test deleting embeddings from the vector store"""
        # Add embeddings
        vector_store.add_embeddings(
            embeddings=sample_embeddings['embedding1'],
            metadata=sample_metadata['doc1'],
            document_id='doc1'
        )
        vector_store.add_embeddings(
            embeddings=sample_embeddings['embedding2'],
            metadata=sample_metadata['doc2'],
            document_id='doc2'
        )
        
        # Verify documents exist
        results_before = vector_store.search(
            query_embedding=sample_embeddings['query'],
            top_k=5
        )
        doc_ids_before = {result['document_id'] for result in results_before}
        assert 'doc1' in doc_ids_before
        assert 'doc2' in doc_ids_before
        
        # Delete one document
        delete_result = vector_store.delete('doc1')
        assert delete_result is True
        
        # Verify document was deleted
        results_after = vector_store.search(
            query_embedding=sample_embeddings['query'],
            top_k=5
        )
        doc_ids_after = {result['document_id'] for result in results_after}
        assert 'doc1' not in doc_ids_after
        assert 'doc2' in doc_ids_after
    
    def test_delete_nonexistent(self, vector_store):
        """Test deleting a non-existent document"""
        result = vector_store.delete('nonexistent_id')
        assert result is False
    
    def test_update_existing(self, vector_store, sample_embeddings, sample_metadata):
        """Test updating existing embeddings (upsert behavior)"""
        # Add initial embedding
        vector_store.add_embeddings(
            embeddings=sample_embeddings['embedding1'],
            metadata=sample_metadata['doc1'],
            document_id='doc1'
        )
        
        # Update with new embedding and metadata
        vector_store.add_embeddings(
            embeddings=sample_embeddings['embedding2'],
            metadata={'title': 'Updated Document', 'source': 'updated'},
            document_id='doc1'
        )
        
        # Search and verify update
        results = vector_store.search(
            query_embedding=sample_embeddings['embedding2'],
            top_k=1
        )
        
        assert len(results) == 1
        assert results[0]['document_id'] == 'doc1'
        assert results[0]['metadata']['title'] == 'Updated Document'
        assert results[0]['score'] == pytest.approx(1.0, rel=1e-5)
    
    def test_lru_eviction(self, sample_embeddings, sample_metadata):
        """Test LRU cache eviction policy"""
        store = InMemoryVectorStore(max_size=2)
        
        # Add two documents
        store.add_embeddings(
            embeddings=sample_embeddings['embedding1'],
            metadata=sample_metadata['doc1'],
            document_id='doc1'
        )
        store.add_embeddings(
            embeddings=sample_embeddings['embedding2'],
            metadata=sample_metadata['doc2'],
            document_id='doc2'
        )
        
        # Access doc1 to make it recently used
        store.search(
            query_embedding=sample_embeddings['embedding1'],
            top_k=1
        )
        
        # Add third document - should evict doc2 (least recently used)
        store.add_embeddings(
            embeddings=sample_embeddings['embedding3'],
            metadata=sample_metadata['doc3'],
            document_id='doc3'
        )
        
        # Verify doc2 was evicted
        results = store.search(
            query_embedding=sample_embeddings['query'],
            top_k=5
        )
        doc_ids = {result['document_id'] for result in results}
        
        assert 'doc2' not in doc_ids
        assert 'doc1' in doc_ids
        assert 'doc3' in doc_ids
    
    def test_cosine_similarity_calculation(self):
        """Test cosine similarity calculation"""
        from vectordb.in_memory import cosine_similarity
        import numpy as np
        
        # Test identical vectors
        vec1 = np.array([1.0, 0.0, 0.0])
        vec2 = np.array([1.0, 0.0, 0.0])
        assert cosine_similarity(vec1, vec2) == pytest.approx(1.0, rel=1e-5)
        
        # Test orthogonal vectors
        vec1 = np.array([1.0, 0.0, 0.0])
        vec2 = np.array([0.0, 1.0, 0.0])
        assert cosine_similarity(vec1, vec2) == pytest.approx(0.0, rel=1e-5)
        
        # Test opposite vectors
        vec1 = np.array([1.0, 0.0, 0.0])
        vec2 = np.array([-1.0, 0.0, 0.0])
        assert cosine_similarity(vec1, vec2) == pytest.approx(-1.0, rel=1e-5)


def test_rag_workflow():
    """Test a complete RAG workflow scenario"""
    store = InMemoryVectorStore()
    
    # Simulate document ingestion phase
    documents = [
        {
            'id': 'doc1',
            'embedding': [0.1, 0.2, 0.3, 0.4, 0.5],
            'metadata': {'content': 'Machine learning is a subset of AI.', 'topic': 'AI'}
        },
        {
            'id': 'doc2', 
            'embedding': [0.6, 0.7, 0.8, 0.9, 1.0],
            'metadata': {'content': 'Python is a programming language.', 'topic': 'Programming'}
        },
        {
            'id': 'doc3',
            'embedding': [0.15, 0.25, 0.35, 0.45, 0.55],
            'metadata': {'content': 'Deep learning uses neural networks.', 'topic': 'AI'}
        }
    ]
    
    # Add all documents to vector store
    for doc in documents:
        store.add_embeddings(
            embeddings=doc['embedding'],
            metadata=doc['metadata'],
            document_id=doc['id']
        )
    
    # Simulate query phase
    query_embedding = [0.12, 0.22, 0.32, 0.42, 0.52]
    
    # Search without filters
    results = store.search(query_embedding=query_embedding, top_k=2)
    assert len(results) == 2
    
    # Search with topic filter
    results_filtered = store.search(
        query_embedding=query_embedding,
        top_k=2,
        filters={'topic': 'AI'}
    )
    
    # Should only return AI-related documents
    for result in results_filtered:
        assert result['metadata']['topic'] == 'AI'
    
    # Verify scores make sense
    if len(results_filtered) > 1:
        assert results_filtered[0]['score'] >= results_filtered[1]['score']
    
    # Test deletion
    store.delete('doc1')
    results_after_deletion = store.search(query_embedding=query_embedding, top_k=5)
    doc_ids_after = {result['document_id'] for result in results_after_deletion}
    assert 'doc1' not in doc_ids_after


if __name__ == '__main__':
    pytest.main([__file__, '-v'])