"""
Test suite for DocumentRAG
"""
import pytest
from document_processor import DocumentProcessor
from rag_engine import RAGEngine
import tempfile
import os


class TestDocumentProcessor:
    """Test document processing"""
    
    @pytest.fixture
    def processor(self):
        return DocumentProcessor()
    
    def test_processor_init(self, processor):
        """Test processor initializes without error"""
        assert processor is not None
        assert processor.ocr is not None
    
    def test_adaptive_chunk_simple(self, processor):
        """Test adaptive chunking on simple text"""
        chunks = [
            {
                'content': 'A' * 1000,  # 1000 chars
                'metadata': {'type': 'text', 'page': 1}
            }
        ]
        
        result = processor.adaptive_chunk(chunks, chunk_size=500, overlap=50)
        assert len(result) > 1  # Should be split
        assert all(len(c['content']) <= 700 for c in result)  # Reasonable size
    
    def test_adaptive_chunk_preserves_tables(self, processor):
        """Test that tables are preserved intact"""
        chunks = [
            {
                'content': 'TABLE:\n| A | B |\n| 1 | 2 |',
                'metadata': {'type': 'table', 'page': 1}
            }
        ]
        
        result = processor.adaptive_chunk(chunks)
        assert len(result) == 1  # Should not be split
        assert result[0]['metadata']['type'] == 'table'


class TestRAGEngine:
    """Test RAG engine"""
    
    @pytest.fixture
    def engine(self):
        # Use local storage for testing
        return RAGEngine(use_docker=False)
    
    def test_engine_init(self, engine):
        """Test engine initializes"""
        assert engine is not None
        assert engine.collection is not None
    
    def test_add_documents(self, engine):
        """Test adding documents"""
        chunks = [
            {
                'content': 'Test document about machine learning',
                'metadata': {'page': 1, 'type': 'text', 'source': 'test.pdf'}
            }
        ]
        
        count = engine.add_documents(chunks, 'test_doc_1')
        assert count == 1
        
        stats = engine.get_stats()
        assert stats['total_chunks'] >= 1
    
    def test_query(self, engine):
        """Test querying documents"""
        # Add test document
        chunks = [
            {
                'content': 'Machine learning is a subset of artificial intelligence',
                'metadata': {'page': 1, 'type': 'text', 'source': 'test.pdf'}
            }
        ]
        engine.add_documents(chunks, 'test_doc_2')
        
        # Query
        results = engine.query('What is machine learning?', n_results=1)
        assert len(results) > 0
        assert 'content' in results[0]
        assert 'metadata' in results[0]
        assert 'score' in results[0]
    
    def test_delete_document(self, engine):
        """Test deleting a document"""
        chunks = [
            {
                'content': 'To be deleted',
                'metadata': {'page': 1, 'type': 'text', 'source': 'temp.pdf'}
            }
        ]
        
        engine.add_documents(chunks, 'temp_doc')
        initial_count = engine.get_stats()['total_chunks']
        
        engine.delete_document('temp_doc')
        # Note: deletion may not be immediate in all backends
        
        # Verify no results for the deleted doc
        results = engine.query('to be deleted', n_results=10)
        doc_ids = [r['metadata'].get('doc_id') for r in results]
        assert 'temp_doc' not in doc_ids


def test_end_to_end_flow():
    """Test full pipeline"""
    processor = DocumentProcessor()
    engine = RAGEngine(use_docker=False)
    
    # Simulate chunks from a document
    chunks = [
        {
            'content': 'The quick brown fox jumps over the lazy dog',
            'metadata': {'page': 1, 'type': 'text', 'source': 'test.pdf'}
        },
        {
            'content': 'TABLE:\nName | Score\nAlice | 95\nBob | 87',
            'metadata': {'page': 2, 'type': 'table', 'source': 'test.pdf'}
        }
    ]
    
    # Process
    final_chunks = processor.adaptive_chunk(chunks)
    assert len(final_chunks) >= 2
    
    # Index
    count = engine.add_documents(final_chunks, 'e2e_test')
    assert count == len(final_chunks)
    
    # Query
    results = engine.query('fox', n_results=5)
    assert len(results) > 0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
