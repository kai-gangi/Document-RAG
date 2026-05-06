"""
RAG Engine - Handles vector storage and retrieval using ChromaDB
"""
import chromadb
from chromadb.config import Settings
from typing import List, Dict, Any, Optional
from sentence_transformers import SentenceTransformer


class RAGEngine:
    def __init__(self, host: str = "localhost", port: int = 8000, use_docker: bool = True):
        """Initialize RAG engine with ChromaDB connection"""
        if use_docker:
            # Connect to Docker ChromaDB
            self.client = chromadb.HttpClient(host=host, port=port)
        else:
            # Use persistent local storage
            self.client = chromadb.PersistentClient(path="./chroma_data")
        
        # Initialize embedding model
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name="documents",
            metadata={"hnsw:space": "cosine"}
        )
    
    def add_documents(self, chunks: List[Dict[str, Any]], doc_id: str) -> int:
        """Add document chunks to vector store"""
        if not chunks:
            return 0
        
        documents = []
        metadatas = []
        ids = []
        embeddings = []
        
        for i, chunk in enumerate(chunks):
            content = chunk['content']
            metadata = chunk['metadata']
            metadata['doc_id'] = doc_id
            
            # Generate embedding
            embedding = self.embedding_model.encode(content).tolist()
            
            documents.append(content)
            metadatas.append(metadata)
            ids.append(f"{doc_id}_{i}")
            embeddings.append(embedding)
        
        # Add to ChromaDB
        self.collection.add(
            documents=documents,
            metadatas=metadatas,
            ids=ids,
            embeddings=embeddings
        )
        
        return len(documents)
    
    def query(self, query_text: str, n_results: int = 5, 
              filter_type: Optional[str] = None) -> List[Dict[str, Any]]:
        """Query documents with optional layout-aware filtering"""
        # Generate query embedding
        query_embedding = self.embedding_model.encode(query_text).tolist()
        
        # Build filter
        where_filter = None
        if filter_type:
            where_filter = {"type": filter_type}
        
        # Query ChromaDB
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where_filter,
            include=["documents", "metadatas", "distances"]
        )
        
        # Format results
        formatted = []
        if results['documents'] and results['documents'][0]:
            for i, doc in enumerate(results['documents'][0]):
                formatted.append({
                    'content': doc,
                    'metadata': results['metadatas'][0][i],
                    'score': 1 - results['distances'][0][i]  # Convert distance to similarity
                })
        
        return formatted
    
    def get_stats(self) -> Dict[str, Any]:
        """Get collection statistics"""
        count = self.collection.count()
        return {
            'total_chunks': count,
            'collection_name': 'documents'
        }
    
    def delete_document(self, doc_id: str) -> bool:
        """Delete all chunks for a document"""
        try:
            # Get all IDs for this document
            results = self.collection.get(
                where={"doc_id": doc_id},
                include=[]
            )
            if results['ids']:
                self.collection.delete(ids=results['ids'])
            return True
        except Exception as e:
            print(f"Delete error: {e}")
            return False
    
    def clear_all(self):
        """Clear all documents from collection"""
        self.client.delete_collection("documents")
        self.collection = self.client.get_or_create_collection(
            name="documents",
            metadata={"hnsw:space": "cosine"}
        )
