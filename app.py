"""
Streamlit App - Layout-Aware Document RAG with OCR
"""
import streamlit as st
import os
import tempfile
import hashlib
from pathlib import Path
from dotenv import load_dotenv
import importlib

# Load environment variables from .env
env_path = Path(__file__).parent / ".env"
load_dotenv(env_path)


def get_openai_api_key() -> str | None:
    if "OPENAI_API_KEY" in st.secrets:
        return st.secrets["OPENAI_API_KEY"]
    return os.getenv("OPENAI_API_KEY")

# Page config
st.set_page_config(
    page_title="Document RAG",
    page_icon="📄",
    layout="wide"
)

# Initialize components
@st.cache_resource
def init_components():
    # Lazy import DocumentProcessor (may require heavy optional libs)
    processor = None
    engine = None
    try:
        dp_mod = importlib.import_module("document_processor")
        DocumentProcessor = getattr(dp_mod, "DocumentProcessor")
        processor = DocumentProcessor()
    except Exception as e:
        st.warning("Document processing features are unavailable: " + str(e))

    # Lazy import RAGEngine (may require chromadb/embeddings)
    try:
        re_mod = importlib.import_module("rag_engine")
        RAGEngine = getattr(re_mod, "RAGEngine")
        engine = RAGEngine(use_docker=False)
    except Exception as e:
        st.warning("RAG/Indexing features are unavailable: " + str(e))

    return processor, engine

processor, rag_engine = init_components()

# If core features missing, show a persistent note but keep the app running
if processor is None or rag_engine is None:
    st.info("Some advanced features (OCR, table extraction, or vector indexing) are unavailable on this deployment. Upload/Query will be disabled. See README for full requirements.")

# Load OpenAI API Key from Streamlit secrets first, then environment fallback
api_key = get_openai_api_key()

# Header
st.title("📄 Layout-Aware Document RAG")
st.caption("Extract and query tables, text, and multi-column PDFs with OCR")

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    
    st.divider()
    
    # Filter options
    st.subheader("🔍 Query Filters")
    content_filter = st.selectbox(
        "Content Type",
        ["All", "Text Only", "Tables Only"],
        help="Filter results by content type"
    )
    
    num_results = st.slider("Results", 1, 10, 5)
    
    # GPT model selection
    gpt_model = st.selectbox(
        "GPT Model",
        ["gpt-3.5-turbo", "gpt-4-turbo", "gpt-4"],
        index=0,
        help="gpt-3.5-turbo is fastest/cheapest, gpt-4 is most powerful"
    )
    
    st.divider()
    
    # Clear data
    if st.button("🗑️ Clear All Data", type="secondary"):
        rag_engine.clear_all()
        st.rerun()

# Main tabs
tab1, tab2, tab3 = st.tabs(["📤 Upload", "💬 Query", "📊 Analytics"])

# Upload Tab
with tab1:
    st.header("Upload Documents")
    
    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True
    )
    
    if uploaded_files:
        for uploaded_file in uploaded_files:
            with st.expander(f"📄 {uploaded_file.name}", expanded=True):
                # Generate doc ID
                doc_id = hashlib.md5(uploaded_file.name.encode()).hexdigest()[:8]
                
                col1, col2 = st.columns([3, 1])
                
                with col1:
                    if st.button(f"Process", key=f"process_{doc_id}"):
                        with st.spinner("Processing document..."):
                            # Save temp file
                            with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp:
                                tmp.write(uploaded_file.getvalue())
                                tmp_path = tmp.name
                            
                            try:
                                # Process document
                                progress = st.progress(0, "Extracting text with OCR...")
                                chunks = processor.extract_text_with_ocr(tmp_path)
                                
                                progress.progress(50, "Extracting tables...")
                                tables = processor.extract_tables(tmp_path)
                                
                                progress.progress(75, "Applying adaptive chunking...")
                                all_chunks = chunks + tables
                                final_chunks = processor.adaptive_chunk(all_chunks)
                                
                                progress.progress(90, "Indexing in ChromaDB...")
                                num_indexed = rag_engine.add_documents(final_chunks, doc_id)
                                
                                progress.progress(100, "Complete!")
                                
                                st.success(f"✅ Indexed {num_indexed} chunks ({len(chunks)} text, {len(tables)} tables)")
                                
                            finally:
                                os.unlink(tmp_path)
                
                with col2:
                    if st.button("🗑️", key=f"delete_{doc_id}"):
                        rag_engine.delete_document(doc_id)
                        st.success("Deleted!")
                        st.rerun()

# Query Tab
with tab2:
    st.header("Query Documents with GPT")
    
    query = st.text_input(
        "Ask a question about your documents",
        placeholder="e.g., What are the key findings in the report?"
    )
    
    if query:
        # Map filter
        filter_map = {
            "All": None,
            "Text Only": "text",
            "Tables Only": "table"
        }
        filter_type = filter_map[content_filter]
        
        with st.spinner("Searching documents..."):
            results = rag_engine.query(query, n_results=num_results, filter_type=filter_type)
        
        if results:
            # Prepare context for GPT
            context = "\n\n".join([
                f"Source: {r['metadata'].get('source', 'Unknown')} (Page {r['metadata'].get('page', '?')})\n{r['content']}"
                for r in results
            ])
            
            if api_key:
                st.subheader("📝 Answer")
                
                with st.spinner("Asking GPT..."):
                    try:
                        import openai
                        openai.api_key = api_key
                        resp = openai.ChatCompletion.create(
                            model=gpt_model,
                            messages=[
                                {
                                    "role": "system",
                                    "content": "You are a helpful assistant. Answer questions based on the provided document excerpts. If information is not in the documents, say so."
                                },
                                {
                                    "role": "user",
                                    "content": f"Question: {query}\n\nDocuments:\n{context}"
                                }
                            ],
                            temperature=0.7,
                            max_tokens=1000
                        )

                        # Different OpenAI client versions return different shapes
                        if hasattr(resp, "choices"):
                            answer = resp.choices[0].message.content if hasattr(resp.choices[0], 'message') else resp.choices[0].text
                        else:
                            answer = str(resp)
                        st.markdown(answer)
                        
                    except Exception as e:
                        st.error(f"Error calling GPT: {e}")
                        st.info("Make sure your API key is valid and has sufficient credits.")
            
            # Show retrieved sources
            st.subheader(f"📋 Retrieved Sources ({len(results)})")
            
            for i, result in enumerate(results, 1):
                score = result['score']
                content = result['content']
                metadata = result['metadata']
                
                with st.expander(f"Source {i} - {metadata.get('source', 'Unknown')} (Score: {score:.2%})", expanded=(i==1)):
                    st.caption(f"Page {metadata.get('page', '?')} | Type: {metadata.get('type', 'text')}")
                    
                    if metadata.get('type') == 'table':
                        st.code(content, language="markdown")
                    else:
                        st.text(content[:500] + "..." if len(content) > 500 else content)
        else:
            st.info("No results found. Try a different query or upload more documents.")

# Analytics Tab
with tab3:
    st.header("Document Analytics")
    
    stats = rag_engine.get_stats() if rag_engine is not None else {"total_chunks": 0}
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Chunks", stats['total_chunks'])
    
    with col2:
        st.metric("Storage", "ChromaDB (Local)")
    
    with col3:
        st.metric("Embedding Model", "all-MiniLM-L6-v2")
    
    st.divider()
    
    st.subheader("🔧 System Info")
    st.json({
        "ocr_engine": "PaddleOCR",
        "table_extraction": "Camelot",
        "vector_store": "ChromaDB (Local)",
        "chunking": "Adaptive (500 chars, 50 overlap)",
        "embedding_model": "all-MiniLM-L6-v2"
    })

# Footer
st.divider()
st.caption("Layout-Aware Document RAG | PaddleOCR • Camelot • ChromaDB (Local) • Streamlit")
