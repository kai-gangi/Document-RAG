# DocumentRAG

A layout-aware document retrieval system with GPT-powered Q&A. Upload PDFs, ask questions, and get answers synthesized from your documents using semantic search + OpenAI.

## Features

- **OCR with PaddleOCR** – Extracts text from scanned/image-heavy PDFs
- **Table Extraction** – Preserves tables using Camelot (lattice + stream modes)
- **Layout Awareness** – Handles multi-column documents by respecting spatial position
- **Adaptive Chunking** – Splits text intelligently (500 char chunks, 50 char overlap) while keeping tables intact
- **Semantic Search** – ChromaDB + Sentence-Transformers for fast, relevant retrieval
- **GPT Q&A** – OpenAI API synthesizes answers from retrieved document chunks
- **Streamlit UI** – Clean, simple interface for upload → query workflow

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure API key
Create `.env` file in this folder:
```
OPENAI_API_KEY=sk-proj-your-key-here
```

Get your key at: https://platform.openai.com/api-keys

### 3. Run the app
```bash
streamlit run app.py
```

Open browser at `http://localhost:8501`

## Usage

1. **Upload Tab** – Upload one or more PDFs
2. **Query Tab** – Ask a natural language question
3. **Analytics Tab** – View indexing stats and system info

The app automatically:
- Extracts text + tables
- Chunks content
- Embeds and indexes in ChromaDB
- Retrieves relevant chunks for your query
- Sends to GPT for synthesis

## Architecture

```
PDF → PaddleOCR + Camelot → Chunks → ChromaDB Embeddings → Query → GPT Answer
```

- **OCR/Extract**: `document_processor.py`
- **Embeddings/Retrieval**: `rag_engine.py`
- **UI**: `app.py`

## Storage

Documents are indexed in `./chroma_data/` (local persistent ChromaDB). Delete this folder to clear all data.

## Requirements

- Python 3.8+
- OpenAI API key (gpt-3.5-turbo or higher)
- ~2GB disk space (embeddings + temp files)
