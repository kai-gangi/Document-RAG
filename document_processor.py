"""
Document Processor - Handles OCR, table extraction, and adaptive chunking
"""
import os
from typing import List, Dict, Any
from paddleocr import PaddleOCR
import camelot
from PyPDF2 import PdfReader
import tempfile


class DocumentProcessor:
    def __init__(self):
        # Initialize PaddleOCR for text extraction
        self.ocr = PaddleOCR(use_angle_cls=True, lang='en')
    
    def extract_text_with_ocr(self, pdf_path: str) -> List[Dict[str, Any]]:
        """Extract text from PDF using PaddleOCR with layout awareness"""
        chunks = []
        
        try:
            # Convert PDF pages to images and OCR
            from pdf2image import convert_from_path
            images = convert_from_path(pdf_path)
            
            for page_num, image in enumerate(images, 1):
                # Save temp image for OCR
                with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
                    image.save(tmp.name)
                    result = self.ocr.ocr(tmp.name, cls=True)
                    os.unlink(tmp.name)
                
                if result and result[0]:
                    # Group text by vertical position (layout-aware)
                    lines = self._group_by_layout(result[0])
                    text = '\n'.join(lines)
                    
                    if text.strip():
                        chunks.append({
                            'content': text,
                            'metadata': {
                                'page': page_num,
                                'type': 'text',
                                'source': os.path.basename(pdf_path)
                            }
                        })
        except Exception as e:
            print(f"OCR extraction error: {e}")
            # Fallback to PyPDF2
            chunks = self._extract_with_pypdf(pdf_path)
        
        return chunks
    
    def _group_by_layout(self, ocr_result: List) -> List[str]:
        """Group OCR results by layout position (handles multi-column)"""
        if not ocr_result:
            return []
        
        # Sort by vertical position, then horizontal
        sorted_results = sorted(ocr_result, key=lambda x: (x[0][0][1], x[0][0][0]))
        
        lines = []
        current_line = []
        last_y = None
        threshold = 20  # Vertical threshold for same line
        
        for item in sorted_results:
            box, (text, conf) = item
            y = box[0][1]
            
            if last_y is None or abs(y - last_y) < threshold:
                current_line.append(text)
            else:
                if current_line:
                    lines.append(' '.join(current_line))
                current_line = [text]
            last_y = y
        
        if current_line:
            lines.append(' '.join(current_line))
        
        return lines
    
    def _extract_with_pypdf(self, pdf_path: str) -> List[Dict[str, Any]]:
        """Fallback text extraction using PyPDF2"""
        chunks = []
        reader = PdfReader(pdf_path)
        
        for page_num, page in enumerate(reader.pages, 1):
            text = page.extract_text()
            if text and text.strip():
                chunks.append({
                    'content': text,
                    'metadata': {
                        'page': page_num,
                        'type': 'text',
                        'source': os.path.basename(pdf_path)
                    }
                })
        return chunks
    
    def extract_tables(self, pdf_path: str) -> List[Dict[str, Any]]:
        """Extract tables from PDF using Camelot"""
        chunks = []
        
        try:
            # Try lattice method first (for bordered tables)
            tables = camelot.read_pdf(pdf_path, pages='all', flavor='lattice')
            
            if len(tables) == 0:
                # Fallback to stream method (for borderless tables)
                tables = camelot.read_pdf(pdf_path, pages='all', flavor='stream')
            
            for i, table in enumerate(tables):
                # Convert table to markdown format
                df = table.df
                table_text = df.to_markdown(index=False)
                
                chunks.append({
                    'content': f"TABLE {i+1}:\n{table_text}",
                    'metadata': {
                        'page': table.page,
                        'type': 'table',
                        'source': os.path.basename(pdf_path),
                        'table_index': i
                    }
                })
        except Exception as e:
            print(f"Table extraction error: {e}")
        
        return chunks
    
    def adaptive_chunk(self, chunks: List[Dict[str, Any]], 
                       chunk_size: int = 500, 
                       overlap: int = 50) -> List[Dict[str, Any]]:
        """Apply adaptive chunking based on content type"""
        result = []
        
        for chunk in chunks:
            content = chunk['content']
            metadata = chunk['metadata']
            
            # Tables are kept intact (don't split)
            if metadata.get('type') == 'table':
                result.append(chunk)
                continue
            
            # Text is chunked with overlap
            if len(content) <= chunk_size:
                result.append(chunk)
            else:
                # Split into smaller chunks
                words = content.split()
                current_chunk = []
                current_length = 0
                
                for word in words:
                    current_chunk.append(word)
                    current_length += len(word) + 1
                    
                    if current_length >= chunk_size:
                        chunk_text = ' '.join(current_chunk)
                        result.append({
                            'content': chunk_text,
                            'metadata': {**metadata, 'chunk_index': len(result)}
                        })
                        # Keep overlap words
                        overlap_words = current_chunk[-overlap//5:] if overlap > 0 else []
                        current_chunk = overlap_words
                        current_length = sum(len(w) + 1 for w in current_chunk)
                
                if current_chunk:
                    result.append({
                        'content': ' '.join(current_chunk),
                        'metadata': {**metadata, 'chunk_index': len(result)}
                    })
        
        return result
    
    def process_document(self, pdf_path: str) -> List[Dict[str, Any]]:
        """Full document processing pipeline"""
        # Extract text with OCR
        text_chunks = self.extract_text_with_ocr(pdf_path)
        
        # Extract tables
        table_chunks = self.extract_tables(pdf_path)
        
        # Combine and apply adaptive chunking
        all_chunks = text_chunks + table_chunks
        final_chunks = self.adaptive_chunk(all_chunks)
        
        return final_chunks
