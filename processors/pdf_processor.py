"""
PDF processor for Persian PDFs with advanced text extraction and sentence chunking.
"""

import os
import re
from typing import List, Dict, Any, Optional, Iterator, Tuple
from dataclasses import dataclass
import hashlib
import PyPDF2

from .text_processor import PersianTextProcessor, ProcessedSentence

@dataclass
class PDFChunk:
    """Represents a chunk of text from PDF with metadata."""
    text: str
    sentence: ProcessedSentence
    page_number: int
    chunk_id: str
    metadata: Dict[str, Any]

class PDFProcessor:
    """
    Advanced PDF processor for Persian documents with sentence-level chunking.
    Uses the enhanced Farsi text extraction method we discussed.
    """
    
    def __init__(self, 
                 text_processor: Optional[PersianTextProcessor] = None,
                 min_sentence_length: int = 10,
                 max_sentence_length: int = 200):
        """
        Initialize PDF processor.
        
        Args:
            text_processor: PersianTextProcessor instance (creates default if None)
            min_sentence_length: Minimum characters for a valid sentence
            max_sentence_length: Maximum characters for a valid sentence
        """
        self.text_processor = text_processor or PersianTextProcessor()
        self.min_sentence_length = min_sentence_length
        self.max_sentence_length = max_sentence_length
    
    def extract_text_from_pdf(self, pdf_path: str) -> List[Tuple[int, str]]:
        """
        Extract text from PDF with preserved structure using enhanced PyPDF2 method.
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            List of tuples (page_number, extracted_text)
        """
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        
        pages_text = []
        
        with open(pdf_path, 'rb') as file:
            reader = PyPDF2.PdfReader(file)
            
            for page_num, page in enumerate(reader.pages, 1):
                try:
                    raw_text = page.extract_text()
                    if not raw_text.strip():
                        continue
                        
                    # Enhanced text extraction with structure preservation
                    processed_text = self._process_page_text(raw_text, page_num)
                    pages_text.append((page_num, processed_text))
                    
                except Exception as e:
                    print(f"Warning: Could not extract text from page {page_num}: {e}")
                    continue
        
        return pages_text
    
    def _process_page_text(self, raw_text: str, page_num: int) -> str:
        """
        Process raw page text to preserve structure for Persian content.
        Based on our enhanced Farsi text extraction method.
        
        Args:
            raw_text: Raw text extracted from PDF page
            page_num: Page number for context
            
        Returns:
            Processed text with preserved structure
        """
        # Split into lines and clean
        lines = raw_text.split('\n')
        cleaned_lines = []
        current_paragraph = []
        
        farsi_endings = ['۔', '،', '؛', '؟', '!', '.']
        farsi_bullets = ['•', '·', '▪', '➢', '–', '-', '*', '•']
        
        for line in lines:
            line = line.strip()
            if not line:
                if current_paragraph:
                    cleaned_lines.append(' '.join(current_paragraph))
                    current_paragraph = []
                continue
            
            # Check if this line should start a new paragraph
            is_new_paragraph = (
                not current_paragraph or
                len(line) < 30 or
                any(line.startswith(bullet) for bullet in farsi_bullets) or
                any(line.endswith(ending) for ending in farsi_endings) or
                (current_paragraph and len(current_paragraph[-1]) > 60)
            )
            
            if is_new_paragraph and current_paragraph:
                cleaned_lines.append(' '.join(current_paragraph))
                current_paragraph = []
            
            current_paragraph.append(line)
        
        # Don't forget the last paragraph
        if current_paragraph:
            cleaned_lines.append(' '.join(current_paragraph))
        
        # Format bullet points consistently
        final_lines = []
        for line in cleaned_lines:
            # Format main bullets
            for bullet in ['•', '·', '▪', '➢']:
                if line.startswith(bullet):
                    line = f"• {line[len(bullet):].strip()}"
                    break
            
            # Format sub-bullets
            for bullet in ['o', '◦', '○']:
                if line.startswith(bullet):
                    line = f"o {line[len(bullet):].strip()}"
                    break
            
            final_lines.append(line)
        
        return '\n'.join(final_lines)
    
    def _generate_chunk_id(self, text: str, page_num: int, sentence_index: int) -> str:
        """Generate unique chunk ID."""
        content_hash = hashlib.md5(f"{text}_{page_num}_{sentence_index}".encode()).hexdigest()[:8]
        return f"chunk_{page_num}_{sentence_index}_{content_hash}"
    
    def process_pdf(self, pdf_path: str, document_id: Optional[str] = None) -> List[PDFChunk]:
        """
        Process PDF and chunk into sentences with metadata.
        
        Args:
            pdf_path: Path to PDF file
            document_id: Optional document identifier (uses filename if None)
            
        Returns:
            List of PDF chunks ready for embedding
        """
        if document_id is None:
            document_id = os.path.splitext(os.path.basename(pdf_path))[0]
        
        # Extract text from PDF
        pages_text = self.extract_text_from_pdf(pdf_path)
        
        all_chunks = []
        
        for page_num, page_text in pages_text:
            # Process page text into sentences
            sentences = self.text_processor.process_text(page_text)
            
            # Filter sentences by length
            filtered_sentences = [
                s for s in sentences 
                if self.min_sentence_length <= len(s.text) <= self.max_sentence_length
            ]
            
            # Create chunks for each sentence
            for sentence in filtered_sentences:
                chunk_id = self._generate_chunk_id(sentence.text, page_num, sentence.sentence_index)
                
                chunk = PDFChunk(
                    text=sentence.text,
                    sentence=sentence,
                    page_number=page_num,
                    chunk_id=chunk_id,
                    metadata={
                        "document_id": document_id,
                        "page_number": page_num,
                        "sentence_index": sentence.sentence_index,
                        "token_count": sentence.token_count,
                        "has_bullet": sentence.has_bullet,
                        "bullet_level": sentence.bullet_level,
                        "is_paragraph_start": sentence.is_paragraph_start,
                        "source_file": os.path.basename(pdf_path)
                    }
                )
                
                all_chunks.append(chunk)
        
        return all_chunks
    
    def process_pdf_to_embeddings_format(self, pdf_path: str, 
                                       embedding_provider,
                                       vector_store) -> Dict[str, Any]:
        """
        Process PDF and prepare for embedding storage in one go.
        
        Args:
            pdf_path: Path to PDF file
            embedding_provider: Embedding provider instance
            vector_store: Vector store instance
            
        Returns:
            Processing results and statistics
        """
        # Process PDF into chunks
        chunks = self.process_pdf(pdf_path)
        
        if not chunks:
            return {"success": False, "message": "No chunks extracted from PDF"}
        
        # Extract texts for embedding
        texts = [chunk.text for chunk in chunks]
        
        # Generate embeddings
        try:
            embeddings = embedding_provider.embed_texts(texts)
        except Exception as e:
            return {"success": False, "message": f"Embedding generation failed: {e}"}
        
        # Store in vector database
        stored_ids = []
        for chunk, embedding in zip(chunks, embeddings):
            try:
                stored_id = vector_store.add_embeddings(
                    embeddings=embedding,
                    metadata=chunk.metadata,
                    document_id=chunk.chunk_id
                )
                stored_ids.append(stored_id)
            except Exception as e:
                print(f"Warning: Failed to store chunk {chunk.chunk_id}: {e}")
                continue
        
        # Get processing statistics
        stats = self.text_processor.get_processing_stats([chunk.sentence for chunk in chunks])
        
        return {
            "success": True,
            "document_id": chunks[0].metadata["document_id"],
            "total_chunks": len(chunks),
            "stored_chunks": len(stored_ids),
            "processing_stats": stats,
            "chunk_ids": stored_ids
        }
    
    def batch_process_pdfs(self, pdf_directory: str, 
                          embedding_provider,
                          vector_store,
                          file_pattern: str = "*.pdf") -> Dict[str, Any]:
        """
        Process all PDFs in a directory.
        
        Args:
            pdf_directory: Directory containing PDF files
            embedding_provider: Embedding provider instance
            vector_store: Vector store instance
            file_pattern: File pattern to match PDFs
            
        Returns:
            Batch processing results
        """
        import glob
        
        pdf_files = glob.glob(os.path.join(pdf_directory, file_pattern))
        results = {}
        
        for pdf_file in pdf_files:
            try:
                result = self.process_pdf_to_embeddings_format(
                    pdf_file, embedding_provider, vector_store
                )
                results[os.path.basename(pdf_file)] = result
            except Exception as e:
                results[os.path.basename(pdf_file)] = {
                    "success": False,
                    "message": f"Processing failed: {e}"
                }
        
        # Summary statistics
        successful = sum(1 for r in results.values() if r.get("success", False))
        total_chunks = sum(r.get("total_chunks", 0) for r in results.values() if r.get("success", False))
        
        return {
            "processed_files": len(pdf_files),
            "successful_files": successful,
            "failed_files": len(pdf_files) - successful,
            "total_chunks_processed": total_chunks,
            "file_results": results
        }