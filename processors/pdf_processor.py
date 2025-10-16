import os
import logging
import hashlib
import re
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from pathlib import Path

try:
    import PyPDF2
    PYPDF2_AVAILABLE = True
except ImportError:
    PYPDF2_AVAILABLE = False

try:
    import pdfplumber
    PDFPLUMBER_AVAILABLE = True
except ImportError:
    PDFPLUMBER_AVAILABLE = False

from .text_processor import TextProcessor, TextChunk, TextUnit

@dataclass
class PDFExtractionConfig:
    """Configuration for PDF extraction and processing"""
    prefer_pdfplumber: bool = True
    extract_tables: bool = False
    remove_headers_footers: bool = True
    header_footer_threshold: float = 0.1
    min_text_length: int = 10
    encoding: str = "utf-8"

@dataclass
class PDFExtractionResult:
    """Represents the result of PDF extraction and processing"""
    success: bool
    text_chunks: List[TextChunk]
    total_pages: int
    processed_pages: int
    metadata: Dict[str, Any]
    processing_stats: Dict[str, Any]
    error: Optional[str] = None

class PDFProcessor:
    """
    Advanced PDF processor for Farsi documents with intelligent text extraction.
    Supports structure-aware processing and comprehensive metadata preservation.
    """
    
    def __init__(self, 
                 text_processor: Optional[TextProcessor] = None,
                 config: Optional[PDFExtractionConfig] = None):
        """
        Initialize PDF processor.
        """
        self.text_processor = text_processor or TextProcessor()
        self.config = config or PDFExtractionConfig()
        
        if not PYPDF2_AVAILABLE and not PDFPLUMBER_AVAILABLE:
            logging.warning("No PDF processing libraries available. Install PyPDF2 or pdfplumber.")
        
        logging.info(f"PDFProcessor initialized with config: {self.config}")
    
    def extract_text_from_pdf(self, pdf_path: str) -> PDFExtractionResult:
        """Extract and process text from PDF file with comprehensive metadata."""
        if not os.path.exists(pdf_path):
            return PDFExtractionResult(
                success=False,
                text_chunks=[],
                total_pages=0,
                processed_pages=0,
                metadata={},
                processing_stats={},
                error=f"PDF file not found: {pdf_path}"
            )
        
        try:
            if self.config.prefer_pdfplumber and PDFPLUMBER_AVAILABLE:
                return self._extract_with_pdfplumber(pdf_path)
            elif PYPDF2_AVAILABLE:
                return self._extract_with_pypdf2(pdf_path)
            else:
                return PDFExtractionResult(
                    success=False,
                    text_chunks=[],
                    total_pages=0,
                    processed_pages=0,
                    metadata={},
                    processing_stats={},
                    error="No PDF processing library available"
                )
                
        except Exception as e:
            logging.error(f"PDF extraction failed: {e}")
            return PDFExtractionResult(
                success=False,
                text_chunks=[],
                total_pages=0,
                processed_pages=0,
                metadata={},
                processing_stats={},
                error=str(e)
            )
    
    def _extract_with_pdfplumber(self, pdf_path: str) -> PDFExtractionResult:
        """Extract text using pdfplumber with advanced features."""
        all_chunks = []
        total_pages = 0
        processed_pages = 0
        total_extracted_text = ""
        
        with pdfplumber.open(pdf_path) as pdf:
            total_pages = len(pdf.pages)
            pdf_metadata = self._get_comprehensive_pdf_metadata(pdf_path, pdf)
            
            for page_num, page in enumerate(pdf.pages, 1):
                try:
                    text = page.extract_text(
                        layout=self.config.extract_tables,
                        use_text_flow=True
                    )
                    
                    if text and len(text.strip()) >= self.config.min_text_length:
                        if self.config.remove_headers_footers:
                            text = self._remove_headers_footers(text, page)
                        
                        total_extracted_text += f"\n\n--- Page {page_num} ---\n{text}"
                        
                        source_metadata = {
                            **pdf_metadata,
                            "page_number": page_num,
                            "extraction_method": "pdfplumber",
                            "page_width": page.width,
                            "page_height": page.height,
                            "has_tables": len(page.find_tables()) > 0 if self.config.extract_tables else False
                        }
                        
                        chunks = self.text_processor.create_text_chunks(
                            text=text,
                            page_number=page_num,
                            source_metadata=source_metadata
                        )
                        all_chunks.extend(chunks)
                        processed_pages += 1
                        
                except Exception as e:
                    logging.warning(f"Failed to process page {page_num}: {e}")
                    continue
        
        processing_stats = self.text_processor.get_processing_stats(total_extracted_text)
        processing_stats.update({
            "total_pages": total_pages,
            "processed_pages": processed_pages,
            "success_rate": processed_pages / max(1, total_pages) * 100
        })
        
        return PDFExtractionResult(
            success=len(all_chunks) > 0,
            text_chunks=all_chunks,
            total_pages=total_pages,
            processed_pages=processed_pages,
            metadata=pdf_metadata,
            processing_stats=processing_stats
        )
    
    def _extract_with_pypdf2(self, pdf_path: str) -> PDFExtractionResult:
        """Extract text using PyPDF2 (fallback method)."""
        all_chunks = []
        total_extracted_text = ""
        
        with open(pdf_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            total_pages = len(pdf_reader.pages)
            pdf_metadata = self._get_comprehensive_pdf_metadata(pdf_path)
            processed_pages = 0
            
            for page_num in range(total_pages):
                try:
                    page = pdf_reader.pages[page_num]
                    text = page.extract_text()
                    
                    if text and len(text.strip()) >= self.config.min_text_length:
                        total_extracted_text += f"\n\n--- Page {page_num + 1} ---\n{text}"
                        
                        source_metadata = {
                            **pdf_metadata,
                            "page_number": page_num + 1,
                            "extraction_method": "pypdf2"
                        }
                        
                        chunks = self.text_processor.create_text_chunks(
                            text=text,
                            page_number=page_num + 1,
                            source_metadata=source_metadata
                        )
                        all_chunks.extend(chunks)
                        processed_pages += 1
                        
                except Exception as e:
                    logging.warning(f"Failed to process page {page_num + 1}: {e}")
                    continue
        
        processing_stats = self.text_processor.get_processing_stats(total_extracted_text)
        processing_stats.update({
            "total_pages": total_pages,
            "processed_pages": processed_pages,
            "success_rate": processed_pages / max(1, total_pages) * 100
        })
        
        return PDFExtractionResult(
            success=len(all_chunks) > 0,
            text_chunks=all_chunks,
            total_pages=total_pages,
            processed_pages=processed_pages,
            metadata=pdf_metadata,
            processing_stats=processing_stats
        )
    
    def _remove_headers_footers(self, text: str, page) -> str:
        """Attempt to remove headers and footers from page text."""
        lines = text.split('\n')
        if not lines or len(lines) < 3:
            return text
        
        cleaned_lines = []
        
        for i, line in enumerate(lines):
            line = line.strip()
            if not line:
                continue
            
            if (i == 0 or i == len(lines) - 1) and len(line) < 20:
                continue
            
            if re.match(r'^\d+$', line):
                continue
            
            cleaned_lines.append(line)
        
        return '\n'.join(cleaned_lines)
    
    def _get_comprehensive_pdf_metadata(self, pdf_path: str, pdf=None) -> Dict[str, Any]:
        """Extract comprehensive metadata from PDF file."""
        metadata = {
            "source_file": os.path.basename(pdf_path),
            "file_path": os.path.abspath(pdf_path),
            "file_size": os.path.getsize(pdf_path),
            "file_hash": self._get_file_hash(pdf_path),
            "file_extension": ".pdf",
            "processing_timestamp": str(os.path.getmtime(pdf_path))
        }
        
        try:
            if PDFPLUMBER_AVAILABLE and pdf:
                if hasattr(pdf, 'metadata') and pdf.metadata:
                    metadata.update({
                        "pdf_title": pdf.metadata.get('Title', ''),
                        "pdf_author": pdf.metadata.get('Author', ''),
                        "pdf_creator": pdf.metadata.get('Creator', ''),
                        "pdf_producer": pdf.metadata.get('Producer', ''),
                        "pdf_creation_date": str(pdf.metadata.get('CreationDate', '')),
                        "pdf_modification_date": str(pdf.metadata.get('ModDate', ''))
                    })
            elif PYPDF2_AVAILABLE:
                with open(pdf_path, 'rb') as file:
                    pdf_reader = PyPDF2.PdfReader(file)
                    if pdf_reader.metadata:
                        metadata.update({
                            "pdf_title": pdf_reader.metadata.get('/Title', ''),
                            "pdf_author": pdf_reader.metadata.get('/Author', ''),
                            "pdf_creator": pdf_reader.metadata.get('/Creator', ''),
                            "pdf_producer": pdf_reader.metadata.get('/Producer', ''),
                            "pdf_creation_date": str(pdf_reader.metadata.get('/CreationDate', ''))
                        })
        except Exception as e:
            logging.warning(f"Failed to extract PDF metadata: {e}")
        
        return metadata
    
    def _get_file_hash(self, file_path: str) -> str:
        """Generate MD5 hash of file for identification."""
        hash_md5 = hashlib.md5()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()
    
    def process_pdf_for_rag(self, pdf_path: str) -> List[Dict[str, Any]]:
        """Process PDF for RAG system ready format."""
        extraction_result = self.extract_text_from_pdf(pdf_path)
        
        if not extraction_result.success:
            logging.error(f"PDF processing failed: {extraction_result.error}")
            return []
        
        rag_documents = []
        for chunk in extraction_result.text_chunks:
            rag_doc = {
                "text": chunk.text,
                "metadata": {
                    **chunk.metadata,
                    "chunk_id": chunk.chunk_id,
                    "page_number": chunk.page_number,
                    "section_title": chunk.section_title,
                    "char_count": chunk.char_count,
                    "word_count": chunk.word_count,
                    "source_type": "pdf"
                },
                "document_id": f"{chunk.metadata.get('file_hash', 'unknown')}_{chunk.chunk_id}"
            }
            rag_documents.append(rag_doc)
        
        logging.info(f"Processed {len(rag_documents)} chunks from {extraction_result.processed_pages}/"
                    f"{extraction_result.total_pages} pages")
        
        return rag_documents
    
    def batch_process_pdfs(self, pdf_directory: str) -> Dict[str, List[Dict[str, Any]]]:
        """Process all PDFs in a directory."""
        pdf_dir = Path(pdf_directory)
        if not pdf_dir.exists():
            logging.error(f"PDF directory not found: {pdf_directory}")
            return {}
        
        results = {}
        pdf_files = list(pdf_dir.glob("*.pdf"))
        
        logging.info(f"Found {len(pdf_files)} PDF files to process")
        
        for pdf_file in pdf_files:
            try:
                rag_documents = self.process_pdf_for_rag(str(pdf_file))
                results[pdf_file.name] = rag_documents
                logging.info(f"Processed {pdf_file.name}: {len(rag_documents)} chunks")
            except Exception as e:
                logging.error(f"Failed to process {pdf_file.name}: {e}")
                results[pdf_file.name] = []
        
        return results