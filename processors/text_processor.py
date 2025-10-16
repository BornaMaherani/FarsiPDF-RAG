import re
import logging
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass
from enum import Enum

try:
    from hazm import Normalizer, sent_tokenize, word_tokenize
    HAZM_AVAILABLE = True
except ImportError:
    HAZM_AVAILABLE = False
    logging.warning("Hazm not installed. Farsi text processing will be limited.")

class TextUnit(Enum):
    """Types of text units for chunking"""
    CHARACTER = "character"
    SENTENCE = "sentence"
    PARAGRAPH = "paragraph"
    SECTION = "section"

@dataclass
class TextChunk:
    """Represents a processed text chunk with metadata"""
    text: str
    chunk_id: str
    page_number: int
    section_title: Optional[str]
    char_count: int
    word_count: int
    metadata: Dict[str, Any]

class FarsiNormalizer:
    """
    Comprehensive Farsi text normalizer with configurable rules.
    Handles character normalization, digit conversion, and text cleaning.
    """
    
    def __init__(self, 
                 normalize_digits: bool = True,
                 normalize_characters: bool = True,
                 remove_diacritics: bool = True,
                 fix_ocr_errors: bool = True,
                 remove_line_breaks: bool = True):
        """
        Initialize Farsi normalizer with configurable rules.
        """
        self.normalize_digits = normalize_digits
        self.normalize_characters = normalize_characters
        self.remove_diacritics = remove_diacritics
        self.fix_ocr_errors = fix_ocr_errors
        self.remove_line_breaks = remove_line_breaks
        
        if HAZM_AVAILABLE:
            self.hazm_normalizer = Normalizer()
        
        # Character normalization mappings
        self.char_replacements = {
            'ي': 'ی', 'ك': 'ک', 'ۂ': 'ه', 'ة': 'ه', 'ؤ': 'و', 
            'إ': 'ا', 'أ': 'ا', 'ٱ': 'ا', 'ٳ': 'ا'
        }
        
        # Digit normalization (Arabic-Indic to Western)
        self.digit_replacements = {
            '٠': '0', '١': '1', '٢': '2', '٣': '3', '٤': '4',
            '٥': '5', '٦': '6', '٧': '7', '٨': '8', '٩': '9'
        }
        
        # Common OCR error corrections
        self.ocr_corrections = {
            'ـ': '-', '٬': ',', '؛': ';', '؟': '?', '٪': '%'
        }
        
        # Diacritics to remove
        self.diacritics = ['َ', 'ُ', 'ِ', 'ّ', 'ْ', 'ً', 'ٌ', 'ٍ', 'ٰ', '۟', '۠', 'ۢ', 'ۣ', 'ۥ', 'ۦ', 'ۧ', 'ۨ']
    
    def normalize(self, text: str) -> str:
        """Apply comprehensive Farsi normalization to text."""
        if not text or not isinstance(text, str):
            return ""
        
        # Step 1: Basic cleaning
        text = self._basic_cleaning(text)
        
        # Step 2: Remove line breaks and join hyphenated words
        if self.remove_line_breaks:
            text = self._fix_line_breaks(text)
        
        # Step 3: Apply Hazm normalization if available
        if HAZM_AVAILABLE:
            text = self._hazm_normalization(text)
        
        # Step 4: Character normalization
        if self.normalize_characters:
            text = self._character_normalization(text)
        
        # Step 5: Digit normalization
        if self.normalize_digits:
            text = self._digit_normalization(text)
        
        # Step 6: Remove diacritics
        if self.remove_diacritics:
            text = self._remove_diacritics(text)
        
        # Step 7: Fix OCR errors
        if self.fix_ocr_errors:
            text = self._fix_ocr_errors(text)
        
        # Step 8: Final cleaning
        text = self._final_cleaning(text)
        
        return text
    
    def _basic_cleaning(self, text: str) -> str:
        """Apply basic text cleaning"""
        text = text.strip()
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'\n+', '\n', text)
        return text
    
    def _fix_line_breaks(self, text: str) -> str:
        """Fix hyphenated line breaks and join broken words"""
        text = re.sub(r'(\S)-\s*\n\s*', r'\1', text)
        text = re.sub(r'\s*-\s*', ' ', text)
        
        lines = text.split('\n')
        joined_lines = []
        
        for i, line in enumerate(lines):
            line = line.strip()
            if not line:
                continue
                
            if (i < len(lines) - 1 and 
                not re.search(r'[.!?؟]\s*$', line) and
                lines[i + 1].strip()):
                line = line + ' ' + lines[i + 1].strip()
                lines[i + 1] = ""
            
            joined_lines.append(line)
        
        return '\n'.join(joined_lines)
    
    def _hazm_normalization(self, text: str) -> str:
        """Apply Hazm normalization"""
        try:
            return self.hazm_normalizer.normalize(text)
        except Exception as e:
            logging.warning(f"Hazm normalization failed: {e}")
            return text
    
    def _character_normalization(self, text: str) -> str:
        """Normalize Farsi/Arabic character variants"""
        for old, new in self.char_replacements.items():
            text = text.replace(old, new)
        return text
    
    def _digit_normalization(self, text: str) -> str:
        """Convert Arabic-Indic digits to Western digits"""
        for old, new in self.digit_replacements.items():
            text = text.replace(old, new)
        return text
    
    def _remove_diacritics(self, text: str) -> str:
        """Remove Farsi diacritical marks"""
        for diacritic in self.diacritics:
            text = text.replace(diacritic, '')
        return text
    
    def _fix_ocr_errors(self, text: str) -> str:
        """Fix common OCR errors"""
        for old, new in self.ocr_corrections.items():
            text = text.replace(old, new)
        return text
    
    def _final_cleaning(self, text: str) -> str:
        """Apply final cleaning steps"""
        text = re.sub(r'\s+([.,!?؛:])', r'\1', text)
        text = re.sub(r'([.,!?؛:])\s+', r'\1 ', text)
        text = re.sub(r'([.!?؟])([^\s])', r'\1 \2', text)
        return text.strip()

class TextProcessor:
    """
    Advanced Persian text processor with structure-aware chunking.
    Handles Farsi text preprocessing and intelligent chunking for RAG systems.
    """
    
    def __init__(self, 
                 max_chunk_size: int = 500,
                 chunk_overlap: int = 50,
                 chunk_by: TextUnit = TextUnit.SENTENCE,
                 normalizer_config: Optional[Dict[str, Any]] = None):
        """
        Initialize the text processor.
        """
        self.max_chunk_size = max_chunk_size
        self.chunk_overlap = chunk_overlap
        self.chunk_by = chunk_by
        
        normalizer_config = normalizer_config or {}
        self.normalizer = FarsiNormalizer(**normalizer_config)
        
        logging.info(f"TextProcessor initialized: chunk_by={chunk_by}, max_size={max_chunk_size}")
    
    def normalize_persian_text(self, text: str) -> str:
        """Normalize Persian text using comprehensive normalizer."""
        return self.normalizer.normalize(text)
    
    def split_paragraphs(self, text: str) -> List[str]:
        """Split text into paragraphs using multiple strategies."""
        if not text:
            return []
        
        normalized_text = self.normalize_persian_text(text)
        paragraphs = re.split(r'\n\s*\n', normalized_text)
        paragraphs = [p.strip() for p in paragraphs if p.strip()]
        
        return paragraphs
    
    def split_sentences(self, text: str) -> List[str]:
        """Split text into sentences using Hazm or fallback methods."""
        if not text:
            return []
        
        normalized_text = self.normalize_persian_text(text)
        
        if HAZM_AVAILABLE:
            try:
                return sent_tokenize(normalized_text)
            except Exception as e:
                logging.warning(f"Hazm sentence tokenization failed: {e}")
        
        return self._fallback_sentence_split(normalized_text)
    
    def _fallback_sentence_split(self, text: str) -> List[str]:
        """Fallback sentence splitting for Farsi text."""
        sentence_endings = ['.', '!', '؟', '?', '۔', ';', '؛']
        
        sentences = []
        current_sentence = ""
        
        for char in text:
            current_sentence += char
            if char in sentence_endings:
                if self._is_sentence_end(current_sentence, char):
                    sentences.append(current_sentence.strip())
                    current_sentence = ""
        
        if current_sentence.strip():
            sentences.append(current_sentence.strip())
        
        return [s for s in sentences if s]
    
    def _is_sentence_end(self, text: str, ending_char: str) -> bool:
        """Determine if a character is really a sentence end."""
        farsi_abbreviations = {
            'دكتر', 'دکتر', 'دك', 'دک', 'پروفسور', 'دکترا', 'دکتری',
            'كارشناسي', 'کارشناسی', 'ارشد', 'دكتري', 'دکتری'
        }
        
        if ending_char != '.':
            return True
        
        words = text.split()
        if words:
            last_word = words[-1].rstrip('.')
            if last_word.lower() in farsi_abbreviations:
                return False
        
        return True
    
    def detect_sections(self, text: str) -> List[Tuple[str, str]]:
        """Detect sections in text based on common patterns."""
        if not text:
            return []
        
        section_patterns = [
            r'^(?:فصل|بخش)\s*[\d:]+\s*[-:]?\s*(.+)$',
            r'^(\d+\.\d*\.?\s*.+)$',
            r'^([^\n]{2,50}):$',
        ]
        
        lines = text.split('\n')
        sections = []
        current_section = []
        current_title = "بدون عنوان"
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            is_section_header = False
            for pattern in section_patterns:
                match = re.match(pattern, line, re.IGNORECASE)
                if match:
                    if current_section:
                        sections.append((current_title, '\n'.join(current_section)))
                    
                    current_title = match.group(1).strip()
                    current_section = []
                    is_section_header = True
                    break
            
            if not is_section_header:
                current_section.append(line)
        
        if current_section:
            sections.append((current_title, '\n'.join(current_section)))
        
        return sections
    
    def create_text_chunks(self, text: str, page_number: int = 1, 
                          source_metadata: Dict[str, Any] = None) -> List[TextChunk]:
        """Create intelligent text chunks based on document structure."""
        if not text:
            return []
        
        normalized_text = self.normalize_persian_text(text)
        source_metadata = source_metadata or {}
        
        if self.chunk_by == TextUnit.PARAGRAPH:
            return self._chunk_by_paragraphs(normalized_text, page_number, source_metadata)
        elif self.chunk_by == TextUnit.SECTION:
            return self._chunk_by_sections(normalized_text, page_number, source_metadata)
        elif self.chunk_by == TextUnit.SENTENCE:
            return self._chunk_by_sentences(normalized_text, page_number, source_metadata)
        else:
            return self._chunk_by_characters(normalized_text, page_number, source_metadata)
    
    def _chunk_by_paragraphs(self, text: str, page_number: int, 
                           source_metadata: Dict[str, Any]) -> List[TextChunk]:
        """Chunk text by paragraphs with intelligent splitting"""
        paragraphs = self.split_paragraphs(text)
        chunks = []
        chunk_id = 0
        
        for paragraph in paragraphs:
            if len(paragraph) <= self.max_chunk_size:
                words = self.tokenize_words(paragraph)
                chunk = TextChunk(
                    text=paragraph,
                    chunk_id=f"page_{page_number}_chunk_{chunk_id}",
                    page_number=page_number,
                    section_title=None,
                    char_count=len(paragraph),
                    word_count=len(words),
                    metadata=source_metadata.copy()
                )
                chunks.append(chunk)
                chunk_id += 1
            else:
                sentence_chunks = self._chunk_by_sentences(paragraph, page_number, source_metadata)
                for sc in sentence_chunks:
                    sc.chunk_id = f"page_{page_number}_chunk_{chunk_id}"
                    chunk_id += 1
                chunks.extend(sentence_chunks)
        
        return chunks
    
    def _chunk_by_sections(self, text: str, page_number: int, 
                          source_metadata: Dict[str, Any]) -> List[TextChunk]:
        """Chunk text by detected sections"""
        sections = self.detect_sections(text)
        chunks = []
        chunk_id = 0
        
        for section_title, section_content in sections:
            section_metadata = source_metadata.copy()
            section_metadata["section_title"] = section_title
            
            section_chunks = self._chunk_by_paragraphs(section_content, page_number, section_metadata)
            
            for chunk in section_chunks:
                chunk.chunk_id = f"page_{page_number}_chunk_{chunk_id}"
                chunk.section_title = section_title
                chunk_id += 1
            
            chunks.extend(section_chunks)
        
        return chunks
    
    def _chunk_by_sentences(self, text: str, page_number: int, 
                           source_metadata: Dict[str, Any]) -> List[TextChunk]:
        """Chunk text by sentences with overlap"""
        sentences = self.split_sentences(text)
        chunks = []
        current_chunk = ""
        chunk_id = 0
        
        for sentence in sentences:
            if len(current_chunk) + len(sentence) <= self.max_chunk_size:
                current_chunk += " " + sentence if current_chunk else sentence
            else:
                if current_chunk:
                    words = self.tokenize_words(current_chunk)
                    chunk = TextChunk(
                        text=current_chunk.strip(),
                        chunk_id=f"page_{page_number}_chunk_{chunk_id}",
                        page_number=page_number,
                        section_title=None,
                        char_count=len(current_chunk),
                        word_count=len(words),
                        metadata=source_metadata.copy()
                    )
                    chunks.append(chunk)
                    chunk_id += 1
                
                current_chunk = sentence
        
        if current_chunk:
            words = self.tokenize_words(current_chunk)
            chunk = TextChunk(
                text=current_chunk.strip(),
                chunk_id=f"page_{page_number}_chunk_{chunk_id}",
                page_number=page_number,
                section_title=None,
                char_count=len(current_chunk),
                word_count=len(words),
                metadata=source_metadata.copy()
            )
            chunks.append(chunk)
        
        return chunks
    
    def _chunk_by_characters(self, text: str, page_number: int, 
                            source_metadata: Dict[str, Any]) -> List[TextChunk]:
        """Fallback: chunk by fixed character size"""
        chunks = []
        start = 0
        chunk_id = 0
        
        while start < len(text):
            end = start + self.max_chunk_size
            if end > len(text):
                end = len(text)
            
            chunk_text = text[start:end]
            words = self.tokenize_words(chunk_text)
            
            chunk = TextChunk(
                text=chunk_text,
                chunk_id=f"page_{page_number}_chunk_{chunk_id}",
                page_number=page_number,
                section_title=None,
                char_count=len(chunk_text),
                word_count=len(words),
                metadata=source_metadata.copy()
            )
            chunks.append(chunk)
            
            start = end - self.chunk_overlap
            chunk_id += 1
        
        return chunks
    
    def tokenize_words(self, text: str) -> List[str]:
        """Tokenize text into words using Hazm or fallback methods."""
        if not text:
            return []
        
        normalized_text = self.normalize_persian_text(text)
        
        if HAZM_AVAILABLE:
            try:
                return word_tokenize(normalized_text)
            except Exception as e:
                logging.warning(f"Hazm word tokenization failed: {e}")
        
        return normalized_text.split()
    
    def get_processing_stats(self, text: str) -> Dict[str, Any]:
        """Get comprehensive statistics about text processing."""
        normalized = self.normalize_persian_text(text)
        sentences = self.split_sentences(text)
        words = self.tokenize_words(text)
        paragraphs = self.split_paragraphs(text)
        sections = self.detect_sections(text)
        chunks = self.create_text_chunks(text)
        
        return {
            "original_length": len(text),
            "normalized_length": len(normalized),
            "sentence_count": len(sentences),
            "word_count": len(words),
            "paragraph_count": len(paragraphs),
            "section_count": len(sections),
            "chunk_count": len(chunks),
            "average_sentence_length": len(normalized) / max(1, len(sentences)),
            "average_words_per_sentence": len(words) / max(1, len(sentences)),
            "chunking_method": self.chunk_by.value,
            "hazm_available": HAZM_AVAILABLE
        }