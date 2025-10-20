"""
Persian text processor using Hazm for normalization, tokenization, and sentence splitting.
"""

import re
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

try:
    from hazm import Normalizer, sent_tokenize, word_tokenize
    HAZM_AVAILABLE = True
except ImportError:
    HAZM_AVAILABLE = False

@dataclass
class ProcessedSentence:
    """Represents a processed sentence with metadata."""
    text: str
    original_text: str
    sentence_index: int
    token_count: int
    has_bullet: bool
    bullet_level: int  # 0: no bullet, 1: main bullet (•), 2: sub-bullet (o)
    is_paragraph_start: bool

class PersianTextProcessor:
    """
    Advanced Persian text processor using Hazm for Farsi text normalization and sentence splitting.
    """
    
    def __init__(self, 
                 normalize_text: bool = True,
                 split_sentences: bool = True,
                 remove_extra_spaces: bool = True):
        """
        Initialize Persian text processor.
        
        Args:
            normalize_text: Whether to normalize Persian text
            split_sentences: Whether to split text into sentences
            remove_extra_spaces: Whether to remove extra whitespace
        """
        if not HAZM_AVAILABLE:
            raise ImportError(
                "Hazm is not installed. Install it with: pip install hazm"
            )
        
        self.normalizer = Normalizer()
        self.normalize_text = normalize_text
        self.split_sentences = split_sentences
        self.remove_extra_spaces = remove_extra_spaces
        
        # Bullet point patterns - expanded list
        self.main_bullet_patterns = ['•', '·', '▪', '➢', '–', '*', '‌•', '‌·']  # Added zero-width variants
        self.sub_bullet_patterns = ['o', '◦', '○', '◯', '⭘', '‌o', '‌◦']
        
    def normalize_persian_text(self, text: str) -> str:
        """
        Normalize Persian text using Hazm and custom rules.
        
        Args:
            text: Input Persian text
            
        Returns:
            Normalized Persian text
        """
        if not text.strip():
            return text
            
        # Apply Hazm normalization first (this handles zero-width spaces properly)
        normalized = self.normalizer.normalize(text)
        
        # Additional Farsi-specific normalization
        replacements = [
            ('ي', 'ی'),  # Normalize Farsi yeh
            ('ك', 'ک'),  # Normalize Farsi kaf
            ('ٰ', ''),   # Remove some diacritics
            ('ّ', ''),   # Remove shadda
            # Don't replace zero-width non-joiner - Hazm handles this properly
            ('\u200d', ''),   # Remove zero-width joiner
        ]
        
        for old, new in replacements:
            normalized = normalized.replace(old, new)
        
        # Remove extra spaces if requested (but preserve single spaces)
        if self.remove_extra_spaces:
            normalized = re.sub(r'\s+', ' ', normalized).strip()
            
        return normalized
    
    def detect_bullet_level(self, text: str) -> tuple[bool, int]:
        """
        Detect if text starts with a bullet and determine its level.
        
        Args:
            text: Input text
            
        Returns:
            Tuple of (has_bullet, bullet_level)
        """
        text = text.strip()
        if not text:
            return False, 0
        
        # Check for main bullets (including zero-width variants)
        for bullet in self.main_bullet_patterns:
            if text.startswith(bullet):
                return True, 1
            # Also check with space after bullet
            if text.startswith(bullet + ' '):
                return True, 1
                
        # Check for sub-bullets (including zero-width variants)
        for bullet in self.sub_bullet_patterns:
            if text.startswith(bullet):
                return True, 2
            # Also check with space after bullet
            if text.startswith(bullet + ' '):
                return True, 2
                
        return False, 0
    
    def split_into_sentences(self, text: str) -> List[ProcessedSentence]:
        """
        Split text into sentences using Hazm's sentence tokenizer.
        
        Args:
            text: Input text to split
            
        Returns:
            List of processed sentences with metadata
        """
        if not text.strip():
            return []
        
        # Normalize text if enabled
        if self.normalize_text:
            text = self.normalize_persian_text(text)
        
        # Use Hazm for sentence tokenization
        raw_sentences = sent_tokenize(text)
        
        processed_sentences = []
        
        for i, raw_sentence in enumerate(raw_sentences):
            if not raw_sentence.strip():
                continue
            
            # Clean the sentence text
            sentence_text = raw_sentence.strip()
            
            # Detect bullet points on the cleaned sentence
            has_bullet, bullet_level = self.detect_bullet_level(sentence_text)
            
            # If no bullet detected but this is the first sentence after a bullet line,
            # check if it should inherit the bullet context
            if not has_bullet and i > 0:
                prev_sentence = processed_sentences[-1]
                if prev_sentence.has_bullet and len(sentence_text) < 100:
                    # This might be a continuation of previous bullet point
                    has_bullet = True
                    bullet_level = prev_sentence.bullet_level
            
            # Tokenize to get word count
            tokens = word_tokenize(sentence_text)
            
            processed_sentence = ProcessedSentence(
                text=sentence_text,
                original_text=raw_sentence,
                sentence_index=i,
                token_count=len(tokens),
                has_bullet=has_bullet,
                bullet_level=bullet_level,
                is_paragraph_start=(i == 0 or raw_sentences[i-1].endswith(('\n', '\n\n')))
            )
            
            processed_sentences.append(processed_sentence)
        
        return processed_sentences
    
    def process_text(self, text: str) -> List[ProcessedSentence]:
        """
        Main method to process text - normalizes and splits into sentences.
        
        Args:
            text: Input text to process
            
        Returns:
            List of processed sentences with metadata
        """
        return self.split_into_sentences(text)
    
    def get_processing_stats(self, sentences: List[ProcessedSentence]) -> Dict[str, Any]:
        """
        Get statistics about processed sentences.
        
        Args:
            sentences: List of processed sentences
            
        Returns:
            Dictionary with processing statistics
        """
        if not sentences:
            return {
                "total_sentences": 0,
                "total_tokens": 0,
                "main_bullets": 0,
                "sub_bullets": 0,
                "paragraph_starts": 0,
                "average_sentence_length": 0
            }
        
        total_tokens = sum(s.token_count for s in sentences)
        main_bullets = sum(1 for s in sentences if s.bullet_level == 1)
        sub_bullets = sum(1 for s in sentences if s.bullet_level == 2)
        paragraph_starts = sum(1 for s in sentences if s.is_paragraph_start)
        
        return {
            "total_sentences": len(sentences),
            "total_tokens": total_tokens,
            "main_bullets": main_bullets,
            "sub_bullets": sub_bullets,
            "paragraph_starts": paragraph_starts,
            "average_sentence_length": total_tokens / len(sentences)
        }