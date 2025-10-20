import pytesseract
from PIL import Image
import pdf2image
import re
from hazm import Normalizer
import arabic_reshaper
from bidi.algorithm import get_display

class FarsiPDFExtractor:
    def __init__(self):
        self.normalizer = Normalizer()
        
    def convert_numbers_to_farsi(self, text):
        """Convert English numbers to Farsi numbers"""
        english_numbers = '0123456789'
        farsi_numbers = '۰۱۲۳۴۵۶۷۸۹'
        translation_table = str.maketrans(english_numbers, farsi_numbers)
        return text.translate(translation_table)
    
    def fix_text_direction(self, text):
        """Fix RTL text direction and reshape Arabic/Farsi characters"""
        # Reshape Arabic/Farsi characters for proper rendering
        reshaped_text = arabic_reshaper.reshape(text)
        # Apply bidirectional algorithm for RTL
        fixed_text = get_display(reshaped_text)
        return fixed_text
    
    def clean_extracted_text(self, text):
        """Clean and normalize the extracted text"""
        # Normalize using Hazm
        normalized_text = self.normalizer.normalize(text)
        
        # Fix common OCR issues in Farsi
        corrections = {
            'همدقم': 'مقدمه',
            'ناروتکر': 'ترکتون',
            'ناریا': 'ایران',
            # Add more common OCR mistakes here
        }
        
        for wrong, correct in corrections.items():
            normalized_text = normalized_text.replace(wrong, correct)
        
        return normalized_text
    
    def extract_text_from_pdf(self, pdf_path, dpi=300):
        """
        Extract Farsi text from PDF using OCR
        
        Args:
            pdf_path (str): Path to the PDF file
            dpi (int): DPI for image conversion (higher = better quality)
        
        Returns:
            str: Extracted Farsi text with proper formatting
        """
        try:
            # Convert PDF to images
            print("Converting PDF to images...")
            images = pdf2image.convert_from_path(pdf_path, dpi=dpi)
            
            extracted_text = ""
            
            # Configure Tesseract for Farsi
            tesseract_config = r'--oem 3 --psm 6 -l fas+ara+eng'
            
            for i, image in enumerate(images):
                print(f"Processing page {i+1}/{len(images)}...")
                
                # Convert image to RGB if needed
                if image.mode != 'RGB':
                    image = image.convert('RGB')
                
                # Extract text using Tesseract with Farsi language
                page_text = pytesseract.image_to_string(
                    image, 
                    lang='fas+ara',
                    config=tesseract_config
                )
                
                # Clean and process the text
                cleaned_text = self.clean_extracted_text(page_text)
                converted_text = self.convert_numbers_to_farsi(cleaned_text)
                final_text = self.fix_text_direction(converted_text)
                
                extracted_text += f"--- Page {i+1} ---\n{final_text}\n\n"
            
            return extracted_text
            
        except Exception as e:
            print(f"Error extracting text: {str(e)}")
            return None

    def extract_with_preserved_structure(self, pdf_path):
        """
        Extract text while trying to preserve PDF structure
        """
        try:
            images = pdf2image.convert_from_path(pdf_path, dpi=300)
            
            all_text = []
            
            for i, image in enumerate(images):
                # Get detailed OCR data for better structure preservation
                ocr_data = pytesseract.image_to_data(
                    image, 
                    lang='fas+ara', 
                    output_type=pytesseract.Output.DICT
                )
                
                page_text = self.reconstruct_text_from_ocr_data(ocr_data)
                all_text.append(page_text)
            
            return "\n\n".join(all_text)
            
        except Exception as e:
            print(f"Error in structured extraction: {str(e)}")
            return None
    
    def reconstruct_text_from_ocr_data(self, ocr_data):
        """Reconstruct text with proper structure from OCR data"""
        n_boxes = len(ocr_data['text'])
        reconstructed_text = []
        current_paragraph = []
        previous_bottom = None
        
        for i in range(n_boxes):
            text = ocr_data['text'][i].strip()
            if int(ocr_data['conf'][i]) > 30 and text:  # Confidence threshold
                # Get position information
                top = ocr_data['top'][i]
                left = ocr_data['left'][i]
                
                # Clean and process text
                cleaned_text = self.clean_extracted_text(text)
                farsi_text = self.convert_numbers_to_farsi(cleaned_text)
                final_text = self.fix_text_direction(farsi_text)
                
                current_paragraph.append(final_text)
        
        # Join paragraphs
        if current_paragraph:
            paragraph_text = ' '.join(current_paragraph)
            reconstructed_text.append(paragraph_text)
        
        return '\n'.join(reconstructed_text)

# Usage example
def main():
    extractor = FarsiPDFExtractor()
    
    # Extract text from PDF
    pdf_path = "input.pdf"
    extracted_text = extractor.extract_text_from_pdf(pdf_path)
    
    if extracted_text:
        print("Successfully extracted text:")
        print(extracted_text)
        
        # Save to file
        with open("extracted_text.txt", "w", encoding="utf-8") as f:
            f.write(extracted_text)
        print("Text saved to 'extracted_text.txt'")
    else:
        print("Failed to extract text")

if __name__ == "__main__":
    main()