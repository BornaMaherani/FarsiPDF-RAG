

# import PyPDF2

# with open('input.pdf', 'rb') as file:
#     reader = PyPDF2.PdfReader(file)
#     text = ""
#     for page in reader.pages:
#         text += page.extract_text()
    
#     with open('normal-pypdf.txt', 'w', encoding='utf-8') as f:
#         f.write(text)
import PyPDF2
import re

def extract_text_with_structure(pdf_path, output_txt):
    """
    Extract text from PDF with preserved paragraphs, bullet points, and page separation
    """
    with open(pdf_path, 'rb') as file:
        reader = PyPDF2.PdfReader(file)
        all_text = []
        
        for page_num, page in enumerate(reader.pages, 1):
            # Extract raw text from page
            raw_text = page.extract_text()
            
            # Process the text to preserve structure
            processed_text = process_page_text(raw_text, page_num)
            all_text.append(processed_text)
        
        # Write to file
        with open(output_txt, 'w', encoding='utf-8') as f:
            f.write('\n'.join(all_text))

def process_page_text(raw_text, page_num):
    """
    Process raw text to preserve paragraphs and structure
    """
    # Add clear page separator
    processed = f"\n{'='*60}\n📄 Page {page_num}\n{'='*60}\n\n"
    
    # Split into lines and clean
    lines = raw_text.split('\n')
    cleaned_lines = []
    
    for line in lines:
        # Clean the line
        line = line.strip()
        if not line:
            continue
        
        # Detect bullet points (common Farsi/English bullets)
        bullet_patterns = ['•', '·', '▪', '➢', '–', '- ', '* ', '• ']
        is_bullet = any(line.startswith(pattern) for pattern in bullet_patterns)
        
        # Preserve bullet points
        if is_bullet:
            cleaned_lines.append(f"  • {line.lstrip(''.join(bullet_patterns)).strip()}")
        else:
            # Check if this looks like a paragraph start
            if (len(line) > 50 or  # Long line likely a paragraph
                line[0].isupper() or  # Starts with uppercase
                line.endswith(('.', ':', ';')) or  # Ends with sentence terminator
                not cleaned_lines or  # First line of page
                (cleaned_lines and len(cleaned_lines[-1]) > 60)):  # Previous line was long
                
                cleaned_lines.append(line)
            else:
                # Continue previous paragraph
                if cleaned_lines:
                    cleaned_lines[-1] += " " + line
                else:
                    cleaned_lines.append(line)
    
    # Join processed lines
    processed += '\n'.join(cleaned_lines)
    return processed

def extract_text_simple_alternative(pdf_path, output_txt):
    """
    Alternative simpler approach that might work better for some PDFs
    """
    with open(pdf_path, 'rb') as file:
        reader = PyPDF2.PdfReader(file)
        
        with open(output_txt, 'w', encoding='utf-8') as f:
            for page_num, page in enumerate(reader.pages, 1):
                # Page header
                f.write(f"\n{'='*50}\nPage {page_num}\n{'='*50}\n\n")
                
                text = page.extract_text()
                
                # Basic paragraph detection using multiple newlines
                paragraphs = re.split(r'\n\s*\n', text)
                
                for paragraph in paragraphs:
                    paragraph = paragraph.strip()
                    if paragraph:
                        # Clean up extra spaces but preserve line breaks within paragraphs
                        paragraph = re.sub(r' +', ' ', paragraph)
                        paragraph = re.sub(r'\n+', '\n', paragraph)
                        
                        # Add indentation for bullet-like lines
                        if any(bullet in paragraph for bullet in ['•', '·', '▪', '➢']):
                            paragraph = "  " + paragraph
                        
                        f.write(paragraph + '\n\n')

# Usage examples
if __name__ == "__main__":
    pdf_file = "your_persian_file.pdf"
    output_file = "extracted_text_structured.txt"
    
    # Try the enhanced version first
    extract_text_with_structure(pdf_file, output_file)
    print(f"Text extracted with structure to: {output_file}")
    
    # If not satisfied, try the alternative
    # extract_text_simple_alternative(pdf_file, "extracted_text_alternative.txt")