"""
Simple test to get top 5 chunks from Farsi PDF for a specific question.
"""

import os
import sys

# Add parent directory to path to import packages
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from processors import PDFProcessor, PersianTextProcessor
from embeddings import SentenceTransformersEmbeddingProvider
from vectordb import InMemoryVectorStore


def search_pdf_content(question: str, pdf_path: str = None) -> list:
    """
    Search PDF content and return top 5 relevant chunks.
    
    Args:
        question: Question in Farsi
        pdf_path: Path to PDF file (optional)
        
    Returns:
        List of Farsi text chunks from the PDF
    """
    # Find PDF if not provided
    if not pdf_path:
        possible_paths = ["input.pdf", "Documents/input.pdf", "./input.pdf"]
        for path in possible_paths:
            if os.path.exists(path):
                pdf_path = path
                break
    
    if not pdf_path or not os.path.exists(pdf_path):
        raise FileNotFoundError("PDF file not found. Please ensure input.pdf exists.")
    
    print(f"📄 Processing PDF: {pdf_path}")
    
    # Initialize components
    text_processor = PersianTextProcessor()
    pdf_processor = PDFProcessor(text_processor)
    
    # Process PDF
    print("🔄 Extracting text from PDF...")
    chunks = pdf_processor.process_pdf(pdf_path)
    print(f"✅ Extracted {len(chunks)} chunks")
    
    # Initialize embedding and vector store
    embedding_provider = SentenceTransformersEmbeddingProvider("paraphrase-multilingual-MiniLM-L12-v2")
    vector_store = InMemoryVectorStore(embedding_model=embedding_provider)
    
    # Store chunks
    print("🔄 Storing chunks in vector database...")
    for chunk in chunks:
        embedding = embedding_provider.embed_texts([chunk.text])[0]
        vector_store.add_embeddings(
            embeddings=embedding,
            metadata={
                "text": chunk.text,
                "page_number": chunk.page_number,
                "chunk_id": chunk.chunk_id
            },
            document_id=chunk.chunk_id
        )
    print("✅ Chunks stored")
    
    # Search
    print(f"🔍 Searching for: '{question}'")
    question_embedding = embedding_provider.embed_texts([question])[0]
    results = vector_store.search(question_embedding, top_k=5)
    
    # Extract Farsi texts
    farsi_texts = []
    for result in results:
        text = result['metadata'].get('text', '')
        if text and any('\u0600' <= char <= '\u06FF' for char in text):
            farsi_texts.append(text)
    
    return farsi_texts


def main():
    """Main function to test PDF search."""
    questions = [
        "استاندارد نرم افزارهای حسابداری چیست؟",
        "سازمان امور مالیاتی چه وظایفی دارد؟",
        "مکانیزم مهر زمانی چگونه کار می کند؟"
    ]
    
    for question in questions:
        print(f"\n{'='*60}")
        print(f"🤔 QUESTION: {question}")
        print(f"{'='*60}")
        
        try:
            chunks = search_pdf_content(question)
            
            if chunks:
                print(f"✅ Found {len(chunks)} relevant chunks:")
                for i, chunk_text in enumerate(chunks, 1):
                    print(f"\n{i}. {chunk_text}")
            else:
                print("❌ No relevant chunks found")
                
        except Exception as e:
            print(f"❌ Error: {e}")


if __name__ == "__main__":
    main()