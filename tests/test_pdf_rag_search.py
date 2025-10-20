"""
Test RAG search on actual Farsi PDF content - returns top 5 chunks from the PDF only.
No sample data, only real PDF extraction.
"""

import os
import sys
from typing import List, Dict, Any

# Add parent directory to path to import packages
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from processors import PDFProcessor, PersianTextProcessor
from embeddings import SentenceTransformersEmbeddingProvider
from vectordb import InMemoryVectorStore


class PDFRAGSearch:
    """
    RAG search system that processes actual Farsi PDF and returns real chunks from the document.
    """
    
    def __init__(self, pdf_path: str = None):
        """
        Initialize the RAG search system with actual PDF.
        
        Args:
            pdf_path: Path to the Farsi PDF file. If None, tries default locations.
        """
        self.pdf_path = pdf_path or self._find_pdf()
        if not self.pdf_path:
            raise FileNotFoundError("PDF file not found. Please provide a valid PDF path.")
        
        print(f"📄 Using PDF: {self.pdf_path}")
        
        # Initialize processors
        self.text_processor = PersianTextProcessor()
        self.pdf_processor = PDFProcessor(self.text_processor)
        
        # Initialize embedding provider
        try:
            self.embedding_provider = SentenceTransformersEmbeddingProvider(
                "paraphrase-multilingual-MiniLM-L12-v2"
            )
        except Exception as e:
            raise RuntimeError(f"Failed to initialize embedding provider: {e}")
        
        # Initialize vector store
        self.vector_store = InMemoryVectorStore(embedding_model=self.embedding_provider)
        
        # Process PDF and store chunks
        self.pdf_chunks = None
        self._process_and_store_pdf()
    
    def _find_pdf(self) -> str:
        """Find PDF in common locations."""
        possible_paths = [
            "input.pdf",
            "Documents/input.pdf",
            "./input.pdf",
            "../input.pdf"
        ]
        
        for path in possible_paths:
            if os.path.exists(path):
                return path
        return None
    
    def _process_and_store_pdf(self):
        """Process the PDF and store chunks in vector database."""
        print("🔄 Processing PDF and extracting chunks...")
        
        # Process PDF to get chunks
        self.pdf_chunks = self.pdf_processor.process_pdf(self.pdf_path)
        print(f"✅ Extracted {len(self.pdf_chunks)} chunks from PDF")
        
        # Store chunks in vector store
        stored_count = 0
        for chunk in self.pdf_chunks:
            try:
                embedding = self.embedding_provider.embed_texts([chunk.text])[0]
                self.vector_store.add_embeddings(
                    embeddings=embedding,
                    metadata={
                        "text": chunk.text,
                        "page_number": chunk.page_number,
                        "chunk_id": chunk.chunk_id,
                        "source_file": os.path.basename(self.pdf_path),
                        "has_bullet": chunk.metadata.get("has_bullet", False),
                        "bullet_level": chunk.metadata.get("bullet_level", 0)
                    },
                    document_id=chunk.chunk_id
                )
                stored_count += 1
            except Exception as e:
                print(f"⚠️ Failed to store chunk {chunk.chunk_id}: {e}")
                continue
        
        print(f"✅ Stored {stored_count} chunks in vector database")
    
    def search_pdf(self, question: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Search the PDF content for relevant chunks.
        
        Args:
            question: Question in Farsi
            top_k: Number of top results to return
            
        Returns:
            List of search results with metadata
        """
        if not question or not question.strip():
            return []
        
        print(f"🔍 Searching for: '{question}'")
        
        # Generate embedding for the question
        question_embedding = self.embedding_provider.embed_texts([question])[0]
        
        # Perform similarity search
        results = self.vector_store.search(question_embedding, top_k=top_k)
        
        return results
    
    def get_farsi_texts_from_results(self, results: List[Dict[str, Any]]) -> List[str]:
        """
        Extract Farsi text from search results.
        
        Args:
            results: List of search results
            
        Returns:
            List of Farsi text content from the results
        """
        farsi_texts = []
        for result in results:
            metadata = result.get('metadata', {})
            text = metadata.get('text', '')
            if text and any('\u0600' <= char <= '\u06FF' for char in text):
                farsi_texts.append(text)
        return farsi_texts
    
    def print_search_results(self, question: str, results: List[Dict[str, Any]]):
        """Print formatted search results."""
        print(f"\n🎯 Query: '{question}'")
        print("=" * 80)
        
        farsi_texts = self.get_farsi_texts_from_results(results)
        
        print(f"📊 Found {len(results)} relevant chunks:")
        print("-" * 80)
        
        for i, (result, text) in enumerate(zip(results, farsi_texts), 1):
            score = result.get('score', 0)
            metadata = result.get('metadata', {})
            
            print(f"\n#{i} | Score: {score:.3f} | Page: {metadata.get('page_number', 'N/A')}")
            print(f"📝 {text}")
            print(f"🆔 {metadata.get('chunk_id', 'Unknown')}")
        
        print("=" * 80)
        
        return farsi_texts


def test_specific_queries():
    """Test specific queries on the actual PDF content."""
    print("🚀 PDF RAG Search Test - Real PDF Content Only")
    print("=" * 60)
    
    try:
        # Initialize RAG system with actual PDF
        rag_system = PDFRAGSearch()
        
        # Test queries
        test_queries = [
            "استاندارد نرم افزارهای حسابداری چیست؟",
            "سازمان امور مالیاتی چه وظایفی دارد؟",
            "مکانیزم مهر زمانی چگونه کار می کند؟",
            "گزارش های دوره ای چه اطلاعاتی باید داشته باشند؟",
            "ثبت اسناد حسابداری چه اصولی دارد؟",
            "مدیریت موجودی کالا چگونه انجام می شود؟",
            "اسناد و مدارک مثبته چیست؟",
            "فرایند رسیدگی سازمان امور مالیاتی چگونه است؟"
        ]
        
        all_results = {}
        
        for query in test_queries:
            print(f"\n{'='*50}")
            print(f"🧪 Testing Query: {query}")
            print(f"{'='*50}")
            
            # Search for relevant chunks
            results = rag_system.search_pdf(query, top_k=5)
            
            if results:
                farsi_texts = rag_system.print_search_results(query, results)
                all_results[query] = {
                    'results': results,
                    'farsi_texts': farsi_texts
                }
            else:
                print("❌ No results found for this query")
                all_results[query] = {'results': [], 'farsi_texts': []}
        
        return all_results
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return {}


def interactive_search():
    """Interactive mode for asking questions and getting results from PDF."""
    print("🚀 Interactive PDF RAG Search")
    print("=" * 50)
    print("This system searches through your Farsi PDF document.")
    print("Type your question in Farsi and get the top 5 relevant chunks.")
    print("Type 'exit' to quit.\n")
    
    try:
        rag_system = PDFRAGSearch()
        print(f"✅ System ready! Loaded {len(rag_system.pdf_chunks)} chunks from PDF\n")
        
        while True:
            question = input("🤔 Ask a question (Farsi): ").strip()
            
            if question.lower() in ['exit', 'quit', 'خروج']:
                print("👋 Goodbye!")
                break
            
            if not question:
                print("⚠️ Please enter a question.")
                continue
            
            # Search for relevant chunks
            results = rag_system.search_pdf(question, top_k=5)
            
            if results:
                rag_system.print_search_results(question, results)
            else:
                print("❌ No relevant chunks found for this question.")
            
            print()  # Empty line for readability
    
    except Exception as e:
        print(f"❌ Error initializing system: {e}")


def comprehensive_pdf_analysis():
    """Comprehensive analysis of PDF content with various query types."""
    print("📊 Comprehensive PDF Content Analysis")
    print("=" * 60)
    
    try:
        rag_system = PDFRAGSearch()
        
        # Different types of queries to test understanding
        query_categories = {
            "تعاریف و مفاهیم پایه": [
                "استاندارد نرم افزار حسابداری چیست؟",
                "اسناد مثبته چه هستند؟",
                "مهر زمانی چیست؟"
            ],
            "فرایندها و روش‌ها": [
                "ثبت اسناد حسابداری چگونه انجام می شود؟",
                "فرایند رسیدگی سازمان امور مالیاتی چیست؟",
                "گزارش دهی دوره ای چگونه است؟"
            ],
            "مسئولیت‌ها و وظایف": [
                "وظایف سازمان امور مالیاتی چیست؟",
                "تکالیف مؤدیان چیست؟",
                "مسئولیت ارائه دهندگان خدمات ابری چیست؟"
            ],
            "الزامات و نیازمندی‌ها": [
                "نیازمندی های نرم افزارهای حسابداری چیست؟",
                "چه قابلیت هایی در نرم افزار حسابداری باید باشد؟",
                "مدیریت موجودی کالا چه الزاماتی دارد؟"
            ]
        }
        
        analysis_results = {}
        
        for category, queries in query_categories.items():
            print(f"\n📁 {category}")
            print("-" * 40)
            
            category_results = {}
            
            for query in queries:
                print(f"\n🔍 Query: {query}")
                results = rag_system.search_pdf(query, top_k=3)
                
                if results:
                    farsi_texts = rag_system.get_farsi_texts_from_results(results)
                    category_results[query] = farsi_texts
                    
                    print(f"✅ Found {len(results)} relevant chunks")
                    for i, text in enumerate(farsi_texts, 1):
                        print(f"  {i}. {text[:100]}..." if len(text) > 100 else f"  {i}. {text}")
                else:
                    print("❌ No results found")
                    category_results[query] = []
            
            analysis_results[category] = category_results
        
        return analysis_results
        
    except Exception as e:
        print(f"❌ Error in comprehensive analysis: {e}")
        return {}


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Search Farsi PDF content using RAG")
    parser.add_argument("--mode", choices=["test", "interactive", "analysis"], 
                       default="test", help="Operation mode")
    parser.add_argument("--pdf", help="Path to PDF file")
    
    args = parser.parse_args()
    
    if args.mode == "test":
        print("🧪 Running specific query tests...")
        results = test_specific_queries()
        
        # Print summary
        if results:
            print(f"\n📋 TEST SUMMARY:")
            print("=" * 60)
            total_queries = len(results)
            successful_queries = sum(1 for r in results.values() if r['results'])
            
            print(f"Total queries: {total_queries}")
            print(f"Successful searches: {successful_queries}")
            print(f"Success rate: {(successful_queries/total_queries)*100:.1f}%")
            
            # Show sample of retrieved content
            print(f"\n📝 SAMPLE RETRIEVED CONTENT:")
            for query, data in list(results.items())[:3]:  # Show first 3 queries
                if data['farsi_texts']:
                    print(f"\n🔍 '{query}':")
                    for i, text in enumerate(data['farsi_texts'][:2], 1):  # Show first 2 chunks
                        print(f"  {i}. {text}")
    
    elif args.mode == "interactive":
        interactive_search()
    
    elif args.mode == "analysis":
        print("📊 Running comprehensive analysis...")
        analysis = comprehensive_pdf_analysis()
        
        if analysis:
            print(f"\n🎯 ANALYSIS COMPLETE")
            print("=" * 60)
            for category, queries in analysis.items():
                total_chunks = sum(len(texts) for texts in queries.values())
                print(f"{category}: {total_chunks} chunks retrieved")