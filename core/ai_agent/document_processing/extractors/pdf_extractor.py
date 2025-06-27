"""
PDF Document Extractor for JAILA AI-Agent
Extracts text from PDF documents for legal case analysis
"""

import os
from typing import Dict, List, Optional
import logging

# PDF processing
try:
    import PyPDF2
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False
    print("⚠️ PyPDF2 not installed. Run: pip install PyPDF2")

class PDFExtractor:
    """Extract text content from PDF documents"""
    
    def __init__(self, verbose: bool = True):
        self.verbose = verbose
        self.logger = logging.getLogger(__name__)
        
        if not PDF_AVAILABLE:
            raise ImportError("PyPDF2 required. Install with: pip install PyPDF2")
    
    def extract_text(self, pdf_path: str) -> Dict[str, any]:
        """Extract text from PDF file"""
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        
        try:
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                
                # Extract metadata
                metadata = {
                    'num_pages': len(pdf_reader.pages),
                    'file_path': pdf_path,
                    'file_name': os.path.basename(pdf_path),
                    'file_size': os.path.getsize(pdf_path)
                }
                
                # Extract text from all pages
                full_text = ""
                page_texts = []
                
                for page_num, page in enumerate(pdf_reader.pages, 1):
                    try:
                        page_text = page.extract_text()
                        page_texts.append({
                            'page_number': page_num,
                            'text': page_text,
                            'char_count': len(page_text)
                        })
                        full_text += f"\n--- PAGE {page_num} ---\n{page_text}\n"
                        
                        if self.verbose:
                            print(f"📄 Page {page_num}: {len(page_text)} characters")
                            
                    except Exception as e:
                        self.logger.warning(f"Failed to extract page {page_num}: {e}")
                
                # Clean up text
                cleaned_text = self._clean_text(full_text)
                
                result = {
                    'full_text': cleaned_text,
                    'page_texts': page_texts,
                    'metadata': metadata,
                    'extraction_success': True,
                    'total_characters': len(cleaned_text),
                    'total_pages': len(pdf_reader.pages)
                }
                
                if self.verbose:
                    print(f"✅ PDF extraction: {metadata['file_name']}")
                    print(f"   📊 Pages: {metadata['num_pages']}, Characters: {len(cleaned_text):,}")
                
                return result
                
        except Exception as e:
            return {
                'full_text': '',
                'extraction_success': False,
                'error': str(e),
                'metadata': {'file_path': pdf_path}
            }
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize extracted text"""
        if not text:
            return ""
        
        # Basic text cleaning
        text = text.replace('\r\n', '\n')
        text = text.replace('\r', '\n')
        
        # Remove excessive whitespace
        lines = [line.strip() for line in text.split('\n') if line.strip()]
        return '\n'.join(lines)


def test_pdf_extractor(pdf_path: str):
    """Test function for PDF extractor"""
    print("🧪 Testing PDF Extractor...")
    
    try:
        extractor = PDFExtractor(verbose=True)
        result = extractor.extract_text(pdf_path)
        
        print(f"\n📊 Success: {result['extraction_success']}")
        if result['extraction_success']:
            print(f"📝 Characters: {result['total_characters']:,}")
            preview = result['full_text'][:300]
            print(f"\n📖 Preview:\n{preview}...")
        
        return result
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        return None


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        test_pdf_extractor(sys.argv[1])
    else:
        print("Usage: python pdf_extractor.py <path_to_pdf>") 