"""
Main Document Processor for JAILA AI-Agent
"""

import os
from typing import Dict
from pathlib import Path

class DocumentProcessor:
    """Main document processor for AI-Agent"""
    
    def __init__(self, verbose: bool = True):
        self.verbose = verbose
        self.supported_formats = ['.pdf', '.docx', '.txt', '.md']
        self.pdf_extractor = None
    
    def _init_pdf_extractor(self):
        """Initialize PDF extractor"""
        if self.pdf_extractor is None:
            try:
                from .extractors.pdf_extractor import PDFExtractor
                self.pdf_extractor = PDFExtractor(verbose=self.verbose)
                if self.verbose:
                    print("✅ PDF extractor ready")
            except ImportError as e:
                if self.verbose:
                    print(f"⚠️ PDF extractor not available: {e}")
                self.pdf_extractor = False
    
    def process_document(self, file_path: str) -> Dict[str, any]:
        """Process document and extract text content"""
        if not os.path.exists(file_path):
            return {
                'success': False,
                'error': f"File not found: {file_path}",
                'file_path': file_path
            }
        
        file_ext = Path(file_path).suffix.lower()
        
        if file_ext not in self.supported_formats:
            return {
                'success': False,
                'error': f"Unsupported format: {file_ext}",
                'file_path': file_path
            }
        
        if self.verbose:
            print(f"🔍 Processing: {os.path.basename(file_path)} ({file_ext})")
        
        try:
            if file_ext == '.pdf':
                return self._process_pdf(file_path)
            elif file_ext == '.docx':
                return self._process_docx(file_path)
            elif file_ext == '.txt':
                return self._process_txt(file_path)
            elif file_ext == '.md':
                return self._process_md(file_path)
        except Exception as e:
            return {
                'success': False,
                'error': f"Processing failed: {str(e)}",
                'file_path': file_path
            }
    
    def _process_pdf(self, file_path: str) -> Dict[str, any]:
        """Process PDF document"""
        self._init_pdf_extractor()
        
        if self.pdf_extractor is False:
            return {
                'success': False,
                'error': "PDF processing not available",
                'file_path': file_path
            }
        
        result = self.pdf_extractor.extract_text(file_path)
        
        return {
            'success': result['extraction_success'],
            'content': result['full_text'],
            'metadata': result['metadata'],
            'document_type': 'pdf',
            'character_count': result.get('total_characters', 0),
            'file_path': file_path
        }
    
    def _process_docx(self, file_path: str) -> Dict[str, any]:
        """Process DOCX document"""
        try:
            from docx import Document
            
            doc = Document(file_path)
            paragraphs = []
            
            for paragraph in doc.paragraphs:
                text = paragraph.text.strip()
                if text:
                    paragraphs.append(text)
            
            full_text = '\n'.join(paragraphs)
            
            metadata = {
                'file_name': os.path.basename(file_path),
                'num_paragraphs': len(paragraphs)
            }
            
            if self.verbose:
                print(f"✅ DOCX: {len(paragraphs)} paragraphs, {len(full_text):,} chars")
            
            return {
                'success': True,
                'content': full_text,
                'metadata': metadata,
                'document_type': 'docx',
                'character_count': len(full_text),
                'file_path': file_path
            }
            
        except ImportError:
            return {
                'success': False,
                'error': "python-docx not installed",
                'file_path': file_path
            }
        except Exception as e:
            return {
                'success': False,
                'error': f"DOCX processing failed: {str(e)}",
                'file_path': file_path
            }
    
    def _process_txt(self, file_path: str) -> Dict[str, any]:
        """Process text document"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            metadata = {
                'file_name': os.path.basename(file_path),
                'encoding': 'utf-8'
            }
            
            if self.verbose:
                print(f"✅ TXT: {len(content):,} characters")
            
            return {
                'success': True,
                'content': content,
                'metadata': metadata,
                'document_type': 'txt',
                'character_count': len(content),
                'file_path': file_path
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': f"TXT processing failed: {str(e)}",
                'file_path': file_path
            }
    
    def _process_md(self, file_path: str) -> Dict[str, any]:
        """Process Markdown document"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Count lines for metadata
            lines = content.split('\n')
            non_empty_lines = [line for line in lines if line.strip()]
            
            metadata = {
                'file_name': os.path.basename(file_path),
                'encoding': 'utf-8',
                'total_lines': len(lines),
                'non_empty_lines': len(non_empty_lines)
            }
            
            if self.verbose:
                print(f"✅ MD: {len(non_empty_lines)} lines, {len(content):,} characters")
            
            return {
                'success': True,
                'content': content,
                'metadata': metadata,
                'document_type': 'md',
                'character_count': len(content),
                'file_path': file_path
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': f"MD processing failed: {str(e)}",
                'file_path': file_path
            }


def test_document_processor():
    """Test document processor"""
    print("🧪 Testing Document Processor...")
    
    processor = DocumentProcessor(verbose=True)
    
    # Test with PDF file we know exists
    test_file = "Skatteretlig AI-Agent  (1).pdf"
    
    if os.path.exists(test_file):
        print(f"\n📄 Testing: {test_file}")
        result = processor.process_document(test_file)
        
        print(f"📊 Success: {result['success']}")
        if result['success']:
            print(f"📝 Characters: {result['character_count']:,}")
            print(f"📁 Type: {result['document_type']}")
            
            content = result['content']
            if content:
                preview = content[:200].replace('\n', ' ')
                print(f"📖 Preview: {preview}...")
        else:
            print(f"❌ Error: {result.get('error')}")
    else:
        print(f"⚠️ Test file not found: {test_file}")


if __name__ == "__main__":
    test_document_processor() 