#!/usr/bin/env python3
"""
JURV2025 Chunker - FIXED VERSION
Enhanced chunker for Den Juridiske Vejledning 2025-1 med proper size control
"""

import json
import re
import uuid
from datetime import datetime
from dateutil.relativedelta import relativedelta
from pathlib import Path
from docx import Document
from typing import List, Dict, Any, Tuple
import time
import argparse
import sys

# Import proven JV/DOM tagging functions from LBKG chunker
sys.path.append(str(Path(__file__).parent.parent / "lbkg"))
from chunkerlbkg import tag_jv_referencer, extract_jv_references, tag_domsreferencer, extract_dom_references

# Definer input og output mapper
INPUT_DIR = "input"
OUTPUT_DIR = "output"

class JURV2025ChunkerFixed:
    def __init__(self):
        # Enhanced cross-reference patterns
        self.jurv_section_patterns = [
            re.compile(r'[Ss]e afsnit ([A-Z]\.[A-Z]\.[\d\.]+)', re.IGNORECASE),
            re.compile(r'[Jj]f\. afsnit ([A-Z]\.[A-Z]\.[\d\.]+)', re.IGNORECASE),
            re.compile(r'[Ss]ammenhold med afsnit ([A-Z]\.[A-Z]\.[\d\.]+)', re.IGNORECASE),
        ]
        
        # FIXED: Much smaller chunk sizes for better granularity
        self.chunk_size_limits = {
            'min_size': 200,   # Minimum chunk size
            'max_size': 1200,  # Maximum chunk size - MUCH SMALLER
            'target_size': 800 # Target chunk size
        }
        
        # Beregn effective dates
        self.effective_from = '2025-01-31'
        effective_from_date = datetime.strptime(self.effective_from, '%Y-%m-%d')
        effective_to_date = effective_from_date + relativedelta(months=6)
        self.effective_to = effective_to_date.strftime('%Y-%m-%d')
        
        print(f"🔧 FIXED JURV CHUNKER - Enhanced size control")
        print(f"📏 Chunk limits: {self.chunk_size_limits['min_size']}-{self.chunk_size_limits['max_size']} characters")
        
    def split_large_content(self, content: str, max_size: int = 1200) -> List[str]:
        """Split large content into smaller chunks while preserving sentence boundaries"""
        if len(content) <= max_size:
            return [content]
        
        # Split by paragraphs first
        paragraphs = content.split('\n\n')
        chunks = []
        current_chunk = ""
        
        for paragraph in paragraphs:
            # If single paragraph is too large, split by sentences
            if len(paragraph) > max_size:
                sentences = re.split(r'(?<=[.!?])\s+', paragraph)
                for sentence in sentences:
                    if len(current_chunk + sentence) > max_size and current_chunk:
                        chunks.append(current_chunk.strip())
                        current_chunk = sentence
                    else:
                        current_chunk += " " + sentence if current_chunk else sentence
            else:
                # Check if adding this paragraph exceeds max size
                if len(current_chunk + paragraph) > max_size and current_chunk:
                    chunks.append(current_chunk.strip())
                    current_chunk = paragraph
                else:
                    current_chunk += "\n\n" + paragraph if current_chunk else paragraph
        
        # Add the last chunk
        if current_chunk.strip():
            chunks.append(current_chunk.strip())
        
        return chunks

    def extract_references(self, text: str) -> Dict:
        """Extract references using proven LBKG functions"""
        try:
            # Use proven LBKG functions
            tagged_text = tag_domsreferencer(text)
            tagged_text = tag_jv_referencer(tagged_text)
            
            dom_refs = extract_dom_references(tagged_text)
            jv_refs = extract_jv_references(tagged_text)
            
            return {
                'tagged_text': tagged_text,
                'jv_references': [ref['text'] for ref in jv_refs],
                'jv_details': jv_refs,
                'dom_references': [ref['text'] for ref in dom_refs],
                'dom_details': dom_refs,
                'has_legal_references': len(dom_refs) > 0 or len(jv_refs) > 0
            }
        except Exception as e:
            print(f"⚠️ Reference extraction error: {e}")
            return {
                'tagged_text': text,
                'jv_references': [],
                'jv_details': [],
                'dom_references': [],
                'dom_details': [],
                'has_legal_references': False
            }

    def create_chunk(self, content: str, chunk_type: str = 'jurv_section', metadata: Dict = None) -> Dict:
        """Create a standardized chunk with proper metadata"""
        references = self.extract_references(content)
        
        chunk = {
            'chunk_id': str(uuid.uuid4()),
            'type': chunk_type,
            'content': references.get('tagged_text', content),
            'text_for_embedding': content,
            
            # Standard JURV metadata
            'title': 'Den juridiske vejledning 2025-1',
            'document_type': 'juridisk_vejledning',
            'year': '2025',
            'version': '2025-1',
            'effective_from': self.effective_from,
            'effective_to': self.effective_to,
            'law_version': 'JURV_2025_1',
            'document_class': 'JURVDocument',
            'version_priority': 20250131,
            'is_current_version': True,
            'version_group': 'jurv_2025',
            
            # Content metadata
            'hierarchy_level': metadata.get('level', 0) if metadata else 0,
            'section_path': metadata.get('section_path', '') if metadata else '',
            'section_title': metadata.get('title', '') if metadata else '',
            'heading': metadata.get('title', '') if metadata else '',
            
            # References
            'jv_references': references['jv_references'],
            'dom_references': references['dom_references'],
            'has_legal_references': references['has_legal_references'],
            
            # RAG fields
            'keywords': ['jurv', 'vejledning'],
            'entities': [],
            'topic': 'jurv_generelt',
            'rule_type': 'vejledning',
            'summary': content[:100] + "..." if len(content) > 100 else content
        }
        
        return chunk

    def process_document(self, file_path: str) -> List[Dict]:
        """Process JURV document with aggressive chunking"""
        print(f"📄 Processing JURV: {file_path}")
        
        doc = Document(file_path)
        chunks = []
        
        # Process paragraphs
        content_buffer = ""
        paragraph_count = 0
        
        for i, para in enumerate(doc.paragraphs):
            text = para.text.strip()
            if not text:
                continue
                
            paragraph_count += 1
            
            # Add to buffer
            if content_buffer:
                content_buffer += "\n\n" + text
            else:
                content_buffer = text
            
            # Check if buffer exceeds max size
            if len(content_buffer) >= self.chunk_size_limits['max_size']:
                # Split the buffer into chunks
                split_chunks = self.split_large_content(content_buffer, self.chunk_size_limits['max_size'])
                
                # Create chunks for all but the last split (which becomes new buffer)
                for chunk_content in split_chunks[:-1]:
                    if len(chunk_content.strip()) >= self.chunk_size_limits['min_size']:
                        chunk = self.create_chunk(chunk_content.strip())
                        chunks.append(chunk)
                
                # Set buffer to last split (if any)
                content_buffer = split_chunks[-1] if split_chunks else ""
            
            # Progress reporting
            if i % 5000 == 0:
                print(f"  Processed {i:,} paragraphs, generated {len(chunks):,} chunks...")
        
        # Process final buffer
        if content_buffer.strip() and len(content_buffer.strip()) >= self.chunk_size_limits['min_size']:
            final_chunks = self.split_large_content(content_buffer, self.chunk_size_limits['max_size'])
            for chunk_content in final_chunks:
                if len(chunk_content.strip()) >= self.chunk_size_limits['min_size']:
                    chunk = self.create_chunk(chunk_content.strip())
                    chunks.append(chunk)
        
        # Process tables separately
        print(f"📊 Processing {len(doc.tables)} tables...")
        for i, table in enumerate(doc.tables):
            table_text = self.extract_table_text(table)
            if table_text and len(table_text.strip()) > 50:
                # Split large tables
                table_chunks = self.split_large_content(table_text, self.chunk_size_limits['max_size'])
                for j, table_chunk in enumerate(table_chunks):
                    chunk = self.create_chunk(table_chunk, 'jurv_table', {
                        'title': f'Tabel {i+1}.{j+1}',
                        'level': 0
                    })
                    chunks.append(chunk)
        
        print(f"✅ Generated {len(chunks):,} chunks from {paragraph_count:,} paragraphs")
        return chunks

    def extract_table_text(self, table) -> str:
        """Extract text from table"""
        if not table.rows:
            return ""
        
        table_lines = ["TABEL:"]
        for row in table.rows:
            row_cells = []
            for cell in row.cells:
                cell_text = cell.text.strip().replace('\n', ' ').replace('\r', ' ')
                row_cells.append(cell_text or "")
            
            if any(cell.strip() for cell in row_cells):
                table_lines.append(" | ".join(row_cells))
        
        return "\n".join(table_lines)

    def save_chunks(self, chunks: List[Dict], output_file: str):
        """Save chunks to JSONL file"""
        with open(output_file, 'w', encoding='utf-8') as f:
            for chunk in chunks:
                f.write(json.dumps(chunk, ensure_ascii=False) + '\n')
        
        print(f"💾 Saved {len(chunks):,} chunks to {output_file}")

    def print_statistics(self, chunks: List[Dict]):
        """Print chunking statistics"""
        if not chunks:
            print("❌ No chunks to analyze")
            return
            
        sizes = [len(chunk.get('content', '')) for chunk in chunks]
        
        print(f"\n📊 CHUNKING STATISTICS:")
        print(f"  Total chunks: {len(chunks):,}")
        print(f"  Average size: {sum(sizes) / len(sizes):.0f} characters")
        print(f"  Min size: {min(sizes):,} characters")
        print(f"  Max size: {max(sizes):,} characters")
        
        # Size distribution
        small = len([s for s in sizes if s < 500])
        medium = len([s for s in sizes if 500 <= s < 1000])
        large = len([s for s in sizes if 1000 <= s < 2000])
        xlarge = len([s for s in sizes if s >= 2000])
        
        print(f"\n📏 SIZE DISTRIBUTION:")
        print(f"  <500 chars: {small:,} ({small/len(chunks)*100:.1f}%)")
        print(f"  500-999 chars: {medium:,} ({medium/len(chunks)*100:.1f}%)")
        print(f"  1000-1999 chars: {large:,} ({large/len(chunks)*100:.1f}%)")
        print(f"  ≥2000 chars: {xlarge:,} ({xlarge/len(chunks)*100:.1f}%)")

def main():
    print("🚀 JURV2025 FIXED CHUNKER - Starting")
    print("=" * 50)
    
    # Setup
    output_path = Path(OUTPUT_DIR)
    output_path.mkdir(exist_ok=True)
    
    chunker = JURV2025ChunkerFixed()
    
    # Process files
    input_files = [
        "JURV2025-1_C.F_R_DEF_20250207.docx",
        "JURV2025-1_C.A_R_DEF_20250206.docx"
    ]
    
    total_chunks = 0
    start_time = time.time()
    
    for input_file in input_files:
        input_path = Path(INPUT_DIR) / input_file
        if not input_path.exists():
            print(f"❌ File not found: {input_file}")
            continue
        
        print(f"\n📄 Processing: {input_file}")
        
        try:
            chunks = chunker.process_document(str(input_path))
            
            if chunks:
                output_filename = f"{input_path.stem}_chunks_FIXED.jsonl"
                output_file = output_path / output_filename
                
                chunker.save_chunks(chunks, str(output_file))
                chunker.print_statistics(chunks)
                
                total_chunks += len(chunks)
                print(f"✅ Completed: {input_file} → {len(chunks):,} chunks")
            else:
                print(f"⚠️ No chunks generated for: {input_file}")
                
        except Exception as e:
            print(f"❌ Error processing {input_file}: {e}")
            import traceback
            traceback.print_exc()
    
    end_time = time.time()
    processing_time = end_time - start_time
    
    print(f"\n✅ FIXED JURV CHUNKING COMPLETED!")
    print("=" * 50)
    print(f"📊 Processed files: {len(input_files)}")
    print(f"📦 Total chunks: {total_chunks:,}")
    print(f"⏱️ Processing time: {processing_time:.1f} seconds")

if __name__ == "__main__":
    main() 