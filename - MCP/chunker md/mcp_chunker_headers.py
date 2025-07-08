#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MCP Chunker tilpasset til Empty Headers format
Chunker baseret på tomme markdown headers (##, ###, ####) efterfulgt af juridisk tekst
"""

import os
import re
import json
import uuid
import yaml
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import hashlib

# Import alle funktioner fra den originale chunker
import sys
sys.path.append('.')
from mcp_chunker import (
    ChunkerConfig, ProcessingMetrics, IntelligentCacheManager, 
    RobustFallbackHandler, ChunkQualityValidator,
    parse_notes, remove_note_references, process_chunk_with_notes,
    tag_domsreferencer, extract_dom_references, tag_jv_referencer, extract_jv_references
)

class EmptyHeadersChunker:
    """MCP Chunker tilpasset til empty headers format"""
    
    def __init__(self, config: ChunkerConfig):
        self.config = config
        self.cache = IntelligentCacheManager(config)
        self.fallback = RobustFallbackHandler(config)
        self.validator = ChunkQualityValidator(config)
        self.metrics = ProcessingMetrics()
        self.logger = self._setup_logging()
        
        # Ensure output directory exists
        Path(config.output_dir).mkdir(exist_ok=True)
    
    def _setup_logging(self) -> logging.Logger:
        """Setup logging configuration"""
        logger = logging.getLogger(__name__)
        logger.setLevel(getattr(logging, self.config.log_level))
        
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        
        return logger

    def process_document(self, filepath: Path) -> Dict:
        """Process a single markdown document with empty headers"""
        start_time = time.time()
        self.logger.info(f"Processing document: {filepath}")
        
        try:
            # Read markdown file
            with open(filepath, 'r', encoding='utf-8') as f:
                markdown_content = f.read()
            
            # Parse empty headers into chunks
            chunks_data = self._parse_empty_headers_to_chunks(markdown_content, filepath.name)
            processed_chunks = []
            
            self.metrics.total_documents += 1
            
            for chunk_data in chunks_data:
                self.metrics.total_chunks += 1
                
                try:
                    # Process chunk with notes and references
                    result_chunks = process_chunk_with_notes(chunk_data)
                    
                    for chunk in result_chunks:
                        # Enhance with AI analysis if not in no-AI mode
                        if not getattr(self.config, 'no_ai_mode', False):
                            enhanced_chunk = self._enhance_chunk_with_ai(chunk)
                            if enhanced_chunk:
                                processed_chunks.append(enhanced_chunk)
                                self.metrics.successful_chunks += 1
                            else:
                                self.metrics.failed_chunks += 1
                        else:
                            # Add basic metadata for no-AI mode
                            chunk = self._add_basic_metadata(chunk, filepath.name)
                            processed_chunks.append(chunk)
                            self.metrics.successful_chunks += 1
                            
                except Exception as e:
                    self.logger.error(f"Error processing chunk: {e}")
                    self.metrics.failed_chunks += 1
            
            # Save results
            result = self._save_processing_result(filepath.name, processed_chunks)
            
            processing_time = time.time() - start_time
            self.metrics.processing_time += processing_time
            
            self.logger.info(f"Document processed: {len(processed_chunks)} chunks in {processing_time:.1f}s")
            
            return result
            
        except Exception as e:
            self.logger.error(f"Error processing document {filepath}: {e}")
            self.metrics.failed_chunks += 1
            return {"error": str(e), "file": str(filepath)}

    def _parse_empty_headers_to_chunks(self, content: str, filename: str) -> List[Dict]:
        """
        Parse markdown content with empty headers into logical chunks.
        Recognizes pattern: empty header (##) followed by content lines.
        """
        lines = content.split('\n')
        chunks = []
        current_chunk = None
        header_level = 0
        chunk_counter = 0
        
        # Extract document metadata from filename
        doc_metadata = self._extract_document_metadata(filename, content)
        
        for i, line in enumerate(lines):
            line = line.strip()
            
            # Skip YAML frontmatter
            if line.startswith('---'):
                continue
            
            # Check for empty headers (##, ###, ####)
            header_match = re.match(r'^(#{1,6})\s*$', line)
            
            if header_match:
                # Save previous chunk if it exists and has content
                if current_chunk and current_chunk.get('text', '').strip():
                    chunks.append(current_chunk)
                
                # Start new chunk
                header_level = len(header_match.group(1))
                chunk_counter += 1
                
                current_chunk = {
                    'chunk_id': str(uuid.uuid4()),
                    'type': self._determine_chunk_type(header_level),
                    'header_level': header_level,
                    'text': '',
                    'structure_id': str(chunk_counter),
                    'paragraph': '',
                    'section': '',
                    'notes': {},
                    **doc_metadata  # Include document metadata
                }
                
            elif line and current_chunk is not None:
                # Add content to current chunk
                if current_chunk['text']:
                    current_chunk['text'] += '\n' + line
                else:
                    current_chunk['text'] = line
                    
                # Extract paragraph reference from first line if it starts with §
                if not current_chunk['paragraph'] and line.startswith('§'):
                    current_chunk['paragraph'] = self._extract_paragraph_ref(line)
                
                # Extract section reference if it starts with AFSNIT
                if not current_chunk['section'] and line.upper().startswith('AFSNIT'):
                    current_chunk['section'] = self._extract_section_ref(line)
        
        # Add final chunk
        if current_chunk and current_chunk.get('text', '').strip():
            chunks.append(current_chunk)
        
        # Post-process chunks to extract notes
        processed_chunks = []
        for chunk in chunks:
            processed_chunk = self._extract_notes_from_chunk(chunk)
            processed_chunks.append(processed_chunk)
        
        return processed_chunks

    def _extract_document_metadata(self, filename: str, content: str) -> Dict:
        """Extract metadata from filename and content"""
        # Extract law name and date from filename
        # Format: "Kildeskatteloven (2025-04-11 nr. 460)_empty_headers.md"
        filename_match = re.match(r'([^(]+)\s*\(([^)]+)\)', filename)
        
        law_name = "Unknown"
        law_date = ""
        law_number = ""
        
        if filename_match:
            law_name = filename_match.group(1).strip()
            date_info = filename_match.group(2).strip()
            
            # Extract date and number
            date_match = re.search(r'(\d{4}-\d{2}-\d{2})', date_info)
            number_match = re.search(r'nr\.?\s*(\d+)', date_info)
            
            if date_match:
                law_date = date_match.group(1)
            if number_match:
                law_number = number_match.group(1)
        
        # Extract year
        year = datetime.now().year
        if law_date:
            year_match = re.search(r'(\d{4})', law_date)
            if year_match:
                year = int(year_match.group(1))
        
        return {
            'law_name': law_name,
            'law_date': law_date, 
            'law_number': law_number,
            'year': year,
            'title': law_name,
            'status': 'active'
        }

    def _determine_chunk_type(self, header_level: int) -> str:
        """Determine chunk type based on header level"""
        if header_level == 1:
            return 'afsnit'
        elif header_level == 2:
            return 'paragraf'
        elif header_level == 3:
            return 'stykke'
        elif header_level == 4:
            return 'punkt'
        else:
            return 'tekst'

    def _extract_paragraph_ref(self, text: str) -> str:
        """Extract paragraph reference like § 1, § 2A, etc."""
        match = re.match(r'§\s*(\d+[A-Za-z]?)', text)
        return match.group(1) if match else ""

    def _extract_section_ref(self, text: str) -> str:
        """Extract section reference like AFSNIT I, AFSNIT II, etc."""
        match = re.match(r'AFSNIT\s+([IVXLCDM]+)', text, re.IGNORECASE)
        return match.group(1) if match else ""

    def _extract_notes_from_chunk(self, chunk: Dict) -> Dict:
        """Extract notes from chunk text using note parsing"""
        text = chunk.get('text', '')
        
        # Find note patterns (1), (2), etc.
        paragraphs = text.split('\n')
        notes = parse_notes(paragraphs)
        
        if notes:
            chunk['notes'] = notes
            # Remove note paragraphs from main text
            clean_paragraphs = []
            for p in paragraphs:
                if not re.match(r'^\(\d+\)\s*', p):
                    clean_paragraphs.append(p)
            chunk['text'] = '\n'.join(clean_paragraphs)
        
        return chunk

    def _enhance_chunk_with_ai(self, chunk: Dict) -> Optional[Dict]:
        """Enhance chunk with AI analysis"""
        prompt = self._build_enhancement_prompt(chunk)
        
        # Try cache first
        cached = self.cache.get_cached_analysis(prompt)
        if cached:
            self.metrics.cached_chunks += 1
            return self._merge_ai_enhancement(chunk, cached)
        
        # Call AI
        self.metrics.api_calls += 1
        ai_result = self.fallback.safe_gemini_call(prompt)
        
        if ai_result:
            # Save to cache
            self.cache.save_analysis_to_cache(prompt, ai_result)
            
            # Merge AI analysis with original chunk
            enhanced_chunk = self._merge_ai_enhancement(chunk, ai_result)
            
            # Validate quality
            quality_report = self.validator.validate_chunk_quality(enhanced_chunk)
            enhanced_chunk["quality_report"] = quality_report
            
            return enhanced_chunk
        else:
            self.metrics.api_errors += 1
            # Return chunk with basic metadata
            return self._add_basic_metadata(chunk, "")

    def _build_enhancement_prompt(self, chunk: Dict) -> str:
        """Build prompt for AI enhancement"""
        chunk_type = chunk.get('type', 'tekst')
        text = chunk.get('text', '')
        paragraph = chunk.get('paragraph', '')
        
        return f"""
Analyser følgende juridiske chunk og generer struktureret metadata:

Chunk type: {chunk_type}
Paragraf: {paragraph}
Tekst:
{text}

Generer JSON med:
{{
    "summary": "Kort sammendrag af juridisk indhold",
    "legal_concepts": ["liste", "af", "juridiske", "begreber"],
    "references": ["andre", "lovhenvisninger"],
    "keywords": ["søge", "ord"]
}}

Returner kun valid JSON.
"""

    def _merge_ai_enhancement(self, original_chunk: Dict, ai_result: Dict) -> Dict:
        """Merge AI analysis with original chunk"""
        enhanced = original_chunk.copy()
        
        # Add AI metadata
        if 'summary' in ai_result:
            enhanced['summary'] = ai_result['summary']
        if 'legal_concepts' in ai_result:
            enhanced['legal_concepts'] = ai_result['legal_concepts']
        if 'references' in ai_result:
            enhanced['references'] = ai_result['references']
        if 'keywords' in ai_result:
            enhanced['keywords'] = ai_result['keywords']
        
        return enhanced

    def _add_basic_metadata(self, chunk: Dict, filename: str) -> Dict:
        """Add basic metadata for no-AI mode"""
        enhanced = chunk.copy()
        enhanced['summary'] = f"Chunk fra {chunk.get('law_name', 'ukendt lov')}"
        enhanced['legal_concepts'] = []
        enhanced['references'] = []
        enhanced['keywords'] = []
        return enhanced

    def _save_processing_result(self, filename: str, chunks: List[Dict]) -> Dict:
        """Save processing results in JSONL format"""
        base = Path(filename).stem
        output_file = Path(self.config.output_dir) / f"{base}_chunks.jsonl"
        
        try:
            # Save chunks in JSONL format
            with open(output_file, "w", encoding="utf-8") as f:
                for chunk in chunks:
                    f.write(json.dumps(chunk, ensure_ascii=False) + '\n')
            
            # Save metadata
            metadata_file = Path(self.config.output_dir) / f"{base}_metadata.json"
            metadata = {
                "source_file": filename,
                "processed_at": datetime.now().isoformat(),
                "total_chunks": len(chunks),
                "chunk_types": self._get_chunk_type_summary(chunks),
                "note_chunks": sum(1 for c in chunks if c.get('type') == 'notes'),
                "main_chunks": sum(1 for c in chunks if c.get('type') != 'notes')
            }
            
            with open(metadata_file, "w", encoding="utf-8") as f:
                json.dump(metadata, f, indent=2, ensure_ascii=False)
            
            self.logger.info(f"Results saved to: {output_file}")
            return {"success": True, "output_file": str(output_file), "chunks": len(chunks)}
            
        except Exception as e:
            self.logger.error(f"Error saving results: {e}")
            return {"error": str(e)}

    def _get_chunk_type_summary(self, chunks: List[Dict]) -> Dict:
        """Get summary of chunk types"""
        type_counts = {}
        for chunk in chunks:
            chunk_type = chunk.get('type', 'unknown')
            type_counts[chunk_type] = type_counts.get(chunk_type, 0) + 1
        return type_counts

    def process_all_documents(self) -> Dict:
        """Process all documents in input directory"""
        input_path = Path(self.config.input_dir)
        if not input_path.exists():
            self.logger.error(f"Input directory {input_path} does not exist")
            return {"error": f"Input directory {input_path} does not exist"}
        
        doc_files = list(input_path.glob("*.md"))
        if not doc_files:
            self.logger.warning("No .md files found in input directory")
            return {"warning": "No .md files found"}
        
        self.logger.info(f"Processing {len(doc_files)} documents")
        
        results = []
        for doc_file in doc_files:
            try:
                result = self.process_document(doc_file)
                results.append(result)
            except Exception as e:
                self.logger.error(f"Error processing {doc_file}: {e}")
                results.append({"error": str(e), "file": str(doc_file)})
        
        return {
            "summary": self.metrics.to_dict(),
            "results": results,
            "completed_at": datetime.now().isoformat()
        }

# CLI function
def main():
    import argparse
    import time
    
    parser = argparse.ArgumentParser(description="Empty Headers MCP Chunker")
    parser.add_argument("--input", default="input_empty_headers", help="Input directory")
    parser.add_argument("--output", default="output_headers", help="Output directory")
    parser.add_argument("--no-ai", action="store_true", help="Run without AI")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose logging")
    
    args = parser.parse_args()
    
    # Create configuration
    config = ChunkerConfig(
        input_dir=args.input,
        output_dir=args.output,
        no_ai_mode=args.no_ai,
        log_level="DEBUG" if args.verbose else "INFO"
    )
    
    # Create chunker
    chunker = EmptyHeadersChunker(config)
    
    try:
        # Process all documents
        result = chunker.process_all_documents()
        print(json.dumps(result, indent=2, ensure_ascii=False))
    
    except KeyboardInterrupt:
        print("\nAfbrudt af bruger")
    except Exception as e:
        print(f"Fejl: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main() 