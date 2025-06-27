#!/usr/bin/env python3
"""
DBO Chunker - Den Nordiske Dobbeltbeskatningsoverenskomst
========================================================
Tilpasset fra chunkerlbkg.py til DBO format med intelligent note-handling
"""

import os
import re
import json
import uuid
import time
import sys
import openai
import concurrent.futures
from tqdm import tqdm
from pathlib import Path
from docx import Document
import argparse
from datetime import datetime
from typing import Tuple, List, Dict, Optional

# Import LLM capabilities
from openai import OpenAI

# Try to import from existing chunker
try:
    sys.path.append('..')
    from chunkerlbkg import (
        tag_domsreferencer, tag_jv_referencer, 
        extract_dom_references, extract_jv_references,
        clean_text_for_display, generate_version_fields,
        build_embedding_text, build_metadata
    )
    print("SUCCEEDED: Imported functions from chunkerlbkg")
except ImportError:
    print("WARNING: Could not import from chunkerlbkg, using basic functions")
    def tag_domsreferencer(text): return text
    def tag_jv_referencer(text): return text
    def extract_dom_references(text): return []
    def extract_jv_references(text): return []
    def clean_text_for_display(text): return text
    def generate_version_fields(**kwargs): return {}
    def build_embedding_text(chunk): return chunk.get('text', '')
    def build_metadata(chunk, **kwargs): return {}

# OpenAI API setup
openai.api_key = os.environ.get("OPENAI_API_KEY")

INPUT_DIR = "input"
OUTPUT_DIR = "output"
MAX_WORKERS = 10

class DBOChunker:
    """
    Chunker specifikt for Den Nordiske Dobbeltbeskatningsoverenskomst
    """
    
    def __init__(self):
        # DBO-specifikke patterns
        self.artikel_pattern = re.compile(r'^Artikel\s+(\d+)\.?\s*-?\s*(.+?)(?:\((\d+)\))?$', re.IGNORECASE)
        self.stk_pattern = re.compile(r'^Stk\.?\s*(\d+)\.?\s*(.+)', re.IGNORECASE)
        self.note_ref_pattern = re.compile(r'\((\d+)\)')
        # DBO notes: (X) on separate line, followed by content on next lines
        self.note_start_pattern = re.compile(r'^\((\d+)\)\s*$')  # Just (X) on its own line
        
        # Note handling thresholds
        self.LONG_NOTE_THRESHOLD = 300  # tokens - over dette splits noter
        self.MAX_CHUNK_SIZE = 400  # tokens per chunk
        
        # Document metadata
        self.document_type = "dobbeltbeskatningsoverenskomst"
        self.document_title = "Den nordiske dobbeltbeskatningsoverenskomst"
        
    def extract_dbo_structure(self, paragraphs: List[str]) -> Dict:
        """
        Udtræk DBO struktur: artikler, stykker, og noter
        """
        print("ANALYZING: DBO structure...")
        
        structure = {
            'articles': [],
            'notes': [],
            'metadata': {}
        }
        
        current_article = None
        note_section_started = False
        protocol_section_started = False
        
        for i, para in enumerate(paragraphs):
            para = para.strip()
            if not para:
                continue
            
            # Check for protocol section - stop artikel parsing here
            if ("protokol til overenskomsten" in para.lower() or 
                "protocol to the agreement" in para.lower() or
                (para.lower().startswith("protokol") and "overenskomst" in para.lower())):
                print(f"   Protocol section detected at paragraph {i}: {para[:50]}...")
                protocol_section_started = True
                # Save current article before stopping
                if current_article:
                    structure['articles'].append(current_article)
                    current_article = None
                break
                
            # Check for artikel (only if not in protocol section)
            artikel_match = self.artikel_pattern.match(para)
            if artikel_match and not protocol_section_started:
                # Save previous article
                if current_article:
                    structure['articles'].append(current_article)
                
                article_num = artikel_match.group(1)
                article_title = artikel_match.group(2).strip()
                note_ref = artikel_match.group(3)
                
                current_article = {
                    'article_number': article_num,
                    'title': article_title,
                    'note_reference': note_ref,
                    'header_text': para,
                    'content_paragraphs': [],
                    'stykker': [],
                    'start_index': i
                }
                continue
            
            # Check for stykke
            stk_match = self.stk_pattern.match(para)
            if stk_match and current_article:
                stk_num = stk_match.group(1)
                stk_text = stk_match.group(2).strip()
                
                current_article['stykker'].append({
                    'stk_number': stk_num,
                    'text': para,
                    'index': i
                })
                continue
            
            # Check for note start - DBO format: (X) on its own line
            note_match = self.note_start_pattern.match(para)
            if note_match:
                note_section_started = True
                note_num = note_match.group(1)
                
                # Collect full note text starting from NEXT paragraph
                full_note_text = self._collect_dbo_note_text(paragraphs, i)
                
                structure['notes'].append({
                    'note_number': note_num,
                    'text': full_note_text,
                    'start_index': i,
                    'word_count': len(full_note_text.split()),
                    'token_estimate': len(full_note_text.split()) * 1.3
                })
                continue
            
            # Add to current article if not in notes section
            if current_article and not note_section_started:
                current_article['content_paragraphs'].append(para)
        
        # Save last article
        if current_article:
            structure['articles'].append(current_article)
        
        print(f"   Found {len(structure['articles'])} articles")
        print(f"   Found {len(structure['notes'])} notes")
        
        return structure
    
    def _collect_dbo_note_text(self, paragraphs: List[str], start_idx: int) -> str:
        """
        Collect DBO note text starting from the paragraph AFTER (X)
        DBO format: (1) on one line, then "Artikel Y..." (part of note!), then content
        """
        note_parts = []
        
        # Start from the paragraph AFTER (X)
        # DBO SPECIAL: First paragraph is often "Artikel Y..." which IS PART OF THE NOTE!
        for i in range(start_idx + 1, len(paragraphs)):
            para = paragraphs[i].strip()
            if not para:
                continue
                
            # Stop if we hit ANOTHER note (but NOT on artikel line immediately after)
            if self.note_start_pattern.match(para):
                break
            
            # Special DBO logic: Don't stop on first "Artikel..." line after note number
            # Only stop on "Artikel..." if we've already collected some text  
            if (self.artikel_pattern.match(para) and 
                len(note_parts) > 1 and  # Already have artikel header + some content
                i > start_idx + 2):  # And we're not in the immediate aftermath of note start
                break
                
            note_parts.append(para)
            
            # Stop after collecting significant text to avoid infinite loop
            if len(' '.join(note_parts)) > 3000:  # Increased limit for DBO
                break
        
        result = ' '.join(note_parts)
        
        return result
    
    def create_article_chunks(self, article: Dict) -> List[Dict]:
        """
        Create chunks for a DBO article following the specified rules:
        - First chunk: Article header + text until stk. 2 (named as stk. 1)
        - Separate chunks for stk. 2, 3, etc.
        """
        chunks = []
        
        # Find implicit stk. 1 content (everything before explicit stk. 2)
        implicit_stk1_content = []
        
        for para in article['content_paragraphs']:
            # Stop when we hit "Stk. 2"
            if self.stk_pattern.match(para) and "Stk. 2" in para:
                break
            implicit_stk1_content.append(para)
        
        # Create first chunk (implicit stk. 1)
        first_chunk_text = article['header_text']
        if implicit_stk1_content:
            first_chunk_text += " " + " ".join(implicit_stk1_content)
        
        first_chunk = {
            'chunk_id': str(uuid.uuid4()),
            'type': 'artikel',
            'article_number': article['article_number'],
            'stk': '1',  # Implicit stk. 1
            'paragraph': f"Artikel {article['article_number']}",
            'heading': f"Artikel {article['article_number']}, stk. 1",
            'title': self.document_title,
            'section': f"Artikel {article['article_number']} - {article['title']}",
            'text': first_chunk_text,
            'note_reference': article['note_reference'],
            'status': 'gældende',
            'law_number': 'DBO 2002',
            'date': '2002-12-01',
            'notes': {},
            'word_count': len(first_chunk_text.split()),
            'token_estimate': len(first_chunk_text.split()) * 1.3
        }
        chunks.append(first_chunk)
        
        # Create chunks for explicit stykker (stk. 2, 3, etc.)
        for stk in article['stykker']:
            if stk['stk_number'] != '1':  # Skip if it's stk. 1 (already handled)
                chunk = {
                    'chunk_id': str(uuid.uuid4()),
                    'type': 'artikel',
                    'article_number': article['article_number'],
                    'stk': stk['stk_number'],
                    'paragraph': f"Artikel {article['article_number']}",
                    'heading': f"Artikel {article['article_number']}, stk. {stk['stk_number']}",
                    'title': self.document_title,
                    'section': f"Artikel {article['article_number']} - {article['title']}",
                    'text': stk['text'],
                    'status': 'gældende',
                    'law_number': 'DBO 2002',
                    'date': '2002-12-01',
                    'notes': {},
                    'word_count': len(stk['text'].split()),
                    'token_estimate': len(stk['text'].split()) * 1.3
                }
                chunks.append(chunk)
        
        return chunks
    
    def analyze_note_for_splitting(self, note: Dict) -> Dict:
        """
        Analyze if a note needs to be split and determine strategy
        """
        token_count = note['token_estimate']
        
        if token_count < self.LONG_NOTE_THRESHOLD:
            return {
                'strategy': 'SINGLE_CHUNK',
                'reason': f'Short note ({token_count:.0f} tokens)',
                'chunks_needed': 1
            }
        else:
            chunks_needed = max(2, int(token_count / self.MAX_CHUNK_SIZE) + 1)
            return {
                'strategy': 'LLM_SPLIT',
                'reason': f'Long note ({token_count:.0f} tokens)',
                'chunks_needed': chunks_needed
            }
    
    def llm_split_note(self, note: Dict, chunks_needed: int) -> List[Dict]:
        """
        Use LLM to intelligently split a long note
        """
        print(f"AI LLM splitting note ({note['note_number']}) into {chunks_needed} chunks...")
        
        try:
            from openai import OpenAI
            client = OpenAI()
            
            system_prompt = f"""Du er ekspert i juridisk tekstanalyse. Split følgende note fra en dobbeltbeskatningsoverenskomst i {chunks_needed} logiske chunks.

KRAV TIL SPLITTING:
- Hver chunk må MAKSIMALT være {self.MAX_CHUNK_SIZE} tokens
- Bevar AL tekst - intet må mistes
- Split ved naturlige pausepunkter (emne-skift, nye afsnit)
- Hver chunk skal kunne stå alene men være del af helheden
- Tilføj kort forbindende tekst hvis nødvendigt

OUTPUT FORMAT: JSON array med chunks:
[
  {{
    "chunk_number": 1,
    "title": "Kort beskrivelse af dette afsnit",
    "text": "Den fulde tekst for chunk 1",
    "key_topics": ["emne1", "emne2"],
    "token_estimate": 350
  }},
  ...
]

VIGTIG: Returner KUN JSON - ingen anden tekst."""
            
            user_prompt = f"""NOTE ({note['note_number']}):
{note['text']}

Split i {chunks_needed} chunks på maksimalt {self.MAX_CHUNK_SIZE} tokens hver."""
            
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.2
            )
            
            response_text = response.choices[0].message.content.strip()
            
            # Parse JSON
            json_match = re.search(r'\[.*\]', response_text, re.DOTALL)
            if json_match:
                chunks_data = json.loads(json_match.group(0))
                
                # Convert to our chunk format
                note_chunks = []
                for i, chunk_data in enumerate(chunks_data):
                    chunk = {
                        'chunk_id': str(uuid.uuid4()),
                        'type': 'note',
                        'note_number': note['note_number'],
                        'chunk_number': i + 1,
                        'total_chunks': len(chunks_data),
                        'paragraph': f"Note ({note['note_number']})",
                        'heading': f"Note ({note['note_number']}) - {chunk_data.get('title', f'Del {i+1}')}",
                        'title': self.document_title,
                        'section': f"Noter til DBO",
                        'text': chunk_data['text'],
                        'key_topics': chunk_data.get('key_topics', []),
                        'status': 'gældende',
                        'law_number': 'DBO 2002',
                        'date': '2002-12-01',
                        'notes': {},
                        'original_note_number': note['note_number'],
                        'is_split_note': True,
                        'word_count': len(chunk_data['text'].split()),
                        'token_estimate': chunk_data.get('token_estimate', len(chunk_data['text'].split()) * 1.3)
                    }
                    note_chunks.append(chunk)
                
                print(f"   SUCCESS: Successfully split into {len(note_chunks)} chunks")
                return note_chunks
            
        except Exception as e:
            print(f"   WARNING: LLM splitting failed: {e}")
        
        # Fallback to simple splitting
        return self._simple_split_note(note, chunks_needed)
    
    def _simple_split_note(self, note: Dict, chunks_needed: int) -> List[Dict]:
        """
        Fallback method for splitting notes when LLM fails
        """
        print(f"   FALLBACK: Using simple splitting for note ({note['note_number']})")
        
        text = note['text']
        
        # Try to split at sentence boundaries
        sentences = re.split(r'(?<=[.!?])\s+', text)
        sentences_per_chunk = max(1, len(sentences) // chunks_needed)
        
        chunks = []
        for i in range(chunks_needed):
            start_idx = i * sentences_per_chunk
            end_idx = start_idx + sentences_per_chunk if i < chunks_needed - 1 else len(sentences)
            
            chunk_text = ' '.join(sentences[start_idx:end_idx])
            
            chunk = {
                'chunk_id': str(uuid.uuid4()),
                'type': 'note',
                'note_number': note['note_number'],
                'chunk_number': i + 1,
                'total_chunks': chunks_needed,
                'paragraph': f"Note ({note['note_number']})",
                'heading': f"Note ({note['note_number']}) - Del {i + 1} af {chunks_needed}",
                'title': self.document_title,
                'section': f"Noter til DBO",
                'text': chunk_text,
                'status': 'gældende',
                'law_number': 'DBO 2002',
                'date': '2002-12-01',
                'notes': {},
                'original_note_number': note['note_number'],
                'is_split_note': True,
                'fallback_split': True,
                'word_count': len(chunk_text.split()),
                'token_estimate': len(chunk_text.split()) * 1.3
            }
            chunks.append(chunk)
        
        return chunks
    
    def split_note_by_stk_structure(self, note_text: str, note_number: str) -> List[Tuple[Dict, str]]:
        """
        Deler en DBO note baseret på "stk. X" strukturen.
        Håndterer både multiline og single-line format.
        Returnerer liste af (stk_info, chunk_text) tuples.
        """
        # Først prøv multiline approach
        lines = note_text.split('\n')
        
        if len(lines) > 1:
            # Multiline approach - original logic
            stk_pattern = re.compile(r'^(stk\.\s*\d+)\b', re.IGNORECASE | re.MULTILINE)
            chunks = []
            current_chunk_lines = []
            current_stk_info = None
            
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                
                # Tjek om linjen starter med "stk. X"
                stk_match = stk_pattern.match(line)
                if stk_match:
                    # Gem forrige chunk hvis der er en
                    if current_chunk_lines and current_stk_info:
                        chunk_text = '\n'.join(current_chunk_lines).strip()
                        if chunk_text:  # Kun tilføj non-empty chunks
                            chunks.append((current_stk_info, chunk_text))
                    
                    # Start ny chunk
                    stk_text = stk_match.group(1)
                    current_stk_info = {
                        'stk': stk_text,
                        'line': line
                    }
                    current_chunk_lines = [line]
                else:
                    # Tilføj linje til current chunk
                    current_chunk_lines.append(line)
            
            # Tilføj sidste chunk
            if current_chunk_lines and current_stk_info:
                chunk_text = '\n'.join(current_chunk_lines).strip()
                if chunk_text:
                    chunks.append((current_stk_info, chunk_text))
            
            if len(chunks) > 1:
                return chunks
        
        # Single-line approach - split på inline "Stk. X" patterns
        stk_inline_pattern = re.compile(r'\b(stk\.\s*\d+)', re.IGNORECASE)
        matches = list(stk_inline_pattern.finditer(note_text))
        
        if len(matches) < 2:
            return []  # Ikke nok stk. references til at splitte
        
        chunks = []
        
        # Første chunk: Fra start til første stk.
        first_match = matches[0]
        pre_stk_text = note_text[:first_match.start()].strip()
        
        if pre_stk_text:
            chunks.append(({
                'stk': 'Pre-stk content',
                'line': 'Pre-stk content'
            }, pre_stk_text))
        
        # Chunks for hver stk.
        for i, match in enumerate(matches):
            if i < len(matches) - 1:
                # Fra denne stk. til næste stk.
                next_match = matches[i + 1]
                chunk_text = note_text[match.start():next_match.start()].strip()
            else:
                # Sidste stk. - til slutning
                chunk_text = note_text[match.start():].strip()
            
            if chunk_text:
                stk_text = match.group(1)
                chunks.append(({
                    'stk': stk_text,
                    'line': chunk_text[:50] + "..." if len(chunk_text) > 50 else chunk_text
                }, chunk_text))
        
        return chunks if len(chunks) > 1 else []

    def create_note_chunks(self, note: Dict) -> List[Dict]:
        """
        Create chunks for a note, with intelligent splitting based on DBO structure.
        First tries structural splitting based on 'stk. X' patterns, then falls back to complexity-based analysis.
        """
        note_text = note.get('text', '')
        word_count = note.get('word_count', 0)
        
        # Første forsøg: Strukturel opdeling baseret på "stk. X" patterns
        stk_chunks = self.split_note_by_stk_structure(note_text, note['note_number'])
        
        if len(stk_chunks) > 1:
            # Successfuld strukturel opdeling
            print(f"Note {note['note_number']}: Strukturel opdeling i {len(stk_chunks)} stk-baserede chunks")
            
            result_chunks = []
            for i, (stk_info, chunk_text) in enumerate(stk_chunks):
                chunk = {
                    'chunk_id': str(uuid.uuid4()),
                    'type': 'note',
                    'note_number': f"{note['note_number']}.{i+1}",
                    'paragraph': f"Note ({note['note_number']}) - {stk_info['stk'] if stk_info else 'Del ' + str(i+1)}",
                    'heading': f"Note ({note['note_number']}) - {stk_info['stk'] if stk_info else 'Del ' + str(i+1)}",
                    'title': self.document_title,
                    'section': "Noter til DBO",
                    'text': chunk_text.strip(),
                    'status': 'gældende',
                    'law_number': 'DBO 2002',
                    'date': '2002-12-01',
                    'notes': {},
                    'word_count': len(chunk_text.split()),
                    'token_estimate': len(chunk_text.split()) * 1.3,
                    'chunk_index': i + 1,
                    'total_chunks': len(stk_chunks),
                    'original_note_number': note['note_number'],
                    'stk_reference': stk_info['stk'] if stk_info else None,
                    'related_article_stk': stk_info['stk'] if stk_info else None,
                    'splitting_method': 'structural_stk_pattern'
                }
                result_chunks.append(chunk)
            
            return result_chunks
        
        else:
            # Fallback til kompleksitets-baseret analyse
            analysis = self.analyze_note_for_splitting(note)
            
            if analysis['strategy'] == 'SINGLE_CHUNK':
                # Create single chunk for short notes
                chunk = {
                    'chunk_id': str(uuid.uuid4()),
                    'type': 'note',
                    'note_number': note['note_number'],
                    'paragraph': f"Note ({note['note_number']})",
                    'heading': f"Note ({note['note_number']})",
                    'title': self.document_title,
                    'section': "Noter til DBO",
                    'text': note_text,
                    'status': 'gældende',
                    'law_number': 'DBO 2002',
                    'date': '2002-12-01',
                    'notes': {},
                    'word_count': word_count,
                    'token_estimate': note.get('token_estimate', word_count * 1.3),
                    'splitting_method': 'single_chunk'
                }
                return [chunk]
            else:
                # Use LLM to split long notes as last resort
                print(f"Note {note['note_number']}: Fallback til LLM-baseret opdeling")
                llm_chunks = self.llm_split_note(note, analysis['chunks_needed'])
                # Mark chunks as LLM-split
                for chunk in llm_chunks:
                    chunk['splitting_method'] = 'llm_split'
                return llm_chunks
    
    def establish_relationships(self, chunks: List[Dict]):
        """
        Establish relationships between article chunks and their notes
        """
        print("🔗 Establishing chunk relationships...")
        
        # Create lookup maps
        article_chunks_by_num = {}
        note_chunks_by_num = {}
        
        for chunk in chunks:
            if chunk['type'] == 'artikel':
                article_num = chunk['article_number']
                if article_num not in article_chunks_by_num:
                    article_chunks_by_num[article_num] = []
                article_chunks_by_num[article_num].append(chunk)
            
            elif chunk['type'] == 'note':
                note_num = chunk['note_number']
                if note_num not in note_chunks_by_num:
                    note_chunks_by_num[note_num] = []
                note_chunks_by_num[note_num].append(chunk)
        
        # Link article chunks with their notes
        for chunk in chunks:
            if chunk['type'] == 'artikel' and chunk.get('note_reference'):
                note_ref = chunk['note_reference']
                if note_ref in note_chunks_by_num:
                    # Add note chunk IDs to article
                    chunk['related_note_chunks'] = [nc['chunk_id'] for nc in note_chunks_by_num[note_ref]]
                    
                    # Add article reference to note chunks
                    for note_chunk in note_chunks_by_num[note_ref]:
                        note_chunk['related_article_number'] = chunk['article_number']
                        note_chunk['related_article_chunks'] = [ac['chunk_id'] for ac in article_chunks_by_num[chunk['article_number']]]
        
        print("   SUCCESS: Relationships established")
    
    def process_dbo_file(self, file_path: str, use_llm: bool = True) -> List[Dict]:
        """
        Main function to process a DBO document
        """
        print(f"🏗️  Processing DBO file: {file_path}")
        
        # Read document
        doc = Document(file_path)
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        
        # Extract structure
        structure = self.extract_dbo_structure(paragraphs)
        
        all_chunks = []
        
        # Process articles
        print(f"\nLIST: Processing {len(structure['articles'])} articles...")
        for article in structure['articles']:
            article_chunks = self.create_article_chunks(article)
            all_chunks.extend(article_chunks)
            print(f"   SUCCESS: Article {article['article_number']}: {len(article_chunks)} chunks")
        
        # Process notes
        print(f"\nNOTE: Processing {len(structure['notes'])} notes...")
        for note in structure['notes']:
            analysis = self.analyze_note_for_splitting(note)
            print(f"   PAGE: Note ({note['note_number']}): {analysis['strategy']} - {analysis['reason']}")
            
            if use_llm and analysis['strategy'] == 'LLM_SPLIT':
                note_chunks = self.create_note_chunks(note)
            else:
                note_chunks = self.create_note_chunks(note)
            
            all_chunks.extend(note_chunks)
        
        # Establish relationships
        self.establish_relationships(all_chunks)
        
        # Add metadata and apply tagging
        print(f"\n🏷️  Adding metadata and tagging...")
        for chunk in all_chunks:
            # Apply DOM and JV tagging
            if 'text' in chunk:
                chunk['text'] = tag_domsreferencer(chunk['text'])
                chunk['text'] = tag_jv_referencer(chunk['text'])
            
            # Build metadata using LBKG function FIRST
            chunk['metadata'] = build_metadata(
                chunk, 
                source_filename=Path(file_path).stem,
                domain="dbo"
            )
            
            # Create embedding text (both formats for compatibility) AFTER metadata
            chunk['embedding_text'] = build_embedding_text(chunk)
            chunk['text_for_embedding'] = build_embedding_text(chunk)
            
            # Generate version fields
            version_fields = generate_version_fields(
                law_number=chunk.get('law_number', 'DBO 2002'),
                title=chunk.get('title', self.document_title),
                date=chunk.get('date', '2002-12-01'),
                source_filename=Path(file_path).stem
            )
            
            # Add version fields to chunk
            chunk.update(version_fields)
            chunk['document_class'] = 'DBODocument'
            chunk['document_type'] = 'dobbeltbeskatningsoverenskomst'
        
        print(f"\nSUCCESS: Processing complete: {len(all_chunks)} total chunks")
        
        # Show summary
        artikel_chunks = [c for c in all_chunks if c['type'] == 'artikel']
        note_chunks = [c for c in all_chunks if c['type'] == 'note']
        split_notes = [c for c in note_chunks if c.get('is_split_note', False)]
        
        print(f"   STATS: Summary:")
        print(f"     - Article chunks: {len(artikel_chunks)}")
        print(f"     - Note chunks: {len(note_chunks)}")
        print(f"     - Split notes: {len(split_notes)}")
        
        return all_chunks

class ProtocolAnalyzer:
    """
    Analyserer protokol-afsnit og identificerer artikel-referencer med LLM
    """
    def __init__(self):
        self.client = OpenAI()
        
    def analyze_protocol_section(self, text: str, article_list: List[Dict]) -> Dict:
        """
        Multi-pass LLM analyse af protokol-afsnit for artikel-referencer
        """
        try:
            # Prepare article list for LLM prompt
            article_nums = [str(a.get('number', a.get('article_number', ''))) for a in article_list if a.get('number') or a.get('article_number')]
            
            system_prompt = """Du er ekspert i juridisk analyse af dobbeltbeskatningsaftaler og skal identificere hvilke artikler en protokol-tekst refererer til.

OPGAVE: Analyser følgende protokol-afsnit og identificer:
1. Alle artikler den direkte eller indirekte refererer til
2. Confidence level for hver reference (0-100)
3. Type af reference (explicit/implicit/contextual)
4. Tekstuel evidence for referencen

REFERENCE TYPES:
- explicit: Direkte nævner "artikel X" eller "til X artikel"
- implicit: Refererer indirekte via "denne artikel", "ovenstående bestemmelse"
- contextual: Behandler samme emne som en specifik artikel
- cross_protocol: Henviser til andre protokol-afsnit

CONFIDENCE GUIDELINES:
- 90-100: Eksplicit mention eller klar direkte reference
- 70-89: Implicit reference men tydelig sammenhæng
- 50-69: Kontekstuel sammenhæng, sandsynlig relation
- <50: Usikker relation, bør ikke linkes automatisk

Svar UDELUKKENDE med JSON, ingen indledende tekst."""

            user_prompt = f"""TILGÆNGELIGE ARTIKLER: {', '.join(article_nums)}

PROTOKOL TEKST:
{text}

OUTPUT FORMAT: JSON
{{
  "article_references": [
    {{
      "article_number": 10,
      "confidence": 95,
      "reference_type": "explicit", 
      "evidence": "Tekst nævner direkte 'Til artikel 10'",
      "relevant_keywords": ["udbytte", "dividend", "beskatning"]
    }}
  ],
  "cross_references": ["protokol_section_1"],
  "key_topics": ["udbytte", "renteindkomst", "kildebeskatning"],
  "summary": "Kort beskrivelse af protokol-afsnittet"
}}"""

            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.1  # Low temperature for consistent analysis
            )
            
            response_text = response.choices[0].message.content.strip()
            
            # Parse JSON response
            try:
                analysis = json.loads(response_text)
            except json.JSONDecodeError:
                # Try to extract JSON from response
                match = re.search(r'{.*}', response_text, re.DOTALL)
                if match:
                    analysis = json.loads(match.group(0))
                else:
                    print(f"Could not parse LLM response: {response_text}")
                    analysis = {
                        "article_references": [],
                        "cross_references": [],
                        "key_topics": [],
                        "summary": "Analyse fejlede"
                    }
            
            # Calculate confidence summary
            if analysis.get('article_references'):
                high_conf = [r for r in analysis['article_references'] if r.get('confidence', 0) >= 90]
                medium_conf = [r for r in analysis['article_references'] if 70 <= r.get('confidence', 0) < 90]
                low_conf = [r for r in analysis['article_references'] if r.get('confidence', 0) < 70]
                
                analysis['confidence_summary'] = {
                    'high_confidence': len(high_conf),
                    'medium_confidence': len(medium_conf),
                    'low_confidence': len(low_conf),
                    'total_references': len(analysis['article_references'])
                }
            else:
                analysis['confidence_summary'] = {
                    'high_confidence': 0,
                    'medium_confidence': 0,
                    'low_confidence': 0,
                    'total_references': 0
                }
                
            return analysis
            
        except Exception as e:
            print(f"Error in protocol analysis: {e}")
            return {
                "article_references": [],
                "cross_references": [],
                "key_topics": [],
                "summary": f"Analyse fejl: {e}",
                "confidence_summary": {
                    'high_confidence': 0,
                    'medium_confidence': 0,
                    'low_confidence': 0,
                    'total_references': 0
                }
            }

class EnhancedDBOChunker(DBOChunker):
    """
    Udvidet DBO chunker med protokol support og LLM artikel-reference detection
    """
    
    def __init__(self):
        super().__init__()
        self.protocol_analyzer = ProtocolAnalyzer()
        self.PROTOCOL_CONFIDENCE_THRESHOLD = 70  # Minimum for auto-linking
        
    def find_protocol_section(self, paragraphs: List[str]) -> Optional[int]:
        """
        Find hvor protokol-sektionen starter i dokumentet
        """
        protocol_patterns = [
            r'^\s*PROTOKOL\s*$',
            r'^\s*Protokol\s*$',
            r'^\s*PROTOCOL\s*$',
            r'^\s*Protocol\s*$',
            r'^\s*PROTOKOL\s+TIL',
            r'^\s*Protokol\s+til'
        ]
        
        for i, paragraph in enumerate(paragraphs):
            for pattern in protocol_patterns:
                if re.match(pattern, paragraph, re.IGNORECASE):
                    return i
        
        return None
    
    def extract_protocol_sections(self, protocol_paragraphs: List[str]) -> List[Dict]:
        """
        Udtræk protokol-afsnit som separate chunks
        """
        sections = []
        current_section = None
        section_counter = 1
        
        # Patterns for protocol section headers
        section_patterns = [
            r'^\s*(\d+)\.\s*',  # "1. ", "2. ", etc.
            r'^\s*Punkt\s+(\d+)',  # "Punkt 1", "Punkt 2"
            r'^\s*Afsnit\s+(\d+)',  # "Afsnit 1", "Afsnit 2"
            r'^\s*(\d+)\)\s*',  # "1) ", "2) "
        ]
        
        for paragraph in protocol_paragraphs:
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            
            # Check if this is a new section header
            is_new_section = False
            for pattern in section_patterns:
                match = re.match(pattern, paragraph, re.IGNORECASE)
                if match:
                    # Save previous section if exists
                    if current_section:
                        sections.append(current_section)
                    
                    # Start new section
                    current_section = {
                        'section_number': section_counter,
                        'header': paragraph,
                        'text': paragraph,
                        'paragraphs': [paragraph]
                    }
                    section_counter += 1
                    is_new_section = True
                    break
            
            if not is_new_section:
                # Add to current section or create first section
                if current_section:
                    current_section['text'] += '\n\n' + paragraph
                    current_section['paragraphs'].append(paragraph)
                else:
                    # First section without explicit header
                    current_section = {
                        'section_number': section_counter,
                        'header': f"Protokol - Afsnit {section_counter}",
                        'text': paragraph,
                        'paragraphs': [paragraph]
                    }
                    section_counter += 1
        
        # Add final section
        if current_section:
            sections.append(current_section)
        
        return sections
    
    def create_protocol_chunks(self, protocol_sections: List[Dict], article_list: List[Dict]) -> List[Dict]:
        """
        Opret protokol chunks med LLM artikel-reference detection
        """
        protocol_chunks = []
        
        print(f"Creating protocol chunks for {len(protocol_sections)} sections...")
        
        for i, section in enumerate(protocol_sections):
            print(f"Analyzing protocol section {i+1}/{len(protocol_sections)}...")
            
            # LLM analyse af artikel-referencer
            analysis = self.protocol_analyzer.analyze_protocol_section(
                section['text'], 
                article_list
            )
            
            # Estimate tokens for size management
            word_count = len(section['text'].split())
            token_estimate = int(word_count * 1.3)  # Rough token estimation
            
            # Determine if section needs splitting (similar to note splitting)
            if token_estimate > 800:
                print(f"  Protocol section {i+1} is large ({token_estimate} tokens), consider splitting")
                # TODO: Implement protocol splitting if needed
            
            # Opret protokol chunk
            chunk = {
                'chunk_id': str(uuid.uuid4()),
                'type': 'protokol',
                'protokol_section': str(section['section_number']),
                'title': getattr(self, 'document_title', 'Den nordiske dobbeltbeskatningsoverenskomst'),
                'heading': section['header'],
                'text': section['text'],
                'word_count': word_count,
                'token_estimate': token_estimate,
                'article_references': analysis['article_references'],
                'cross_references': analysis.get('cross_references', []),
                'key_topics': analysis.get('key_topics', []),
                'summary': analysis.get('summary', ''),
                'confidence_summary': analysis['confidence_summary'],
                'document_class': 'DBOProtocolDocument',
                'document_type': 'dobbeltbeskatningsprotokol',
                'is_protocol': True,
                'law_version': 'DBO_NORDIC_2024',  # Adjust as needed
                'effective_from': '1996-01-01',  # Adjust based on actual DBO date
                'is_current_version': True
            }
            
            protocol_chunks.append(chunk)
            
            # Log analysis results
            if analysis['article_references']:
                print(f"    Found {len(analysis['article_references'])} article references")
                for ref in analysis['article_references']:
                    print(f"      Article {ref['article_number']}: {ref['confidence']}% confidence ({ref['reference_type']})")
        
        return protocol_chunks
    
    def establish_protocol_relationships(self, chunks: List[Dict]):
        """
        Etabler tovejs-relationer mellem protokol og artikel chunks
        """
        protocol_chunks = [c for c in chunks if c.get('type') == 'protokol']
        article_chunks = [c for c in chunks if c.get('type') == 'artikel']
        
        print(f"Establishing relationships between {len(protocol_chunks)} protocol chunks and {len(article_chunks)} article chunks...")
        
        relationships_created = 0
        
        for protocol_chunk in protocol_chunks:
            for article_ref in protocol_chunk.get('article_references', []):
                confidence = article_ref.get('confidence', 0)
                
                if confidence >= self.PROTOCOL_CONFIDENCE_THRESHOLD:
                    # Find matching artikel chunks
                    article_num = str(article_ref['article_number'])
                    matching_articles = [c for c in article_chunks 
                                       if c.get('article_number') == article_num]
                    
                    # Create bidirectional links
                    for article_chunk in matching_articles:
                        # Add protocol reference to article
                        if 'related_protocol_chunks' not in article_chunk:
                            article_chunk['related_protocol_chunks'] = []
                        
                        if protocol_chunk['chunk_id'] not in article_chunk['related_protocol_chunks']:
                            article_chunk['related_protocol_chunks'].append(protocol_chunk['chunk_id'])
                        
                        # Add detailed protocol metadata to article
                        if 'protocol_references' not in article_chunk:
                            article_chunk['protocol_references'] = []
                        
                        protocol_ref = {
                            'protocol_chunk_id': protocol_chunk['chunk_id'],
                            'confidence': confidence,
                            'reference_type': article_ref['reference_type'],
                            'relevance': 'primary_topic' if confidence > 90 else 'secondary_topic',
                            'evidence': article_ref.get('evidence', ''),
                            'keywords': article_ref.get('relevant_keywords', [])
                        }
                        
                        # Check if this reference already exists
                        existing_ref = False
                        for existing in article_chunk['protocol_references']:
                            if existing['protocol_chunk_id'] == protocol_ref['protocol_chunk_id']:
                                existing_ref = True
                                break
                        
                        if not existing_ref:
                            article_chunk['protocol_references'].append(protocol_ref)
                            relationships_created += 1
                    
                    # Add article references to protocol
                    if 'related_article_chunks' not in protocol_chunk:
                        protocol_chunk['related_article_chunks'] = []
                    
                    new_article_chunks = [c['chunk_id'] for c in matching_articles 
                                        if c['chunk_id'] not in protocol_chunk['related_article_chunks']]
                    protocol_chunk['related_article_chunks'].extend(new_article_chunks)
        
        print(f"Created {relationships_created} protocol-article relationships")
    
    def process_complete_dbo(self, paragraphs: List[str]) -> List[Dict]:
        """
        Bearbejd komplet DBO dokument inklusiv artikel, noter OG protokol
        """
        print("Processing complete DBO document with protocol support...")
        
        # Step 1: Extract basic structure
        structure = self.extract_dbo_structure(paragraphs)
        articles = structure['articles']
        notes = structure['notes']
        
        print(f"Found {len(articles)} articles and {len(notes)} notes")
        
        # Step 2: Find and extract protocol
        protocol_start = self.find_protocol_section(paragraphs)
        if protocol_start:
            print(f"Found protocol section starting at paragraph {protocol_start}")
            protocol_paragraphs = paragraphs[protocol_start:]
            protocol_sections = self.extract_protocol_sections(protocol_paragraphs)
            print(f"Extracted {len(protocol_sections)} protocol sections")
        else:
            print("No protocol section found")
            protocol_sections = []
        
        # Step 3: Create article chunks
        all_chunks = []
        article_chunks = []
        for article in articles:
            chunks = self.create_article_chunks(article)
            article_chunks.extend(chunks)
        all_chunks.extend(article_chunks)
        print(f"Created {len(article_chunks)} article chunks")
        
        # Step 4: Create note chunks with LLM splitting
        note_chunks = []
        for note in notes:
            chunks = self.create_note_chunks(note)
            note_chunks.extend(chunks)
        all_chunks.extend(note_chunks)
        print(f"Created {len(note_chunks)} note chunks")
        
        # Step 5: Create protocol chunks with LLM analysis
        if protocol_sections:
            # Prepare article list for protocol analyzer
            article_list = [{'number': a.get('article_number'), 'title': a.get('title', '')} for a in articles]
            protocol_chunks = self.create_protocol_chunks(protocol_sections, article_list)
            all_chunks.extend(protocol_chunks)
            print(f"Created {len(protocol_chunks)} protocol chunks")
        
        # Step 6: Establish all relationships
        print("Establishing comprehensive relationships...")
        self.establish_relationships(all_chunks)  # Article-note relationships
        
        if protocol_sections:
            self.establish_protocol_relationships(all_chunks)  # Protocol-article relationships
        
        # Step 7: Add metadata and embedding text to all chunks
        print("Adding metadata and embedding text to all chunks...")
        for chunk in all_chunks:
            # Apply DOM and JV tagging
            if 'text' in chunk:
                chunk['text'] = tag_domsreferencer(chunk['text'])
                chunk['text'] = tag_jv_referencer(chunk['text'])
            
            # Build metadata using LBKG function FIRST
            chunk['metadata'] = build_metadata(
                chunk, 
                source_filename="DBO_2002",
                domain="dbo"
            )
            
            # Create embedding text (both formats for compatibility) AFTER metadata
            chunk['embedding_text'] = build_embedding_text(chunk)
            chunk['text_for_embedding'] = build_embedding_text(chunk)
            
            # Generate version fields
            version_fields = generate_version_fields(
                law_number=chunk.get('law_number', 'DBO 2002'),
                title=chunk.get('title', self.document_title),
                date=chunk.get('date', '2002-12-01'),
                source_filename="DBO_2002"
            )
            
            # Add version fields to chunk
            chunk.update(version_fields)
            chunk['document_class'] = 'DBODocument'
            chunk['document_type'] = 'dobbeltbeskatningsoverenskomst'
        
        # Step 8: Final validation and cleanup
        self.validate_chunk_integrity(all_chunks)
        
        print(f"DBO processing complete: {len(all_chunks)} total chunks created")
        return all_chunks
    
    def validate_chunk_integrity(self, chunks: List[Dict]):
        """
        Validér at alle chunks har de nødvendige felter og relationer
        """
        print("Validating chunk integrity...")
        
        issues = []
        chunk_ids = {c['chunk_id'] for c in chunks}
        
        for i, chunk in enumerate(chunks):
            chunk_type = chunk.get('type', 'unknown')
            
            # Basic field validation
            required_fields = ['chunk_id', 'type', 'text', 'title']
            for field in required_fields:
                if not chunk.get(field):
                    issues.append(f"Chunk {i} ({chunk_type}) missing {field}")
            
            # Relationship validation
            if chunk_type == 'artikel':
                # Check note references
                for note_id in chunk.get('related_note_chunks', []):
                    if note_id not in chunk_ids:
                        issues.append(f"Article chunk {chunk['chunk_id']} references non-existent note {note_id}")
                
                # Check protocol references
                for protocol_id in chunk.get('related_protocol_chunks', []):
                    if protocol_id not in chunk_ids:
                        issues.append(f"Article chunk {chunk['chunk_id']} references non-existent protocol {protocol_id}")
            
            elif chunk_type == 'note':
                # Check article references
                if 'related_paragraph_chunk_id' in chunk and chunk['related_paragraph_chunk_id']:
                    if chunk['related_paragraph_chunk_id'] not in chunk_ids:
                        issues.append(f"Note chunk {chunk['chunk_id']} references non-existent article {chunk['related_paragraph_chunk_id']}")
            
            elif chunk_type == 'protokol':
                # Check article references
                for article_id in chunk.get('related_article_chunks', []):
                    if article_id not in chunk_ids:
                        issues.append(f"Protocol chunk {chunk['chunk_id']} references non-existent article {article_id}")
        
        if issues:
            print(f"Found {len(issues)} integrity issues:")
            for issue in issues[:10]:  # Show first 10 issues
                print(f"  - {issue}")
            if len(issues) > 10:
                print(f"  ... and {len(issues) - 10} more issues")
        else:
            print("All chunks passed integrity validation")

def main():
    parser = argparse.ArgumentParser(description="Process DBO document to chunks")
    parser.add_argument("input_file", nargs="?", default=None, help="Path to DBO document")
    parser.add_argument("--input-dir", default=INPUT_DIR, help="Input directory")
    parser.add_argument("--output-dir", default=OUTPUT_DIR, help="Output directory")
    parser.add_argument("--use-llm", action="store_true", help="Use LLM for note splitting")
    args = parser.parse_args()
    
    # Create output directory
    Path(args.output_dir).mkdir(exist_ok=True)
    
    chunker = EnhancedDBOChunker()
    
    if args.input_file:
        # Process single file
        input_files = [Path(args.input_file)]
    else:
        # Process all files in input directory
        input_files = list(Path(args.input_dir).glob("*.docx"))
        input_files = [f for f in input_files if not f.name.startswith('~$')]
    
    if not input_files:
        print("No input files found.")
        return
    
    for file_path in input_files:
        try:
            print(f"\n{'='*60}")
            print(f"PROCESSING: {file_path}")
            
            # Read document
            from docx import Document
            doc = Document(file_path)
            paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
            
            print(f"BOOK: Loaded {len(paragraphs)} paragraphs")
            
            # Process with enhanced chunker
            chunks = chunker.process_complete_dbo(paragraphs)
            
            # Save to JSONL
            output_file = Path(args.output_dir) / f"{file_path.stem}_dbo_chunks.jsonl"
            with open(output_file, 'w', encoding='utf-8') as f:
                for chunk in chunks:
                    f.write(json.dumps(chunk, ensure_ascii=False) + '\n')
            
            print(f"SUCCESS: Saved {len(chunks)} chunks to {output_file}")
            
        except Exception as e:
            print(f"ERROR: Error processing {file_path}: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    main() 