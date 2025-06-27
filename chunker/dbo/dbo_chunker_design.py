#!/usr/bin/env python3
"""
DBO Chunker Design & Architecture
=================================
Intelligent chunking for Den Nordiske Dobbeltbeskatningsoverenskomst
med LLM-baseret note-splitting for lange noter
"""

import os
import re
import json
import uuid
import openai
from pathlib import Path
from docx import Document
from typing import List, Dict, Tuple, Optional

# OpenAI API setup
openai.api_key = os.environ.get("OPENAI_API_KEY")

class DBOChunker:
    """
    Advanced DBO Chunker med intelligent note-handling
    """
    
    def __init__(self):
        self.artikel_pattern = re.compile(r'^Artikel\s+(\d+)\.?\s*-?\s*(.+?)(?:\((\d+)\))?$', re.IGNORECASE)
        self.stk_pattern = re.compile(r'^Stk\.?\s*(\d+)\.?\s*(.+)', re.IGNORECASE)
        self.note_ref_pattern = re.compile(r'\((\d+)\)')
        self.note_start_pattern = re.compile(r'^\((\d+)\)\s*(.+)', re.DOTALL)
        
        # Thresholds for note handling
        self.LONG_NOTE_THRESHOLD = 300  # tokens
        self.VERY_LONG_NOTE_THRESHOLD = 800  # tokens
        self.MAX_CHUNK_SIZE = 400  # tokens per chunk
        
    def analyze_dbo_structure(self, doc_path: str) -> Dict:
        """
        Analyser DBO struktur og identificer artikler, stykker og noter
        """
        print("🔍 ANALYZING DBO STRUCTURE")
        
        doc = Document(doc_path)
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        
        structure = {
            'articles': [],
            'notes': [],
            'metadata': {
                'total_paragraphs': len(paragraphs),
                'document_type': 'dobbeltbeskatningsoverenskomst'
            }
        }
        
        current_article = None
        note_section_started = False
        
        for i, para in enumerate(paragraphs):
            # Find artikler
            artikel_match = self.artikel_pattern.match(para)
            if artikel_match:
                if current_article:
                    structure['articles'].append(current_article)
                
                article_num = artikel_match.group(1)
                article_title = artikel_match.group(2).strip()
                note_ref = artikel_match.group(3) if artikel_match.group(3) else None
                
                current_article = {
                    'article_number': article_num,
                    'title': article_title,
                    'note_reference': note_ref,
                    'paragraphs': [para],
                    'stykker': [],
                    'index': i
                }
                continue
            
            # Find stykker
            stk_match = self.stk_pattern.match(para)
            if stk_match and current_article:
                stk_num = stk_match.group(1)
                stk_text = stk_match.group(2)
                
                current_article['stykker'].append({
                    'stk_number': stk_num,
                    'text': para,
                    'index': i
                })
                current_article['paragraphs'].append(para)
                continue
            
            # Find noter
            note_match = self.note_start_pattern.match(para)
            if note_match:
                note_section_started = True
                note_num = note_match.group(1)
                note_text = note_match.group(2)
                
                # Saml hele note-teksten (kan spænde over flere paragraffer)
                full_note_text = self._collect_full_note_text(paragraphs, i)
                
                structure['notes'].append({
                    'note_number': note_num,
                    'text': full_note_text,
                    'index': i,
                    'word_count': len(full_note_text.split()),
                    'token_estimate': len(full_note_text.split()) * 1.3
                })
                continue
            
            # Tilføj til current article hvis ikke i note-section
            if current_article and not note_section_started:
                current_article['paragraphs'].append(para)
        
        # Tilføj sidste artikel
        if current_article:
            structure['articles'].append(current_article)
        
        print(f"   ✅ Found {len(structure['articles'])} articles")
        print(f"   ✅ Found {len(structure['notes'])} notes")
        
        return structure
    
    def _collect_full_note_text(self, paragraphs: List[str], start_idx: int) -> str:
        """
        Saml fuld note-tekst der kan spænde over flere paragraffer
        """
        note_text_parts = [paragraphs[start_idx]]
        
        # Fortsæt til næste note eller artikel starter
        for i in range(start_idx + 1, len(paragraphs)):
            para = paragraphs[i]
            
            # Stop hvis ny note eller artikel starter
            if (self.note_start_pattern.match(para) or 
                self.artikel_pattern.match(para)):
                break
                
            note_text_parts.append(para)
        
        return ' '.join(note_text_parts)
    
    def analyze_note_complexity(self, note: Dict) -> Dict:
        """
        Analyser note kompleksitet og bestem splitting strategi
        """
        token_count = note['token_estimate']
        
        if token_count < self.LONG_NOTE_THRESHOLD:
            return {
                'strategy': 'SINGLE_CHUNK',
                'reason': f'Short note ({token_count:.0f} tokens)',
                'chunks_needed': 1
            }
        elif token_count < self.VERY_LONG_NOTE_THRESHOLD:
            return {
                'strategy': 'SMART_SPLIT',
                'reason': f'Long note ({token_count:.0f} tokens)',
                'chunks_needed': 2
            }
        else:
            chunks_needed = max(2, int(token_count / self.MAX_CHUNK_SIZE) + 1)
            return {
                'strategy': 'LLM_INTELLIGENT_SPLIT',
                'reason': f'Very long note ({token_count:.0f} tokens)',
                'chunks_needed': chunks_needed
            }
    
    def llm_split_long_note(self, note: Dict, strategy: Dict) -> List[Dict]:
        """
        Brug LLM til intelligent splitting af lange noter
        """
        print(f"🤖 LLM SPLITTING NOTE ({note['note_number']}) - {strategy['reason']}")
        
        from openai import OpenAI
        client = OpenAI()
        
        system_prompt = f"""Du er ekspert i juridisk tekstanalyse og skal intelligently opdele en lang note fra en dobbeltbeskatningsoverenskomst.

OPGAVE: Opdel følgende note i {strategy['chunks_needed']} logiske chunks, hvor hver chunk:
- Maksimalt er {self.MAX_CHUNK_SIZE} tokens
- Bevarer juridisk sammenhæng og mening
- Har en klar tematisk afgrænsning
- Kan stå alene men refererer til de andre chunks

OUTPUT FORMAT: JSON med følgende struktur:
{{
  "chunks": [
    {{
      "chunk_number": 1,
      "title": "Kort beskrivende titel for dette chunk",
      "text": "Teksten for chunk 1",
      "key_topics": ["emne1", "emne2"],
      "references_to_other_chunks": [2, 3],
      "token_estimate": 350
    }},
    ...
  ],
  "split_reasoning": "Forklaring af hvorfor teksten blev opdelt sådan"
}}

VIGTIGT: 
- Bevar AL juridisk tekst - ingen forkortelser
- Sørg for at chunks har naturlige pause-punkter
- Hver chunk skal kunne søges og findes selvstændigt
- Tilføj forbindende tekst hvis nødvendigt"""

        user_prompt = f"""NOTE ({note['note_number']}) TIL ARTIKEL:
Tekst: {note['text']}

Ordtælling: {note['word_count']} ord
Estimerede tokens: {note['token_estimate']:.0f}
Ønskede chunks: {strategy['chunks_needed']}"""

        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.2
            )
            
            # Parse JSON response
            response_text = response.choices[0].message.content.strip()
            
            # Find JSON i response
            json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
            if json_match:
                split_data = json.loads(json_match.group(0))
                
                # Konverter til chunk format
                note_chunks = []
                for i, chunk_data in enumerate(split_data['chunks']):
                    chunk = {
                        'chunk_id': str(uuid.uuid4()),
                        'type': 'note',
                        'note_number': note['note_number'],
                        'chunk_number': chunk_data['chunk_number'],
                        'total_chunks': len(split_data['chunks']),
                        'title': f"Note ({note['note_number']}) - {chunk_data['title']}",
                        'text': chunk_data['text'],
                        'key_topics': chunk_data.get('key_topics', []),
                        'references_to_other_chunks': chunk_data.get('references_to_other_chunks', []),
                        'original_note_number': note['note_number'],
                        'split_reasoning': split_data.get('split_reasoning', ''),
                        'word_count': len(chunk_data['text'].split()),
                        'token_estimate': chunk_data.get('token_estimate', len(chunk_data['text'].split()) * 1.3)
                    }
                    note_chunks.append(chunk)
                
                print(f"   ✅ Successfully split into {len(note_chunks)} chunks")
                return note_chunks
                
        except Exception as e:
            print(f"   ⚠️  LLM splitting failed: {e}")
            # Fallback til simpel splitting
            return self._fallback_split_note(note, strategy['chunks_needed'])
    
    def _fallback_split_note(self, note: Dict, chunks_needed: int) -> List[Dict]:
        """
        Fallback splitting hvis LLM fejler
        """
        print(f"   🔄 Using fallback splitting for note ({note['note_number']})")
        
        text = note['text']
        words = text.split()
        words_per_chunk = len(words) // chunks_needed
        
        chunks = []
        for i in range(chunks_needed):
            start_idx = i * words_per_chunk
            end_idx = start_idx + words_per_chunk if i < chunks_needed - 1 else len(words)
            
            chunk_text = ' '.join(words[start_idx:end_idx])
            
            chunk = {
                'chunk_id': str(uuid.uuid4()),
                'type': 'note',
                'note_number': note['note_number'],
                'chunk_number': i + 1,
                'total_chunks': chunks_needed,
                'title': f"Note ({note['note_number']}) - Del {i + 1} af {chunks_needed}",
                'text': chunk_text,
                'original_note_number': note['note_number'],
                'word_count': len(chunk_text.split()),
                'token_estimate': len(chunk_text.split()) * 1.3,
                'fallback_split': True
            }
            chunks.append(chunk)
        
        return chunks
    
    def create_article_chunks(self, article: Dict) -> List[Dict]:
        """
        Opret chunks for en artikel efter DBO regler:
        - Første chunk: Header + tekst til stk. 2 (benævnt som stk. 1)
        - Separate chunks for stk. 2, 3, osv.
        """
        chunks = []
        
        # Første chunk - header + implicit stk. 1
        header_text = article['paragraphs'][0]  # Artikel header
        
        # Find tekst til stk. 2 (alt mellem header og "Stk. 2")
        implicit_stk1_text = ""
        for para in article['paragraphs'][1:]:
            if self.stk_pattern.match(para) and "Stk. 2" in para:
                break
            implicit_stk1_text += " " + para
        
        first_chunk_text = header_text
        if implicit_stk1_text.strip():
            first_chunk_text += " " + implicit_stk1_text.strip()
        
        first_chunk = {
            'chunk_id': str(uuid.uuid4()),
            'type': 'artikel',
            'article_number': article['article_number'],
            'stk': '1',  # Implicit stk. 1
            'title': f"Artikel {article['article_number']}, stk. 1",
            'text': first_chunk_text,
            'note_reference': article['note_reference'],
            'section': f"Artikel {article['article_number']} - {article['title']}",
            'word_count': len(first_chunk_text.split()),
            'token_estimate': len(first_chunk_text.split()) * 1.3
        }
        chunks.append(first_chunk)
        
        # Separate chunks for explicit stykker
        for stk in article['stykker']:
            if stk['stk_number'] != '1':  # Skip hvis det allerede er håndteret
                chunk = {
                    'chunk_id': str(uuid.uuid4()),
                    'type': 'artikel',
                    'article_number': article['article_number'],
                    'stk': stk['stk_number'],
                    'title': f"Artikel {article['article_number']}, stk. {stk['stk_number']}",
                    'text': stk['text'],
                    'section': f"Artikel {article['article_number']} - {article['title']}",
                    'word_count': len(stk['text'].split()),
                    'token_estimate': len(stk['text'].split()) * 1.3
                }
                chunks.append(chunk)
        
        return chunks
    
    def process_dbo_document(self, doc_path: str) -> List[Dict]:
        """
        Hovedfunktion til at behandle DBO dokument
        """
        print(f"🏗️  PROCESSING DBO DOCUMENT: {doc_path}")
        
        # 1. Analyser struktur
        structure = self.analyze_dbo_structure(doc_path)
        
        all_chunks = []
        
        # 2. Behandl artikler
        print(f"\n📋 PROCESSING {len(structure['articles'])} ARTICLES")
        for article in structure['articles']:
            article_chunks = self.create_article_chunks(article)
            all_chunks.extend(article_chunks)
            print(f"   ✅ Article {article['article_number']}: {len(article_chunks)} chunks")
        
        # 3. Behandl noter med intelligent splitting
        print(f"\n📝 PROCESSING {len(structure['notes'])} NOTES")
        for note in structure['notes']:
            strategy = self.analyze_note_complexity(note)
            print(f"   📄 Note ({note['note_number']}): {strategy['strategy']} - {strategy['reason']}")
            
            if strategy['strategy'] == 'SINGLE_CHUNK':
                # Enkelt chunk for korte noter
                note_chunk = {
                    'chunk_id': str(uuid.uuid4()),
                    'type': 'note',
                    'note_number': note['note_number'],
                    'title': f"Note ({note['note_number']})",
                    'text': note['text'],
                    'word_count': note['word_count'],
                    'token_estimate': note['token_estimate']
                }
                all_chunks.append(note_chunk)
                
            elif strategy['strategy'] in ['SMART_SPLIT', 'LLM_INTELLIGENT_SPLIT']:
                # LLM-baseret splitting for lange noter
                note_chunks = self.llm_split_long_note(note, strategy)
                all_chunks.extend(note_chunks)
        
        # 4. Etabler relationer mellem chunks
        self._establish_chunk_relationships(all_chunks)
        
        print(f"\n✅ PROCESSING COMPLETE: {len(all_chunks)} total chunks created")
        return all_chunks
    
    def _establish_chunk_relationships(self, chunks: List[Dict]):
        """
        Etabler relationer mellem artikel-chunks og deres noter
        """
        print("🔗 ESTABLISHING CHUNK RELATIONSHIPS")
        
        # Create maps for quick lookup
        article_chunks = {c['article_number']: [] for c in chunks if c['type'] == 'artikel'}
        note_chunks = {c['note_number']: [] for c in chunks if c['type'] == 'note'}
        
        for chunk in chunks:
            if chunk['type'] == 'artikel':
                article_chunks[chunk['article_number']].append(chunk)
            elif chunk['type'] == 'note':
                note_chunks[chunk['note_number']].append(chunk)
        
        # Link artikel chunks med deres noter
        for chunk in chunks:
            if chunk['type'] == 'artikel' and chunk.get('note_reference'):
                note_num = chunk['note_reference']
                if note_num in note_chunks:
                    # Tilføj references
                    chunk['related_note_chunks'] = [nc['chunk_id'] for nc in note_chunks[note_num]]
                    
                    # Opdater note chunks med article reference
                    for note_chunk in note_chunks[note_num]:
                        note_chunk['related_article_number'] = chunk['article_number']
                        note_chunk['related_article_chunks'] = [ac['chunk_id'] for ac in article_chunks[chunk['article_number']]]
        
        print(f"   ✅ Relationships established")

# Test eksempel
if __name__ == "__main__":
    chunker = DBOChunker()
    
    # Test med eksempel dokument
    doc_path = "Den nordiske dobbeltbeskatningsoverenskomst.docx"
    
    if Path(doc_path).exists():
        chunks = chunker.process_dbo_document(doc_path)
        
        # Vis resultater
        print(f"\n📊 FINAL RESULTS:")
        print(f"   Total chunks: {len(chunks)}")
        
        artikel_chunks = [c for c in chunks if c['type'] == 'artikel']
        note_chunks = [c for c in chunks if c['type'] == 'note']
        
        print(f"   Artikel chunks: {len(artikel_chunks)}")
        print(f"   Note chunks: {len(note_chunks)}")
        
        # Vis note kompleksitet
        long_notes = [c for c in note_chunks if c.get('token_estimate', 0) > 300]
        if long_notes:
            print(f"   Long notes (>300 tokens): {len(long_notes)}")
            for note in long_notes:
                print(f"     - Note ({note['note_number']}): {note.get('token_estimate', 0):.0f} tokens")
    else:
        print(f"❌ Document not found: {doc_path}") 