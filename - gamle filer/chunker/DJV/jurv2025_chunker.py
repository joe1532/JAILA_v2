#!/usr/bin/env python3
"""
JURV2025 Chunker - Specialiseret chunker til Den Juridiske Vejledning 2025-1
Håndterer hierarkisk struktur og tabeller uden LLM-afhængighed
Tager input fra input/ mappe og gemmer output i output/ mappe
"""

import os
import re
import json
import uuid
from pathlib import Path
from docx import Document
from typing import List, Dict, Any
import time
import argparse
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta

# Definer input og output mapper
INPUT_DIR = "input"
OUTPUT_DIR = "output"

class JURV2025Chunker:
    def __init__(self):
        self.hierarchy_patterns = {
            1: re.compile(r'^([A-Z])\s*-\s*(.+)$'),  # A - Hovedafsnit
            2: re.compile(r'^([A-Z])\.([A-Z])\s*-?\s*(.+)$'),  # A.A - Underafsnit  
            3: re.compile(r'^([A-Z])\.([A-Z])\.(\d+)\s*-?\s*(.+)$'),  # A.A.1 - Kapitel
            4: re.compile(r'^([A-Z])\.([A-Z])\.(\d+)\.(\d+)\s*-?\s*(.+)$'),  # A.A.1.1 - Underkapitel
            5: re.compile(r'^([A-Z])\.([A-Z])\.(\d+)\.(\d+)\.(\d+)\s*-?\s*(.+)$')  # A.A.1.1.1 - Sektion
        }
        
        self.special_content_patterns = {
            'example': re.compile(r'(eksempel|example)', re.IGNORECASE),
            'remark': re.compile(r'(bemærkning|remark)', re.IGNORECASE),
            'bullet': re.compile(r'^\s*[•·▪▫-]\s*'),
            'quote': re.compile(r'^["\'].*["\']$')
        }
        
        # JV reference patterns
        self.jv_patterns = [
            r'\bJV\s+[A-Z]\.[A-Z](?:\.\d+)*(?:\.\d+)*\b',
            r'\bDen juridiske vejledning\s+[A-Z]\.[A-Z](?:\.\d+)*(?:\.\d+)*\b',
            r'\bVejledning om Den juridiske vejledning\s+\d{4}-\d+\b',
            r'\bLovforkortelser mv\. til Den juridiske vejledning\s+\d{4}-\d+\b'
        ]
        
        # Dom reference patterns  
        self.dom_patterns = [
            r'\bSKM\.?\s*\d{4}[\.-]?\s*\d+(?:[\.-]?\d+)?\s*[A-ZÆØÅ]+\b',
            r'\bTfS\.?\s*\d{4}[\.-]?\s*\d+(?:[\.-]?[A-ZÆØÅ]+)?(?:[\.-]?\d+)?(?:[\.-]?[A-ZÆØÅ]+)?\b',
            r'\bU\.?\s*\d{4}[\.-]?\s*\d+(?:[\.\/]\d+)?(?:[\.-]?[A-ZÆØÅ]+)?(?:[\.-]?\d+)?\b',
            r'\bLSR\.?\s*\d{4}[\.-]?\s*\d+(?:[\.-]?[A-ZÆØÅ]+)?(?:[\.-]?\d+)?(?:[\.-]?[A-ZÆØÅ]+)?\b'
        ]
        
        # Beregn effective_to som 6 måneder efter effective_from
        self.effective_from = '2025-01-31'
        effective_from_date = datetime.strptime(self.effective_from, '%Y-%m-%d')
        effective_to_date = effective_from_date + relativedelta(months=6)
        self.effective_to = effective_to_date.strftime('%Y-%m-%d')
        
        print(f"📅 Juridisk vejledning gyldighedsperiode:")
        print(f"   Fra: {self.effective_from}")
        print(f"   Til: {self.effective_to} (6 måneder efter)")
    
    def extract_document_elements(self, doc: Document) -> List[Dict]:
        """Udtrækker alle elementer (paragraffer og tabeller) i rækkefølge"""
        all_elements = []
        
        # Tæl tabeller for debug
        total_tables = len(doc.tables)
        valid_tables = 0
        
        print(f"🔍 DEBUG: Fandt {total_tables} tabeller i dokumentet")
        
        # Tilføj paragraffer
        for para in doc.paragraphs:
            if para.text.strip():
                all_elements.append({
                    'type': 'paragraph',
                    'text': para.text.strip(),
                    'element': para
                })
        
        # Tilføj tabeller med debug information
        for i, table in enumerate(doc.tables):
            table_text = self.extract_table_text(table)
            if table_text and len(table_text.strip()) > 10:  # Kun ikke-tomme tabeller
                valid_tables += 1
                all_elements.append({
                    'type': 'table',
                    'text': table_text,
                    'element': table,
                    'table_number': valid_tables,
                    'table_rows': len(table.rows),
                    'table_columns': len(table.columns) if table.rows else 0
                })
        
        print(f"📊 Fandt {valid_tables} gyldige tabeller ud af {total_tables} totale")
        
        return all_elements
    
    def extract_table_text(self, table) -> str:
        """Udtrækker tekst fra en tabel i læsbar format"""
        if not table.rows:
            return ""
        
        table_lines = ["TABEL:"]
        
        for row in table.rows:
            row_cells = []
            for cell in row.cells:
                cell_text = cell.text.strip().replace('\n', ' ').replace('\r', ' ')
                if not cell_text:
                    cell_text = ""
                row_cells.append(cell_text)
            
            if any(cell.strip() for cell in row_cells):  # Kun rækker med indhold
                table_lines.append(" | ".join(row_cells))
        
        return "\n".join(table_lines)
    
    def detect_hierarchy_level(self, text: str) -> Dict:
        """Detekterer hierarkisk niveau og komponenter"""
        text = text.strip()
        
        for level, pattern in self.hierarchy_patterns.items():
            match = pattern.match(text)
            if match:
                components = {
                    'level': level,
                    'title': match.groups()[-1],  # Sidste gruppe er altid titlen
                    'section_a': match.group(1) if len(match.groups()) >= 1 else '',
                    'section_b': match.group(2) if len(match.groups()) >= 2 else '',
                    'section_c': match.group(3) if len(match.groups()) >= 3 else '',
                    'section_d': match.group(4) if len(match.groups()) >= 4 else '',
                    'section_e': match.group(5) if len(match.groups()) >= 5 else ''
                }
                
                # Byg section_path
                path_parts = []
                for comp in ['section_a', 'section_b', 'section_c', 'section_d', 'section_e']:
                    if components[comp]:
                        path_parts.append(components[comp])
                    else:
                        break
                
                components['section_path'] = '.'.join(path_parts)
                return components
        
        return {'level': 0, 'title': '', 'section_path': ''}
    
    def detect_special_content(self, text: str) -> str:
        """Detekterer specielt indhold som eksempler, bemærkninger etc."""
        text_lower = text.lower()
        
        for content_type, pattern in self.special_content_patterns.items():
            if pattern.search(text):
                return content_type
        
        return 'normal'
    
    def extract_references(self, text: str) -> Dict:
        """Udtrækker JV og dom-referencer"""
        jv_refs = []
        dom_refs = []
        
        # JV referencer
        for pattern in self.jv_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            jv_refs.extend(matches)
        
        # Dom referencer
        for pattern in self.dom_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            dom_refs.extend(matches)
        
        return {
            'jv_references': list(set(jv_refs)),  # Fjern dubletter
            'dom_references': list(set(dom_refs))
        }
    
    def determine_chunk_size(self, hierarchy_level: int) -> tuple:
        """Bestemmer optimal chunk-størrelse baseret på hierarkisk niveau"""
        size_mapping = {
            0: (2000, 4000),  # Dokument-root
            1: (2000, 4000),  # Hovedafsnit
            2: (1500, 3000),  # Underafsnit
            3: (1000, 2000),  # Kapitler
            4: (800, 1500),   # Underkapitler
            5: (500, 1000)    # Detaljerede sektioner
        }
        return size_mapping.get(hierarchy_level, (500, 1000))
    
    def generate_keywords(self, text: str, hierarchy_info: Dict) -> List[str]:
        """Genererer keywords baseret på indhold og hierarki"""
        keywords = []
        
        # Hierarkiske keywords
        if hierarchy_info.get('section_a'):
            section_mapping = {
                'C': ['personbeskatning', 'indkomstskat', 'personer'],
                'D': ['selskabsbeskatning', 'selskaber', 'juridiske_personer'],
                'E': ['indkomstopgørelse', 'indkomst', 'opgørelse'],
                'F': ['arbejdsmarkedsbidrag', 'am-bidrag', 'bidrag']
            }
            section_keywords = section_mapping.get(hierarchy_info['section_a'], [])
            keywords.extend(section_keywords)
        
        # Indholdsbaserede keywords
        text_lower = text.lower()
        keyword_patterns = {
            'skat': ['skat', 'beskatning', 'skattemæssig'],
            'indkomst': ['indkomst', 'indtægt', 'løn'],
            'fradrag': ['fradrag', 'udgift', 'omkostning'],
            'aktie': ['aktie', 'værdipapir', 'investering'],
            'ejendom': ['ejendom', 'fast_ejendom', 'bolig']
        }
        
        for key, related_words in keyword_patterns.items():
            if key in text_lower:
                keywords.extend(related_words)
        
        return list(set(keywords))  # Fjern dubletter
    
    def extract_entities(self, text: str) -> List[str]:
        """Udtrækker navngivne entiteter fra teksten"""
        entities = []
        
        # Paragraf-referencer
        para_pattern = r'§\s*\d+[A-Za-z]*(?:\s+stk\.\s*\d+)?'
        para_matches = re.findall(para_pattern, text)
        entities.extend(para_matches)
        
        # Lovhenvisninger
        law_pattern = r'(?:ligningsloven|kildeskatteloven|personskatteloven|selskabsskatteloven)'
        law_matches = re.findall(law_pattern, text, re.IGNORECASE)
        entities.extend(law_matches)
        
        # Beløb og procenter
        amount_pattern = r'\d+(?:\.\d+)?\s*(?:kr\.|kroner|pct\.|procent)'
        amount_matches = re.findall(amount_pattern, text, re.IGNORECASE)
        entities.extend(amount_matches)
        
        return list(set(entities))
    
    def create_summary(self, content: str, hierarchy_info: Dict = None) -> str:
        """Skaber en kort sammenfatning"""
        if hierarchy_info and 'title' in hierarchy_info:
            title = hierarchy_info['title']
            # Brug første sætning af indholdet som sammenfatning
            first_sentence = re.split(r'[.!?]', content.strip())
            if first_sentence and len(first_sentence[0]) > 20:
                return f"{title}: {first_sentence[0].strip()}."
            else:
                return title
        else:
            # Brug første sætning
            first_sentence = re.split(r'[.!?]', content.strip())
            if first_sentence and len(first_sentence[0]) > 20:
                return first_sentence[0].strip() + "."
            else:
                return "Juridisk vejledning sektion."
    
    def create_table_chunk(self, table_element: Dict, table_count: int, current_hierarchy: Dict) -> Dict:
        """Opretter en chunk for en tabel"""
        table_text = table_element['text']
        references = self.extract_references(table_text)
        
        chunk = {
            'chunk_id': str(uuid.uuid4()),
            'type': 'jurv_table',
            'content': table_text,
            'text_for_embedding': f"Tabel {table_count}: {table_text}",
            
            # Dokument metadata
            'title': 'Den juridiske vejledning 2025-1',
            'document_type': 'juridisk_vejledning',
            'year': '2025',
            'version': '2025-1',
            'date': self.effective_from,
            'status': 'gældende',
            'effective_from': self.effective_from,
            'effective_to': self.effective_to,
            'law_version': 'JURV_2025_1',
            
            # Version filtering felter (KRITISK for multi-version support)
            'document_class': 'JURV2025Document',  # Weaviate klasse navn
            'version_priority': 1,  # Højere nummer = nyere version
            'supersedes_versions': [],  # Liste af ældre versioner denne erstatter
            'is_current_version': True,  # Om dette er den aktuelle version
            'version_group': 'jurv_2025',  # Gruppering af relaterede versioner
            
            # Hierarkisk information fra nuværende kontekst
            'hierarchy_level': current_hierarchy.get('level', 0),
            'section_path': current_hierarchy.get('section_path', ''),
            'section_title': current_hierarchy.get('title', ''),
            'heading': f"Tabel {table_count}",
            'section_a': current_hierarchy.get('section_a', ''),
            'section_b': current_hierarchy.get('section_b', ''),
            'section_c': current_hierarchy.get('section_c', ''),
            'section_d': current_hierarchy.get('section_d', ''),
            'section_e': current_hierarchy.get('section_e', ''),
            
            # Tabel-specifikke felter
            'is_table': True,
            'table_number': table_count,
            'table_rows': table_element.get('table_rows', 0),
            'table_columns': table_element.get('table_columns', 0),
            'special_content_type': 'table',
            
            # Referencer
            'jv_references': references['jv_references'],
            'dom_references': references['dom_references'],
            
            # RAG metadata
            'keywords': ['tabel', 'data', 'oversigt'],
            'entities': self.extract_entities(table_text),
            'topic': 'jurv_tabel',
            'rule_type': 'vejledning',
            'interpretation_flag': False,
            'summary': f"Tabel {table_count} med struktureret information."
        }
        
        return chunk
    
    def process_document(self, file_path: str) -> List[Dict]:
        """Behandler JURV2025 dokumentet og returnerer chunks"""
        print(f"📄 Behandler JURV2025: {file_path}")
        
        # Læs dokumentet
        doc = Document(file_path)
        
        # Kombiner paragraffer og tabeller i rækkefølge
        document_elements = self.extract_document_elements(doc)
        
        print(f"📊 Fandt {len(document_elements)} elementer (paragraffer + tabeller)")
        
        current_chunk_content = []
        current_hierarchy = None
        pending_special_content = []
        table_count = 0
        
        chunks = []
        
        for i, element in enumerate(document_elements):
            if i % 1000 == 0:
                print(f"  Behandler element {i}/{len(document_elements)}...")
            
            element_text = element['text']
            element_type = element['type']
            
            # Håndter tabeller separat
            if element_type == 'table':
                table_count += 1
                table_chunk = self.create_table_chunk(element, table_count, current_hierarchy or {})
                chunks.append(table_chunk)
                continue
            
            # Detekter hierarkisk niveau
            hierarchy_info = self.detect_hierarchy_level(element_text)
            
            # Hvis vi finder et nyt hierarkisk niveau
            if hierarchy_info['level'] > 0:
                # Gem nuværende chunk hvis der er indhold
                if current_chunk_content and current_hierarchy:
                    chunk = self.create_section_chunk(
                        current_chunk_content, 
                        current_hierarchy, 
                        pending_special_content
                    )
                    chunks.append(chunk)
                
                # Start ny chunk
                current_hierarchy = hierarchy_info
                current_chunk_content = [element_text]
                pending_special_content = []
            else:
                # Tilføj til nuværende chunk
                if current_hierarchy:
                    current_chunk_content.append(element_text)
                    
                    # Tjek for specielt indhold
                    special_type = self.detect_special_content(element_text)
                    if special_type != 'normal':
                        pending_special_content.append({
                            'type': special_type,
                            'content': element_text
                        })
                    
                    # Tjek chunk-størrelse
                    total_length = sum(len(text) for text in current_chunk_content)
                    min_size, max_size = self.determine_chunk_size(current_hierarchy['level'])
                    
                    if total_length >= max_size:
                        chunk = self.create_section_chunk(
                            current_chunk_content, 
                            current_hierarchy, 
                            pending_special_content
                        )
                        chunks.append(chunk)
                        
                        # Start ny chunk med samme hierarki
                        current_chunk_content = []
                        pending_special_content = []
                else:
                    # Hvis vi ikke har hierarki endnu, opret et standard
                    if not current_hierarchy:
                        current_hierarchy = {
                            'level': 0,
                            'title': 'Den juridiske vejledning 2025-1',
                            'section_path': '',
                            'section_a': '',
                            'section_b': '',
                            'section_c': '',
                            'section_d': '',
                            'section_e': ''
                        }
                    current_chunk_content.append(element_text)
        
        # Gem sidste chunk
        if current_chunk_content and current_hierarchy:
            chunk = self.create_section_chunk(
                current_chunk_content, 
                current_hierarchy, 
                pending_special_content
            )
            chunks.append(chunk)
        
        return chunks
    
    def create_section_chunk(self, content_list: List[str], hierarchy_info: Dict, special_content: List[Dict]) -> Dict:
        """Opretter en sektion-chunk"""
        content = '\n\n'.join(content_list)
        references = self.extract_references(content)
        
        # Bestem special content type
        special_types = [sc['type'] for sc in special_content]
        primary_special_type = special_types[0] if special_types else 'normal'
        
        chunk = {
            'chunk_id': str(uuid.uuid4()),
            'type': 'jurv_section',
            'content': content,
            'text_for_embedding': f"{hierarchy_info.get('title', '')}: {content}",
            
            # Dokument metadata
            'title': 'Den juridiske vejledning 2025-1',
            'document_type': 'juridisk_vejledning',
            'year': '2025',
            'version': '2025-1',
            'date': self.effective_from,
            'status': 'gældende',
            'effective_from': self.effective_from,
            'effective_to': self.effective_to,
            'law_version': 'JURV_2025_1',
            
            # Version filtering felter (KRITISK for multi-version support)
            'document_class': 'JURV2025Document',  # Weaviate klasse navn
            'version_priority': 1,  # Højere nummer = nyere version
            'supersedes_versions': [],  # Liste af ældre versioner denne erstatter
            'is_current_version': True,  # Om dette er den aktuelle version
            'version_group': 'jurv_2025',  # Gruppering af relaterede versioner
            
            # Hierarkisk information
            'hierarchy_level': hierarchy_info.get('level', 0),
            'section_path': hierarchy_info.get('section_path', ''),
            'section_title': hierarchy_info.get('title', ''),
            'heading': hierarchy_info.get('title', ''),
            'section_a': hierarchy_info.get('section_a', ''),
            'section_b': hierarchy_info.get('section_b', ''),
            'section_c': hierarchy_info.get('section_c', ''),
            'section_d': hierarchy_info.get('section_d', ''),
            'section_e': hierarchy_info.get('section_e', ''),
            
            # Ikke-tabel felter
            'is_table': False,
            'special_content_type': primary_special_type,
            
            # Referencer
            'jv_references': references['jv_references'],
            'dom_references': references['dom_references'],
            
            # RAG metadata
            'keywords': self.generate_keywords(content, hierarchy_info),
            'entities': self.extract_entities(content),
            'topic': f"jurv_{hierarchy_info.get('section_a', 'generelt').lower()}",
            'rule_type': 'vejledning',
            'interpretation_flag': len(references['dom_references']) > 0,  # Har domreferencer = kræver fortolkning
            'summary': self.create_summary(content, hierarchy_info)
        }
        
        return chunk
    
    def save_chunks(self, chunks: List[Dict], output_file: str):
        """Gemmer chunks til JSONL fil"""
        with open(output_file, 'w', encoding='utf-8') as f:
            for chunk in chunks:
                f.write(json.dumps(chunk, ensure_ascii=False) + '\n')
        
        print(f"💾 Gemt {len(chunks)} chunks til {output_file}")
    
    def print_statistics(self, chunks: List[Dict]):
        """Viser statistik over chunks"""
        print("\n📊 CHUNKING STATISTIK:")
        print("-" * 30)
        
        # Hierarkisk fordeling
        hierarchy_counts = {}
        table_count = 0
        for chunk in chunks:
            if chunk.get('is_table', False):
                table_count += 1
            else:
                level = chunk.get('hierarchy_level', 0)
                hierarchy_counts[level] = hierarchy_counts.get(level, 0) + 1
        
        for level in sorted(hierarchy_counts.keys()):
            print(f"  Niveau {level}: {hierarchy_counts[level]} chunks")
        
        if table_count > 0:
            print(f"  Tabeller: {table_count} chunks")
        
        # Størrelse statistik
        sizes = [len(chunk.get('content', '')) for chunk in chunks]
        print(f"\n📏 STØRRELSE STATISTIK:")
        print(f"  Gennemsnitlig størrelse: {sum(sizes) / len(sizes):.0f} karakterer")
        print(f"  Mindste chunk: {min(sizes)} karakterer")
        print(f"  Største chunk: {max(sizes)} karakterer")
        
        # Reference statistik
        total_dom_refs = sum(len(chunk.get('dom_references', [])) for chunk in chunks)
        total_jv_refs = sum(len(chunk.get('jv_references', [])) for chunk in chunks)
        print(f"\n🔗 REFERENCE STATISTIK:")
        print(f"  Domreferencer: {total_dom_refs}")
        print(f"  JV-referencer: {total_jv_refs}")

def find_jurv_files(input_dir: str) -> List[Path]:
    """Finder JURV filer i input-mappen"""
    input_path = Path(input_dir)
    
    if not input_path.exists():
        print(f"❌ Input-mappe ikke fundet: {input_dir}")
        return []
    
    # Søg efter JURV filer
    jurv_patterns = [
        "*JURV*.docx",
        "*juridisk*vejledning*.docx", 
        "*DJV*.docx"
    ]
    
    jurv_files = []
    for pattern in jurv_patterns:
        jurv_files.extend(input_path.glob(pattern))
    
    # Fjern dubletter
    jurv_files = list(set(jurv_files))
    
    return jurv_files

def main():
    """Hovedfunktion"""
    parser = argparse.ArgumentParser(description="JURV2025 Chunker - Behandler Den Juridiske Vejledning")
    parser.add_argument("--input-dir", "-i", default=INPUT_DIR, help=f"Input mappe (default: {INPUT_DIR})")
    parser.add_argument("--output-dir", "-o", default=OUTPUT_DIR, help=f"Output mappe (default: {OUTPUT_DIR})")
    parser.add_argument("--file", "-f", help="Specifik fil at behandle (ignorerer input-mappe)")
    
    args = parser.parse_args()
    
    print("🚀 JURV2025 CHUNKER STARTER")
    print("=" * 50)
    
    # Opret output-mappe hvis den ikke eksisterer
    output_path = Path(args.output_dir)
    output_path.mkdir(exist_ok=True)
    print(f"📁 Output-mappe: {output_path.absolute()}")
    
    # Initialiser chunker
    chunker = JURV2025Chunker()
    
    # Find filer at behandle
    if args.file:
        # Specifik fil angivet
        input_files = [Path(args.file)]
        print(f"📄 Behandler specifik fil: {args.file}")
    else:
        # Søg i input-mappe
        print(f"📂 Søger efter JURV filer i: {args.input_dir}")
        input_files = find_jurv_files(args.input_dir)
        
        if not input_files:
            print(f"❌ Ingen JURV filer fundet i {args.input_dir}")
            print("💡 Forventede filnavne: *JURV*.docx, *juridisk*vejledning*.docx, *DJV*.docx")
            return
        
        print(f"📊 Fandt {len(input_files)} JURV fil(er):")
        for file in input_files:
            print(f"  - {file.name}")
    
    # Behandl hver fil
    total_chunks = 0
    start_time = time.time()
    
    for input_file in input_files:
        if not input_file.exists():
            print(f"❌ Fil ikke fundet: {input_file}")
            continue
        
        print(f"\n📄 Behandler: {input_file.name}")
        
        try:
            # Proces dokumentet
            chunks = chunker.process_document(str(input_file))
            
            if chunks:
                # Generer output-filnavn
                output_filename = f"{input_file.stem}_chunks.jsonl"
                output_file = output_path / output_filename
                
                # Gem chunks
                chunker.save_chunks(chunks, str(output_file))
                
                # Vis statistik
                chunker.print_statistics(chunks)
                
                total_chunks += len(chunks)
                print(f"✅ Behandlet: {input_file.name} → {len(chunks)} chunks")
            else:
                print(f"⚠️  Ingen chunks oprettet for: {input_file.name}")
                
        except Exception as e:
            print(f"❌ Fejl ved behandling af {input_file.name}: {e}")
            import traceback
            traceback.print_exc()
    
    end_time = time.time()
    processing_time = end_time - start_time
    
    print(f"\n✅ JURV2025 CHUNKING FULDFØRT!")
    print("=" * 50)
    print(f"📊 Behandlede filer: {len(input_files)}")
    print(f"📦 Total chunks: {total_chunks}")
    print(f"⏱️  Behandlingstid: {processing_time:.1f} sekunder")
    print(f"📁 Output-mappe: {output_path.absolute()}")

if __name__ == "__main__":
    main() 