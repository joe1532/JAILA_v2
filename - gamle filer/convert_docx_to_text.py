#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Konverter DOCX lovbekendtgørelse til JSON format for graph retriever test
"""

import re
import json
from typing import List, Dict, Any

def read_docx_file(file_path: str) -> str:
    """
    Læs DOCX fil og konverter til plain text
    """
    try:
        # Try python-docx first
        from docx import Document
        doc = Document(file_path)
        text = []
        for paragraph in doc.paragraphs:
            if paragraph.text.strip():
                text.append(paragraph.text.strip())
        return '\n'.join(text)
    except ImportError:
        print("⚠️ python-docx ikke installeret. Prøver alternative metoder...")
        
        # Alternative: prøv at læse som ZIP (DOCX er ZIP format)
        import zipfile
        try:
            with zipfile.ZipFile(file_path, 'r') as zip_file:
                # Læs document.xml
                with zip_file.open('word/document.xml') as xml_file:
                    xml_content = xml_file.read().decode('utf-8')
                    
                # Simpel XML parsing til at finde tekst
                import xml.etree.ElementTree as ET
                root = ET.fromstring(xml_content)
                
                # Find alle text nodes
                text_nodes = []
                for elem in root.iter():
                    if elem.text:
                        text_nodes.append(elem.text.strip())
                
                return '\n'.join([t for t in text_nodes if t])
        except Exception as e:
            print(f"❌ Kunne ikke læse DOCX fil: {e}")
            return ""

def parse_law_from_docx(file_path: str) -> List[Dict[str, Any]]:
    """
    Parser lov fra DOCX fil og konverter til paragraph format
    """
    content = read_docx_file(file_path)
    
    if not content:
        print("❌ Kunne ikke læse indhold fra DOCX fil")
        return []
    
    print(f"📄 Læst {len(content)} tegn fra DOCX fil")
    
    # Find lovens navn fra indholdet
    law_name_match = re.search(r'lov(?:bekendtgørelse)?\s+(?:om|nr\.)\s+([^§\n]+)', content, re.IGNORECASE)
    law_name = law_name_match.group(1).strip() if law_name_match else "Ukendt lov"
    
    print(f"📋 Detekteret lov: {law_name}")
    
    paragraphs = []
    
    # Split på paragraf markers (§)
    sections = re.split(r'§\s*(\d+[A-Z]*(?:\s+[A-Z])*)', content)
    
    for i in range(1, len(sections), 2):
        if i + 1 >= len(sections):
            break
            
        para_num = sections[i].strip()
        para_content = sections[i + 1].strip()
        
        # Skip tomme eller meget korte sektioner
        if len(para_content) < 10:
            continue
        
        # Clean up content
        para_content = re.sub(r'\s+', ' ', para_content)
        para_content = re.sub(r'^\.\s*', '', para_content)  # Fjern første punktum
        
        # Extract title (første sætning)
        title_match = re.match(r'^([^.]+\.)', para_content)
        title = title_match.group(1).strip() if title_match else f"Paragraf {para_num}"
        
        # Determine chapter
        chapter = get_chapter_for_paragraph(para_num, law_name)
        
        paragraph = {
            'id': f'§{para_num}',
            'content': para_content,
            'metadata': {
                'chapter': chapter,
                'section': chapter,
                'title': title,
                'law_name': law_name,
                'paragraph_number': para_num,
                'source': 'docx'
            }
        }
        
        paragraphs.append(paragraph)
    
    print(f"✅ Parsed {len(paragraphs)} paragraphs from DOCX")
    return paragraphs

def get_chapter_for_paragraph(para_num: str, law_name: str) -> str:
    """
    Bestem kapitel baseret på paragraf nummer og lovnavn
    """
    # Extract numeric part
    num_match = re.match(r'(\d+)', para_num)
    if not num_match:
        return "Ukendt kapitel"
    
    num = int(num_match.group(1))
    
    # Different laws have different structures
    if 'ligningslov' in law_name.lower():
        if 1 <= num <= 3:
            return "Kapitel 1 - Skattepligt og grundlæggende regler"
        elif 4 <= num <= 14:
            return "Kapitel 2 - Indkomstopgørelse og fradrag"
        elif 15 <= num <= 25:
            return "Kapitel 3 - Særlige bestemmelser"
        elif 26 <= num <= 33:
            return "Kapitel 4 - Administration og kontrol"
        else:
            return f"Kapitel 5+ - Øvrige bestemmelser (§{num}+)"
    
    # Generic chapter mapping
    if 1 <= num <= 10:
        return "Kapitel 1 - Grundlæggende bestemmelser"
    elif 11 <= num <= 20:
        return "Kapitel 2 - Almindelige regler"
    elif 21 <= num <= 30:
        return "Kapitel 3 - Særlige bestemmelser"
    else:
        return f"Kapitel 4+ - Øvrige bestemmelser (§{num}+)"

def analyze_docx_content(file_path: str):
    """
    Analysér DOCX fil for at se om den er egnet til test
    """
    content = read_docx_file(file_path)
    
    if not content:
        return False
    
    print(f"\n📊 DOCX ANALYSE:")
    print(f"   Total tegn: {len(content):,}")
    
    # Find paragraf markers
    paragraph_matches = re.findall(r'§\s*(\d+[A-Z]*)', content)
    print(f"   Paragraf markører fundet: {len(paragraph_matches)}")
    
    if paragraph_matches:
        print(f"   Første 10 paragraffer: {paragraph_matches[:10]}")
        
        # Check if there's actual content after paragraphs
        sections = re.split(r'§\s*(\d+[A-Z]*)', content)
        content_sections = [s for s in sections[2::2] if len(s.strip()) > 10]
        print(f"   Paragraffer med indhold: {len(content_sections)}")
        
        if content_sections:
            avg_length = sum(len(s) for s in content_sections) / len(content_sections)
            print(f"   Gennemsnitlig paragraf længde: {avg_length:.0f} tegn")
            
            print(f"\n📝 Eksempel paragraf indhold:")
            print(f"   {content_sections[0][:200]}...")
            
            return True
    
    return False

def main():
    file_path = "graph_retriever/lovbekendtgorelse-202_185d182f5e58007e5c36ffe0c1b136e839799231_8084b18bbd83e5f7.docx"
    
    print("🔍 ANALYSERING AF DOCX FIL TIL GRAPH RETRIEVER TEST")
    print("="*60)
    
    # Først analysér om filen er egnet
    if analyze_docx_content(file_path):
        print("\n✅ DOCX filen ser ud til at være egnet til test!")
        
        # Parse til JSON format
        paragraphs = parse_law_from_docx(file_path)
        
        if paragraphs:
            # Gem til JSON
            output_file = "law_from_docx.json"
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(paragraphs, f, ensure_ascii=False, indent=2)
            
            print(f"\n💾 Gemt {len(paragraphs)} paragraffer til {output_file}")
            
            # Print statistikker
            chapters = {}
            for p in paragraphs:
                chapter = p['metadata']['chapter']
                chapters[chapter] = chapters.get(chapter, 0) + 1
            
            print(f"\n📋 Kapitel fordeling:")
            for chapter, count in sorted(chapters.items()):
                print(f"   {chapter}: {count} paragraffer")
            
            print(f"\n🎯 KLAR TIL GRAPH RETRIEVER TEST!")
            print(f"   Format: JSON (GPT-4o-2024-08-06 kompatibel)")
            print(f"   Fil: {output_file}")
            print(f"   Paragraffer: {len(paragraphs)}")
            
        else:
            print("❌ Kunne ikke parse paragraffer fra DOCX")
    else:
        print("❌ DOCX filen er ikke egnet til test")

if __name__ == "__main__":
    main() 