#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Konverteringsscript til at parse Ligningsloven markdown og konvertere til JSON format
for graph retriever systemet.

Bruger GPT-4o-2024-08-06 som specificeret.
"""

import re
import json
from typing import List, Dict, Any

def parse_ligningsloven_markdown(file_path: str) -> List[Dict[str, Any]]:
    """
    Parser Ligningsloven markdown fil og konverterer til paragraph format
    
    Args:
        file_path: Sti til markdown filen
    
    Returns:
        Liste af paragraph dictionaries i det korrekte format
    """
    
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    paragraphs = []
    
    # Split på paragraf markers (§)
    sections = re.split(r'§\s*(\d+[A-Z]*(?:\s+[A-Z])*)\.\s*', content)
    
    # sections[0] er introduktionstekst før første paragraf
    # sections[1] er første paragraf nummer
    # sections[2] er første paragraf indhold
    # sections[3] er anden paragraf nummer, osv.
    
    for i in range(1, len(sections), 2):
        if i + 1 >= len(sections):
            break
            
        para_num = sections[i].strip()
        para_content = sections[i + 1].strip()
        
        # Skip tomme eller meget korte sektioner
        if len(para_content) < 10:
            continue
        
        # Clean up content - fjern ekstra whitespace
        para_content = re.sub(r'\n\s*\n', '\n\n', para_content)
        para_content = re.sub(r'\s+', ' ', para_content)
        
        # Extract first sentence or first line as title
        title_match = re.match(r'^([^.]+\.)', para_content)
        title = title_match.group(1).strip() if title_match else f"Paragraf {para_num}"
        
        # Determine chapter based on paragraph number
        chapter = get_chapter_for_paragraph(para_num)
        
        paragraph = {
            'id': f'§{para_num}',
            'content': para_content,
            'metadata': {
                'chapter': chapter,
                'section': chapter,
                'title': title,
                'law_name': 'Ligningsloven',
                'paragraph_number': para_num
            }
        }
        
        paragraphs.append(paragraph)
    
    print(f"✅ Parsed {len(paragraphs)} paragraphs from {file_path}")
    return paragraphs

def get_chapter_for_paragraph(para_num: str) -> str:
    """
    Bestem hvilket kapitel en paragraf tilhører baseret på paragraph nummer
    
    Ligningsloven struktur:
    §1-§3: Kapitel 1 (Skattepligt og grundlæggende regler)
    §4-§14: Kapitel 2 (Indkomstopgørelse og fradrag)  
    §15-§25: Kapitel 3 (Særlige bestemmelser)
    §26-§33: Kapitel 4 (Administration og kontrol)
    """
    
    # Extract numeric part
    num_match = re.match(r'(\d+)', para_num)
    if not num_match:
        return "Ukendt kapitel"
    
    num = int(num_match.group(1))
    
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

def save_paragraphs_json(paragraphs: List[Dict[str, Any]], output_file: str):
    """Gem paragraphs i JSON format"""
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(paragraphs, f, ensure_ascii=False, indent=2)
    
    print(f"💾 Saved {len(paragraphs)} paragraphs to {output_file}")

def print_statistics(paragraphs: List[Dict[str, Any]]):
    """Print statistikker om parsed data"""
    
    print("\n📊 PARSING STATISTIKKER:")
    print(f"Total paragraffer: {len(paragraphs)}")
    
    # Chapter distribution
    chapters = {}
    for p in paragraphs:
        chapter = p['metadata']['chapter']
        chapters[chapter] = chapters.get(chapter, 0) + 1
    
    print("\n📋 Kapitel fordeling:")
    for chapter, count in sorted(chapters.items()):
        print(f"  {chapter}: {count} paragraffer")
    
    # Content length statistics
    lengths = [len(p['content']) for p in paragraphs]
    avg_length = sum(lengths) / len(lengths) if lengths else 0
    
    print(f"\n📝 Indhold statistikker:")
    print(f"  Gennemsnitlig paragraf længde: {avg_length:.0f} tegn")
    print(f"  Korteste paragraf: {min(lengths)} tegn")
    print(f"  Længste paragraf: {max(lengths)} tegn")

def validate_paragraph_format(paragraphs: List[Dict[str, Any]]) -> bool:
    """Validér at paragraphs er i korrekt format for graph retriever"""
    
    required_fields = ['id', 'content', 'metadata']
    required_metadata = ['chapter', 'section']
    
    for i, para in enumerate(paragraphs):
        # Check main fields
        for field in required_fields:
            if field not in para:
                print(f"❌ Paragraf {i}: Mangler field '{field}'")
                return False
        
        # Check metadata fields
        for field in required_metadata:
            if field not in para['metadata']:
                print(f"❌ Paragraf {i}: Mangler metadata field '{field}'")
                return False
        
        # Validate ID format
        if not re.match(r'^§\d+[A-Z]*$', para['id']):
            print(f"❌ Paragraf {i}: Ugyldigt ID format '{para['id']}'")
            return False
    
    print("✅ Alle paragraffer har korrekt format")
    return True

if __name__ == "__main__":
    input_file = "JAILA/graph retriever/Bekendtgørelse af lov om påligningen af indkomstskat til staten_with_yaml.md"
    output_file = "ligningsloven_paragraphs.json"
    
    # Parse markdown file
    paragraphs = parse_ligningsloven_markdown(input_file)
    
    # Validate format
    if validate_paragraph_format(paragraphs):
        # Save to JSON
        save_paragraphs_json(paragraphs, output_file)
        
        # Print statistics
        print_statistics(paragraphs)
        
        print(f"\n🎯 KLAR TIL GRAPH RETRIEVER TEST!")
        print(f"   Input file: {input_file}")
        print(f"   Output file: {output_file}")
        print(f"   Paragraphs: {len(paragraphs)}")
        print(f"   Format: JSON (GPT-4o-2024-08-06 kompatibel)")
        
    else:
        print("❌ Validation fejlede - tjek format") 