#!/usr/bin/env python3
"""
Convert Ligningsloven markdown file to JSON format for GPT-4o graph building.
"""

import re
import json
from typing import List, Dict, Any

def parse_ligningsloven_markdown(file_path: str) -> List[Dict[str, Any]]:
    """Parse the Ligningsloven markdown file into structured JSON format."""
    
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Split into sections based on paragraph markers (§)
    sections = re.split(r'\n(?=§\s*\d+[A-Z]*\.)', content)
    
    paragraphs = []
    current_chapter = "Kapitel 1 - Ligningsloven"  # Default chapter
    
    for i, section in enumerate(sections):
        if not section.strip():
            continue
            
        # Skip the first section if it's just the header
        if i == 0 and not section.strip().startswith('§'):
            continue
            
        # Extract paragraph number
        match = re.match(r'§\s*(\d+[A-Z]*)\.\s*(.*)', section, re.DOTALL)
        if not match:
            continue
            
        paragraph_number = match.group(1)
        paragraph_content = match.group(2).strip()
        
        # Clean up the content
        lines = paragraph_content.split('\n')
        clean_lines = []
        
        for line in lines:
            line = line.strip()
            if line:
                clean_lines.append(line)
        
        paragraph_text = ' '.join(clean_lines)
        
        # Skip if paragraph is too short or empty
        if len(paragraph_text) < 10:
            continue
        
        # Determine chapter based on paragraph content or number ranges
        chapter = determine_chapter(paragraph_number, paragraph_text)
        
        paragraph_data = {
            "id": f"§{paragraph_number}",
            "content": paragraph_text,
            "metadata": {
                "chapter": chapter,
                "section": f"§{paragraph_number}",
                "title": f"§{paragraph_number}",
                "law_name": "Ligningsloven",
                "paragraph_number": paragraph_number
            }
        }
        
        paragraphs.append(paragraph_data)
    
    return paragraphs

def determine_chapter(paragraph_number: str, content: str) -> str:
    """Determine chapter based on paragraph number and content."""
    
    # Extract numeric part for range checking
    num_match = re.match(r'(\d+)', paragraph_number)
    if not num_match:
        return "Kapitel 1 - Ligningsloven"
    
    num = int(num_match.group(1))
    
    # Define chapter ranges based on typical law structure
    if num <= 15:
        return "Kapitel 1 - Skattepligt og grundlæggende regler"
    elif num <= 30:
        return "Kapitel 2 - Indkomstopgørelse og fradrag"
    elif num <= 45:
        return "Kapitel 3 - Særlige regler"
    elif num <= 60:
        return "Kapitel 4 - Administrative bestemmelser"
    else:
        return "Kapitel 5 - Øvrige bestemmelser"

def save_paragraphs_to_json(paragraphs: List[Dict[str, Any]], output_file: str):
    """Save paragraphs to JSON file."""
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(paragraphs, f, ensure_ascii=False, indent=2)
    
    print(f"\nSaved {len(paragraphs)} paragraphs to {output_file}")
    
    # Print statistics
    chapter_counts = {}
    total_chars = 0
    
    for p in paragraphs:
        chapter = p['metadata']['chapter']
        chapter_counts[chapter] = chapter_counts.get(chapter, 0) + 1
        total_chars += len(p['content'])
    
    print(f"\nStatistics:")
    print(f"Total paragraphs: {len(paragraphs)}")
    print(f"Total characters: {total_chars:,}")
    print(f"Average paragraph length: {total_chars // len(paragraphs)} characters")
    
    print(f"\nChapter distribution:")
    for chapter, count in sorted(chapter_counts.items()):
        print(f"  {chapter}: {count} paragraphs")

def main():
    """Main function."""
    
    input_file = "JAILA/graph retriever/Ligningsloven (LBK nr 1162 af 01-09-2016).md"
    output_file = "ligningsloven_paragraphs.json"
    
    print("Parsing Ligningsloven markdown file...")
    paragraphs = parse_ligningsloven_markdown(input_file)
    
    if paragraphs:
        save_paragraphs_to_json(paragraphs, output_file)
        
        # Show first few paragraphs as example
        print(f"\nFirst 3 paragraphs as example:")
        for i, p in enumerate(paragraphs[:3]):
            print(f"\n{i+1}. {p['id']}: {p['content'][:100]}...")
    else:
        print("No paragraphs found!")

if __name__ == "__main__":
    main() 