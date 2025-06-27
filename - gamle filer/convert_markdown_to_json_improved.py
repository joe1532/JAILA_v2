#!/usr/bin/env python3
"""
Improved parser for Ligningsloven markdown file with granular extraction.
Extracts paragraphs, stykker (stk.), and numre (nr.) as separate entities.
"""

import re
import json
from typing import List, Dict, Any

def extract_all_entities(file_path: str, include_content: bool = False) -> List[Dict[str, Any]]:
    """Parse the Ligningsloven markdown file into granular entities."""
    
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    entities = []
    current_chapter = "Ligningsloven"
    current_paragraph = None
    
    # Split into lines for detailed parsing
    lines = content.split('\n')
    current_content = []
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
            
        # Match paragraph start (§ X.) - now handles spaces between number and letter
        paragraph_match = re.match(r'§\s*(\d+(?:\s*[A-Z]+)*)\.\s*(.*)', line)
        if paragraph_match:
            # Save previous content if any
            if current_paragraph and current_content:
                entities.append({
                    "id": current_paragraph,
                    "content": '\n'.join(current_content) if include_content else "",
                    "metadata": {
                        "chapter": current_chapter,
                        "section": current_paragraph,
                        "title": current_paragraph,
                        "law_name": "Ligningsloven",
                        "paragraph_number": current_paragraph.replace('§', '').strip(),
                        "entity_type": "paragraph"
                    }
                })
            
            # Clean up paragraph ID by removing extra spaces
            paragraph_id = paragraph_match.group(1).replace(' ', '')
            current_paragraph = f"§{paragraph_id}"
            current_content = [paragraph_match.group(2)] if paragraph_match.group(2) else []
            continue
        
        # Match stykke (Stk. X.)
        stk_match = re.match(r'Stk\.\s*(\d+)\.\s*(.*)', line)
        if stk_match and current_paragraph:
            stk_id = f"{current_paragraph}, stk. {stk_match.group(1)}"
            stk_content = stk_match.group(2)
            
            entities.append({
                "id": stk_id,
                "content": stk_content if include_content else "",
                "metadata": {
                    "chapter": current_chapter,
                    "section": current_paragraph,
                    "title": stk_id,
                    "law_name": "Ligningsloven", 
                    "paragraph_number": current_paragraph.replace('§', '').strip(),
                    "stykke_number": stk_match.group(1),
                    "entity_type": "stykke",
                    "parent_paragraph": current_paragraph
                }
            })
            continue
            
        # Match numbered points (1), 2), etc.)
        nr_match = re.match(r'(\d+)\)\s*(.*)', line)
        if nr_match and current_paragraph:
            nr_id = f"{current_paragraph}, nr. {nr_match.group(1)}"
            nr_content = nr_match.group(2)
            
            entities.append({
                "id": nr_id,
                "content": nr_content if include_content else "",
                "metadata": {
                    "chapter": current_chapter,
                    "section": current_paragraph,
                    "title": nr_id,
                    "law_name": "Ligningsloven",
                    "paragraph_number": current_paragraph.replace('§', '').strip(),
                    "nummer": nr_match.group(1),
                    "entity_type": "nummer",
                    "parent_paragraph": current_paragraph
                }
            })
            continue
        
        # Add line to current content
        if current_paragraph:
            current_content.append(line)
    
    # Add the last paragraph
    if current_paragraph and current_content:
        entities.append({
            "id": current_paragraph,
            "content": '\n'.join(current_content) if include_content else "",
            "metadata": {
                "chapter": current_chapter,
                "section": current_paragraph,
                "title": current_paragraph,
                "law_name": "Ligningsloven",
                "paragraph_number": current_paragraph.replace('§', '').strip(),
                "entity_type": "paragraph"
            }
        })
    
    return entities

def main():
    print("LIGNINGSLOVEN IMPROVED PARSER")
    print("="*50)
    
    # Ask user about content inclusion
    print("\nSpørgsmål om indhold:")
    print("1. Med fuldt indhold (content) - bedre for relation identificering")
    print("2. Uden indhold (kun metadata) - hurtigere og billigere")
    
    choice = input("\nVælg option (1 eller 2): ").strip()
    include_content = choice == "1"
    
    content_msg = "med fuldt indhold" if include_content else "kun med metadata (ingen content)"
    print(f"\n📝 Parser kører {content_msg}...")
    
    # Parse the markdown file
    entities = extract_all_entities('JAILA/graph retriever/Ligningsloven (LBK nr 1162 af 01-09-2016).md', include_content)
    
    # Statistics
    paragraphs = [e for e in entities if e['metadata']['entity_type'] == 'paragraph']
    stykker = [e for e in entities if e['metadata']['entity_type'] == 'stykke']
    numre = [e for e in entities if e['metadata']['entity_type'] == 'nummer']
    
    print(f"\n📊 RESULTATER:")
    print(f"   📋 Paragraffer (§): {len(paragraphs)}")
    print(f"   📝 Stykker (stk.): {len(stykker)}")
    print(f"   🔢 Numre (nr.): {len(numre)}")
    print(f"   📦 Total enheder: {len(entities)}")
    
    if include_content:
        total_chars = sum(len(e['content']) for e in entities)
        print(f"   📖 Total karakterer: {total_chars:,}")
    
    # Save to files
    output_file = 'ligningsloven_granular_entities_fixed.json'
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(entities, f, ensure_ascii=False, indent=2)
    
    print(f"\n✅ Gemt til: {output_file}")
    
    # Show examples
    print(f"\n🔍 EKSEMPLER:")
    for entity_type in ['paragraph', 'stykke', 'nummer']:
        examples = [e for e in entities if e['metadata']['entity_type'] == entity_type][:3]
        if examples:
            print(f"\n{entity_type.upper()}:")
            for ex in examples:
                content_preview = f" - {ex['content'][:50]}..." if include_content and ex['content'] else ""
                print(f"   {ex['id']}{content_preview}")
    
    # Show paragraph list to verify §15P etc. are included
    print(f"\n📋 ALLE PARAGRAFFER:")
    paragraph_ids = [e['id'] for e in paragraphs]
    print(f"   {', '.join(paragraph_ids)}")

if __name__ == "__main__":
    main() 