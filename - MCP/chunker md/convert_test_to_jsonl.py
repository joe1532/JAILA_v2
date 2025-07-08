#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Konverter test resultater til JSONL format for individuel chunk verification
"""

import json
from pathlib import Path

def convert_test_to_jsonl():
    """Konverter test JSON til JSONL format"""
    
    # Læs test resultaterne
    test_file = Path("test_results/Kildeskatteloven (2025-04-11 nr. 460)_empty_headers_markdown_test.json")
    output_file = Path("test_results/Kildeskatteloven (2025-04-11 nr. 460)_empty_headers_chunks_test.jsonl")
    
    if not test_file.exists():
        print("❌ Test fil ikke fundet!")
        return
    
    with open(test_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"📄 Konverterer {data['total_chunks']} chunks til JSONL format...")
    
    # Opretter JSONL fil
    with open(output_file, 'w', encoding='utf-8') as f:
        for i, chunk in enumerate(data['chunks']):
            # Tilføj chunk index og metadata
            jsonl_chunk = {
                "chunk_index": i,
                "source_file": data['source_file'],
                "header_level": chunk['header_level'],
                "header_text": chunk['header_text'],
                "content_length": chunk['content_length'],
                "line_range": chunk['line_range'],
                "hierarchy_path": chunk['hierarchy_path'],
                "hierarchy_display": " → ".join(chunk['hierarchy_path']),
                "chunk_type": chunk['chunk_type'],
                "section_info": chunk['section_info'],
                "note_references_count": chunk['note_references_count'],
                "content_preview": chunk['content_preview']
            }
            
            # Skriv som JSON linje
            f.write(json.dumps(jsonl_chunk, ensure_ascii=False) + '\n')
    
    print(f"✅ JSONL fil oprettet: {output_file}")
    print(f"📊 {data['total_chunks']} chunks konverteret")
    print()
    
    # Vis chunk type statistikker
    print("📈 **CHUNK TYPE STATISTIKKER:**")
    for chunk_type, count in data['chunk_types'].items():
        percentage = (count / data['total_chunks']) * 100
        print(f"   {chunk_type:12} : {count:3} chunks ({percentage:5.1f}%)")
    print()
    
    # Vis første få linjer som eksempel
    print("📝 **FØRSTE 3 JSONL LINJER (eksempel):**")
    print("-" * 80)
    
    with open(output_file, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= 3:
                break
            chunk = json.loads(line)
            print(f"**Linje {i+1}:**")
            print(f"   Type: {chunk['chunk_type']}")
            print(f"   Level: {chunk['header_level']}")
            print(f"   Header: {chunk['header_text'][:60]}...")
            print(f"   Hierarki: {chunk['hierarchy_display']}")
            print(f"   Content: {chunk['content_length']} chars")
            print()
    
    print(f"📁 Fuld JSONL fil gemt som: {output_file}")
    print("🔍 Du kan nu verificere individuelle chunks med:")
    print(f"   head -n 5 '{output_file}' | jq .")
    print(f"   cat '{output_file}' | jq '.chunk_type' | sort | uniq -c")
    print(f"   cat '{output_file}' | jq 'select(.chunk_type == \"paragraf\")' | head -3")

if __name__ == "__main__":
    convert_test_to_jsonl() 