#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Convert test results to JSONL format with FULL content
"""

import json
from pathlib import Path
from mcp_chunker import MarkdownLegalParser

def convert_test_to_jsonl_full():
    """Convert test results to JSONL format with full content"""
    
    # Read the markdown file
    markdown_file = Path("input_empty_headers/Kildeskatteloven (2025-04-11 nr. 460)_empty_headers.md")
    
    if not markdown_file.exists():
        print(f"Error: File {markdown_file} not found")
        return
    
    print(f"📄 Converting to JSONL with full content: {markdown_file.name}")
    print("=" * 80)
    
    # Read content and parse
    with open(markdown_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    parser = MarkdownLegalParser()
    chunks = parser.parse_document(content)
    
    print(f"📊 **Parsing Results:**")
    print(f"   - Total chunks found: {len(chunks)}")
    print(f"   - Original file size: {len(content):,} characters")
    print()
    
    # Calculate total content length
    total_content_length = sum(len(chunk.content) for chunk in chunks)
    print(f"   - Total content in chunks: {total_content_length:,} characters")
    print(f"   - Content preservation: {(total_content_length/len(content))*100:.1f}%")
    print()
    
    # Create output directory
    output_dir = Path("test_results")
    output_dir.mkdir(exist_ok=True)
    
    # Create JSONL file with full content
    jsonl_file = output_dir / f"{markdown_file.stem}_chunks_full.jsonl"
    
    with open(jsonl_file, 'w', encoding='utf-8') as f:
        for i, chunk in enumerate(chunks):
            chunk_data = {
                "chunk_index": i,
                "source_file": markdown_file.name,
                "header_level": chunk.header_level,
                "header_text": chunk.header_text,
                "full_content": chunk.content,  # FULD INDHOLD!
                "content_length": len(chunk.content),
                "line_range": [chunk.line_start, chunk.line_end],
                "hierarchy_path": chunk.hierarchy_path,
                "hierarchy_display": " → ".join(chunk.hierarchy_path),
                "chunk_type": chunk.chunk_type,
                "section_info": chunk.section_info,
                "note_references": [
                    {
                        "note_number": ref["note_number"],
                        "char_offset": ref["char_offset"],
                        "context": ref["context"]
                    }
                    for ref in chunk.note_references
                ],
                "note_references_count": len(chunk.note_references)
            }
            
            f.write(json.dumps(chunk_data, ensure_ascii=False) + '\n')
    
    print(f"💾 Full content JSONL saved to: {jsonl_file}")
    print(f"   - File size: {jsonl_file.stat().st_size:,} bytes")
    print()
    
    # Show statistics
    print("📊 **Content Statistics:**")
    chunk_types = {}
    for chunk in chunks:
        chunk_type = chunk.chunk_type
        if chunk_type not in chunk_types:
            chunk_types[chunk_type] = {'count': 0, 'total_length': 0}
        chunk_types[chunk_type]['count'] += 1
        chunk_types[chunk_type]['total_length'] += len(chunk.content)
    
    for chunk_type, stats in sorted(chunk_types.items()):
        avg_length = stats['total_length'] / stats['count']
        print(f"   - {chunk_type}: {stats['count']} chunks, avg {avg_length:.0f} chars")
    print()
    
    print("🔍 **Verification Commands:**")
    print(f"   # Count chunks by type:")
    print(f"   cat '{jsonl_file}' | jq '.chunk_type' | sort | uniq -c")
    print()
    print(f"   # Show longest chunks:")
    print(f"   cat '{jsonl_file}' | jq 'select(.content_length > 1000) | {{chunk_type, content_length, header_text}}' | head -5")
    print()
    print(f"   # Verify specific § 2, nr. 1 content:")
    print(f"   cat '{jsonl_file}' | jq 'select(.section_info.nummer == \"1\" and (.hierarchy_path | join(\" \") | contains(\"§\\t2.\"))) | {{content_length, full_content}}' | head -1")

if __name__ == "__main__":
    convert_test_to_jsonl_full() 