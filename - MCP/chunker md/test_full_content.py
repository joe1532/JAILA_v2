#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test script for at verificere at alt indhold bevares korrekt i markdown parsing
"""

import sys
import json
from pathlib import Path

# Import our parsing classes
from mcp_chunker import MarkdownLegalParser, MarkdownChunk

def test_full_content_preservation():
    """Test at alt indhold bevares korrekt"""
    
    # Read the markdown file
    markdown_file = Path("input_empty_headers/Kildeskatteloven (2025-04-11 nr. 460)_empty_headers.md")
    
    if not markdown_file.exists():
        print(f"Error: File {markdown_file} not found")
        return
    
    print(f"📄 Testing full content preservation on: {markdown_file.name}")
    print("=" * 80)
    
    # Read content
    with open(markdown_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Parse with our parser
    parser = MarkdownLegalParser()
    chunks = parser.parse_document(content)
    
    print(f"📊 **Parsing Results:**")
    print(f"   - Total chunks found: {len(chunks)}")
    print(f"   - Original file size: {len(content):,} characters")
    print()
    
    # Test specific chunks with known long content
    test_long_chunks(chunks)
    
    # Test a specific paragraph with known issues
    test_paragraph_2_chunk_1(chunks)
    
    # Save full content results
    save_full_content_results(chunks, markdown_file.name)

def test_long_chunks(chunks):
    """Test chunks with long content"""
    print("🔍 **Long Chunks Test (>500 chars):**")
    print("-" * 80)
    
    long_chunks = [c for c in chunks if len(c.content) > 500]
    print(f"Found {len(long_chunks)} chunks with >500 characters")
    print()
    
    for i, chunk in enumerate(long_chunks[:3]):
        print(f"**Long Chunk {i+1}:**")
        print(f"   - Type: {chunk.chunk_type}")
        print(f"   - Header Level: {chunk.header_level}")
        print(f"   - Content Length: {len(chunk.content)} chars")
        print(f"   - Line Range: {chunk.line_start}-{chunk.line_end}")
        print(f"   - Hierarchy: {' → '.join(chunk.hierarchy_path)}")
        print(f"   - Header Text: {chunk.header_text[:100]}...")
        print(f"   - Full Content:")
        print(f"     {chunk.content}")
        print()
        print("-" * 60)
        print()

def test_paragraph_2_chunk_1(chunks):
    """Test specific § 2 chunk 1 som vi ved har langt indhold"""
    print("🔍 **Specific § 2, nr. 1 Test:**")
    print("-" * 80)
    
    # Find § 2, nr. 1 chunk
    target_chunk = None
    for chunk in chunks:
        if (chunk.chunk_type == "punkt" and 
            chunk.section_info.get('nummer') == '1' and
            '§\t2.' in str(chunk.hierarchy_path)):
            target_chunk = chunk
            break
    
    if target_chunk:
        print(f"✅ Found § 2, nr. 1 chunk:")
        print(f"   - Content Length: {len(target_chunk.content)} chars")
        print(f"   - Line Range: {target_chunk.line_start}-{target_chunk.line_end}")
        print(f"   - Note References: {len(target_chunk.note_references)}")
        print(f"   - Header Text: {target_chunk.header_text}")
        print()
        print("   **Full Content:**")
        print(f"   {target_chunk.content}")
        print()
        print("   **Note References:**")
        for ref in target_chunk.note_references:
            print(f"   - Note {ref['note_number']} at char {ref['char_offset']}")
        print()
    else:
        print("❌ Could not find § 2, nr. 1 chunk")

def save_full_content_results(chunks, filename):
    """Save full content results to JSON"""
    output_file = Path("test_results") / f"{Path(filename).stem}_full_content_test.json"
    output_file.parent.mkdir(exist_ok=True)
    
    # Convert chunks to serializable format with FULL content
    chunks_data = []
    for chunk in chunks:
        chunk_data = {
            "chunk_index": len(chunks_data),
            "header_level": chunk.header_level,
            "header_text": chunk.header_text,
            "full_content": chunk.content,  # Dette er det vigtige!
            "content_length": len(chunk.content),
            "line_range": [chunk.line_start, chunk.line_end],
            "hierarchy_path": chunk.hierarchy_path,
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
        chunks_data.append(chunk_data)
    
    test_results = {
        "source_file": filename,
        "total_chunks": len(chunks),
        "chunk_types": {},
        "chunks": chunks_data
    }
    
    # Add chunk type counts
    for chunk in chunks:
        chunk_type = chunk.chunk_type
        if chunk_type not in test_results["chunk_types"]:
            test_results["chunk_types"][chunk_type] = 0
        test_results["chunk_types"][chunk_type] += 1
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(test_results, f, indent=2, ensure_ascii=False)
    
    print(f"💾 Full content results saved to: {output_file}")
    
    # Create a JSONL version with full content
    jsonl_file = Path("test_results") / f"{Path(filename).stem}_full_content_chunks.jsonl"
    
    with open(jsonl_file, 'w', encoding='utf-8') as f:
        for chunk_data in chunks_data:
            # Add display hierarchy for readability
            chunk_data["hierarchy_display"] = " → ".join(chunk_data["hierarchy_path"])
            f.write(json.dumps(chunk_data, ensure_ascii=False) + '\n')
    
    print(f"💾 Full content JSONL saved to: {jsonl_file}")
    print()
    print("🔍 **Test Commands:**")
    print(f"   # Check § 2, nr. 1 content:")
    print(f"   cat '{jsonl_file}' | jq 'select(.section_info.nummer == \"1\" and (.hierarchy_path | join(\" \") | contains(\"§\t2.\"))) | .full_content'")
    print()
    print(f"   # Check all chunks with >1000 chars:")
    print(f"   cat '{jsonl_file}' | jq 'select(.content_length > 1000) | {{chunk_type, content_length, header_text}}'")
    print()
    print(f"   # Show chunk types and sizes:")
    print(f"   cat '{jsonl_file}' | jq '{{chunk_type, content_length}}' | sort")

if __name__ == "__main__":
    test_full_content_preservation() 