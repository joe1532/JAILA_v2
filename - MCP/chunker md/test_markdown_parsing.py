#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test script for markdown parsing functionality
"""

import sys
import json
from pathlib import Path

# Import our parsing classes
from mcp_chunker import MarkdownLegalParser, MarkdownChunk

def test_markdown_parsing():
    """Test markdown parsing on Kildeskatteloven"""
    
    # Read the markdown file
    markdown_file = Path("input_empty_headers/Kildeskatteloven (2025-04-11 nr. 460)_empty_headers.md")
    
    if not markdown_file.exists():
        print(f"Error: File {markdown_file} not found")
        return
    
    print(f"📄 Testing markdown parsing on: {markdown_file.name}")
    print("=" * 80)
    
    # Read content
    with open(markdown_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Parse with our parser
    parser = MarkdownLegalParser()
    chunks = parser.parse_document(content)
    
    print(f"📊 **Parsing Results:**")
    print(f"   - Total chunks found: {len(chunks)}")
    print(f"   - File size: {len(content):,} characters")
    print()
    
    # Analyze chunk types
    chunk_types = {}
    for chunk in chunks:
        chunk_type = chunk.chunk_type
        if chunk_type not in chunk_types:
            chunk_types[chunk_type] = 0
        chunk_types[chunk_type] += 1
    
    print("📈 **Chunk Types Distribution:**")
    for chunk_type, count in sorted(chunk_types.items()):
        print(f"   - {chunk_type}: {count} chunks")
    print()
    
    # Show first few chunks with details
    print("📝 **First 10 Chunks (detailed):**")
    print("-" * 80)
    
    for i, chunk in enumerate(chunks[:10]):
        print(f"**Chunk {i+1}:**")
        print(f"   - Type: {chunk.chunk_type}")
        print(f"   - Header Level: {chunk.header_level}")
        print(f"   - Header Text: {chunk.header_text}")
        print(f"   - Hierarchy Path: {' → '.join(chunk.hierarchy_path)}")
        print(f"   - Section Info: {chunk.section_info}")
        print(f"   - Line Range: {chunk.line_start}-{chunk.line_end}")
        print(f"   - Content Length: {len(chunk.content)} chars")
        print(f"   - Note References: {len(chunk.note_references)} found")
        if chunk.content:
            preview = chunk.content[:100].replace('\n', ' ').strip()
            print(f"   - Content Preview: {preview}...")
        print()
    
    # Show hierarchy structure
    print("🌳 **Hierarchical Structure Analysis:**")
    print("-" * 80)
    
    hierarchy_analysis = analyze_hierarchy(chunks)
    for level, info in hierarchy_analysis.items():
        print(f"Level {level}: {info['count']} chunks")
        print(f"   - Examples: {', '.join(info['examples'][:5])}")
        print()
    
    # Test specific chunk types
    test_specific_chunks(chunks)
    
    # Save test results
    save_test_results(chunks, markdown_file.name)

def analyze_hierarchy(chunks):
    """Analyze hierarchical structure"""
    hierarchy_analysis = {}
    
    for chunk in chunks:
        level = chunk.header_level
        if level not in hierarchy_analysis:
            hierarchy_analysis[level] = {
                'count': 0,
                'examples': []
            }
        
        hierarchy_analysis[level]['count'] += 1
        if len(hierarchy_analysis[level]['examples']) < 10:
            hierarchy_analysis[level]['examples'].append(chunk.header_text)
    
    return hierarchy_analysis

def test_specific_chunks(chunks):
    """Test specific chunk types"""
    print("🔍 **Specific Chunk Type Tests:**")
    print("-" * 80)
    
    # Test paragraffer
    paragraffer = [c for c in chunks if c.chunk_type == "paragraf"]
    print(f"📋 Paragraffer found: {len(paragraffer)}")
    if paragraffer:
        print("   Examples:")
        for p in paragraffer[:3]:
            print(f"   - {p.header_text} (§{p.section_info.get('paragraf', 'N/A')})")
    print()
    
    # Test stykker
    stykker = [c for c in chunks if c.chunk_type == "stykke"]
    print(f"📋 Stykker found: {len(stykker)}")
    if stykker:
        print("   Examples:")
        for s in stykker[:3]:
            print(f"   - {s.header_text} (Stk.{s.section_info.get('stykke', 'N/A')})")
    print()
    
    # Test punkter
    punkter = [c for c in chunks if c.chunk_type == "punkt"]
    print(f"📋 Punkter found: {len(punkter)}")
    if punkter:
        print("   Examples:")
        for p in punkter[:3]:
            print(f"   - {p.header_text} (Nr.{p.section_info.get('nummer', 'N/A')})")
    print()
    
    # Test note references
    chunks_with_notes = [c for c in chunks if c.note_references]
    print(f"📋 Chunks with note references: {len(chunks_with_notes)}")
    if chunks_with_notes:
        print("   Examples:")
        for c in chunks_with_notes[:3]:
            notes = [ref['note_number'] for ref in c.note_references]
            print(f"   - {c.header_text}: Notes {notes}")
    print()

def save_test_results(chunks, filename):
    """Save test results to JSON"""
    output_file = Path("test_results") / f"{Path(filename).stem}_markdown_test.json"
    output_file.parent.mkdir(exist_ok=True)
    
    # Convert chunks to serializable format
    chunks_data = []
    for chunk in chunks:
        chunk_data = {
            "header_level": chunk.header_level,
            "header_text": chunk.header_text,
            "content_length": len(chunk.content),
            "line_range": [chunk.line_start, chunk.line_end],
            "hierarchy_path": chunk.hierarchy_path,
            "chunk_type": chunk.chunk_type,
            "section_info": chunk.section_info,
            "note_references_count": len(chunk.note_references),
            "content_preview": chunk.content[:200] if chunk.content else ""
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
    
    print(f"💾 Test results saved to: {output_file}")

if __name__ == "__main__":
    test_markdown_parsing() 