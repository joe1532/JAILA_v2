#!/usr/bin/env python3
import json
import sys

def analyze_chunks():
    """Analyze the current chunks and identify issues"""
    
    # Read the output file
    chunks = []
    try:
        with open("output/Kildeskatteloven (2025-04-11 nr. 460)_with_markdown_chunks.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    chunks.append(json.loads(line))
    except FileNotFoundError:
        print("Output file not found!")
        return
    
    print("=== ANALYSIS OF CURRENT CHUNKS ===\n")
    
    # Issue 1: Check chunk_id placement
    print("1. CHUNK_ID PLACEMENT:")
    chunk_id_issues = 0
    for i, chunk in enumerate(chunks):
        if chunk.get("type") != "notes":  # Only check paragraph chunks
            if "chunk_id" not in chunk:
                print(f"   - Chunk {i+1}: Missing chunk_id at top level")
                chunk_id_issues += 1
            elif chunk.get("chunk_id") and "metadata" in chunk and isinstance(chunk["metadata"], dict) and "chunk_id" in chunk["metadata"]:
                if chunk["chunk_id"] != chunk["metadata"]["chunk_id"]:
                    print(f"   - Chunk {i+1}: chunk_id mismatch between top level and metadata")
                    chunk_id_issues += 1
    
    if chunk_id_issues == 0:
        print("   ✅ All paragraph chunks have chunk_id at top level")
    else:
        print(f"   ❌ Found {chunk_id_issues} chunk_id issues")
    
    # Issue 2: Check first chunk content
    print("\n2. FIRST CHUNK CONTENT:")
    if chunks:
        first_chunk = chunks[0]
        expected_text = "Pligt til at svare indkomstskat til staten i overensstemmelse med reglerne i denne lov påhviler:"
        main_rule = first_chunk.get("main_rule", "")
        
        print(f"   Expected: '{expected_text}'")
        print(f"   Actual:   '{main_rule}'")
        
        if expected_text.lower() in main_rule.lower():
            print("   ✅ First chunk contains expected text")
        else:
            print("   ❌ First chunk does NOT contain expected text")
            
        # Check section
        section = first_chunk.get("section", "")
        print(f"   Section:  '{section}'")
        if section == "§ 1":
            print("   ✅ Section is correct")
        else:
            print("   ❌ Section should be '§ 1'")
    
    # Issue 3: Check subsection field
    print("\n3. SUBSECTION FIELD:")
    empty_subsections = 0
    non_empty_subsections = 0
    for chunk in chunks:
        if chunk.get("type") != "notes":  # Only check paragraph chunks
            subsection = chunk.get("subsection", "")
            if subsection == "":
                empty_subsections += 1
            else:
                non_empty_subsections += 1
                print(f"   - Non-empty subsection: '{subsection}' in section '{chunk.get('section', '')}'")
    
    print(f"   Empty subsections: {empty_subsections}")
    print(f"   Non-empty subsections: {non_empty_subsections}")
    
    if non_empty_subsections == 0:
        print("   ✅ All subsections are empty (as intended)")
    else:
        print("   ❓ Some subsections are not empty")
    
    # Issue 4: General statistics
    print("\n4. GENERAL STATISTICS:")
    paragraph_chunks = [c for c in chunks if c.get("type") != "notes"]
    note_chunks = [c for c in chunks if c.get("type") == "notes"]
    
    print(f"   Total chunks: {len(chunks)}")
    print(f"   Paragraph chunks: {len(paragraph_chunks)}")
    print(f"   Note chunks: {len(note_chunks)}")
    
    # Check note linking
    notes_with_links = 0
    notes_without_links = 0
    for note_chunk in note_chunks:
        referenced_by = note_chunk.get("referenced_by_chunks", [])
        if referenced_by:
            notes_with_links += 1
        else:
            notes_without_links += 1
    
    print(f"   Notes with links: {notes_with_links}")
    print(f"   Notes without links: {notes_without_links}")
    
    if notes_without_links == 0:
        print("   ✅ All notes are properly linked")
    else:
        print(f"   ❌ {notes_without_links} notes are not linked")

if __name__ == "__main__":
    analyze_chunks() 