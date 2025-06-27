#!/usr/bin/env python3
"""
Check DBO chunk format
"""

import json

def check_dbo_format():
    """Check if DBO chunks have correct format"""
    with open('output/Den nordiske dobbeltbeskatningsoverenskomst_dbo_chunks.jsonl', 'r', encoding='utf-8') as f:
        first_line = f.readline()
        chunk = json.loads(first_line)
    
    print("=== DBO CHUNK FORMAT CHECK ===")
    print(f"Chunk type: {chunk.get('type', 'MISSING')}")
    print(f"Chunk ID: {chunk.get('chunk_id', 'MISSING')}")
    
    print("\n=== AVAILABLE FIELDS ===")
    for key in sorted(chunk.keys()):
        value = chunk[key]
        if isinstance(value, str) and len(value) > 50:
            print(f"  - {key}: str ({len(value)} chars)")
        else:
            print(f"  - {key}: {type(value).__name__} = {value}")
    
    print("\n=== EMBEDDING TEXT CHECK ===")
    if 'embedding_text' in chunk:
        embedding_text = chunk['embedding_text']
        print(f"Length: {len(embedding_text)} chars")
        print(f"Preview: {embedding_text[:300]}...")
        
        # Check if it has LBKG structure
        if "PARAGRAF:" in embedding_text and "LOVTITEL:" in embedding_text:
            print("SUCCESS: Has LBKG-style structured embedding_text")
        else:
            print("WARNING: Missing LBKG structure")
    else:
        print("ERROR: Missing embedding_text field")
    
    print("\n=== METADATA CHECK ===")
    if 'metadata' in chunk:
        metadata = chunk['metadata']
        print(f"Metadata has {len(metadata)} fields:")
        for key, value in metadata.items():
            if isinstance(value, str) and len(value) > 50:
                print(f"  - {key}: str ({len(value)} chars)")
            elif isinstance(value, list):
                print(f"  - {key}: list with {len(value)} items")
            else:
                print(f"  - {key}: {type(value).__name__} = {value}")
        
        # Check for required LBKG fields
        required_fields = ['keywords', 'entities', 'summary', 'dom_references', 'jv_references']
        missing = [f for f in required_fields if f not in metadata]
        if missing:
            print(f"WARNING: Missing metadata fields: {missing}")
        else:
            print("SUCCESS: All required metadata fields present")
    else:
        print("ERROR: Missing metadata field")

if __name__ == "__main__":
    check_dbo_format() 