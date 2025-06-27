#!/usr/bin/env python3
"""
Detailed JURV schema compatibility test
"""

import json
import weaviate
from pathlib import Path

def main():
    print("🔍 DETAILED JURV SCHEMA TEST")
    print("=" * 40)
    
    # Get database schema
    try:
        client = weaviate.Client('http://localhost:8080')
        schema = client.schema.get()
        
        jurv_class = None
        for cls in schema.get('classes', []):
            if cls['class'] == 'JURVDocument':
                jurv_class = cls
                break
        
        if not jurv_class:
            print("❌ JURVDocument class not found")
            return
        
        print("✅ Found JURVDocument schema")
        print(f"📊 Database properties ({len(jurv_class['properties'])}):")
        
        db_properties = {}
        for prop in jurv_class['properties']:
            prop_name = prop['name']
            prop_type = prop['dataType']
            db_properties[prop_name] = prop_type
            print(f"  - {prop_name}: {prop_type}")
        
    except Exception as e:
        print(f"❌ Database error: {e}")
        return
    
    # Analyze chunk
    chunks_file = Path("output/JURV2025-1_C.F_R_DEF_20250207_chunks_FIXED.jsonl")
    
    if not chunks_file.exists():
        print(f"❌ Chunks file not found: {chunks_file}")
        return
    
    try:
        with open(chunks_file, 'r', encoding='utf-8') as f:
            first_line = f.readline()
            chunk = json.loads(first_line.strip())
        
        print(f"\n📦 Chunk properties ({len(chunk)}):")
        chunk_properties = {}
        for field, value in chunk.items():
            field_type = type(value).__name__
            chunk_properties[field] = field_type
            print(f"  - {field}: {field_type}")
    
    except Exception as e:
        print(f"❌ Chunk analysis error: {e}")
        return
    
    # Compare
    print(f"\n🔄 COMPARISON:")
    print("-" * 20)
    
    # Missing in chunks
    missing_in_chunks = set(db_properties.keys()) - set(chunk_properties.keys())
    if missing_in_chunks:
        print(f"❌ Missing in chunks ({len(missing_in_chunks)}):")
        for field in sorted(missing_in_chunks):
            print(f"  - {field} ({db_properties[field]})")
    
    # Missing in database
    missing_in_db = set(chunk_properties.keys()) - set(db_properties.keys())
    if missing_in_db:
        print(f"❌ Missing in database ({len(missing_in_db)}):")
        for field in sorted(missing_in_db):
            print(f"  - {field} ({chunk_properties[field]})")
    
    # Common fields
    common_fields = set(chunk_properties.keys()) & set(db_properties.keys())
    print(f"✅ Common fields ({len(common_fields)}):")
    for field in sorted(common_fields):
        print(f"  - {field}: {chunk_properties[field]} → {db_properties[field]}")

if __name__ == "__main__":
    main() 