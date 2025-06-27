#!/usr/bin/env python3
"""
Tjekker kompatibilitet mellem JURV2025 chunker output og Weaviate schema
"""

import json

def analyze_compatibility():
    """Analyserer kompatibilitet mellem chunker og schema"""
    
    # Definer forventet Weaviate schema felter
    weaviate_schema_fields = {
        # Grundlæggende identifikation
        'chunk_id': 'string',
        'type': 'string',
        
        # Indhold
        'content': 'text',
        'text_for_embedding': 'text',
        
        # Dokument metadata
        'title': 'string',
        'document_type': 'string',
        'year': 'string',
        'version': 'string',
        'date': 'string',
        'status': 'string',
        
        # Hierarkisk struktur
        'hierarchy_level': 'int',
        'section_path': 'string',
        'section_title': 'string',
        'heading': 'string',
        'section_a': 'string',
        'section_b': 'string',
        'section_c': 'string',
        'section_d': 'string',
        'section_e': 'string',
        
        # Tabel-specifikke felter
        'table_number': 'int',
        'table_rows': 'int',
        'table_columns': 'int',
        'is_table': 'boolean',
        'special_content_type': 'string',
        
        # Referencer
        'dom_references': 'string[]',
        'jv_references': 'string[]',
        
        # RAG metadata
        'keywords': 'string[]',
        'entities': 'string[]',
        'topic': 'string',
        'rule_type': 'string',
        'interpretation_flag': 'boolean',
        'summary': 'text'
    }
    
    print("🔍 ANALYSERER SCHEMA KOMPATIBILITET")
    print("=" * 50)
    
    # Analyser første chunk (sektion)
    section_chunk = None
    table_chunk = None
    
    with open('jurv2025_chunks.jsonl', 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i > 7000:  # Stop efter 7000 linjer
                break
                
            try:
                chunk = json.loads(line)
                
                if not section_chunk and chunk.get('type') == 'jurv_section':
                    section_chunk = chunk
                
                if not table_chunk and chunk.get('is_table', False):
                    table_chunk = chunk
                
                if section_chunk and table_chunk:
                    break
                    
            except json.JSONDecodeError:
                continue
    
    # Analyser sektion chunk
    if section_chunk:
        print("\n📋 SEKTION CHUNK ANALYSE:")
        print("-" * 30)
        analyze_chunk_compatibility(section_chunk, weaviate_schema_fields, "SEKTION")
    
    # Analyser tabel chunk
    if table_chunk:
        print("\n📊 TABEL CHUNK ANALYSE:")
        print("-" * 30)
        analyze_chunk_compatibility(table_chunk, weaviate_schema_fields, "TABEL")
    
    # Sammenfatning
    print("\n📊 KOMPATIBILITETS SAMMENFATNING:")
    print("=" * 50)
    
    if section_chunk and table_chunk:
        all_chunker_fields = set(section_chunk.keys()) | set(table_chunk.keys())
        schema_fields = set(weaviate_schema_fields.keys())
        
        missing_in_schema = all_chunker_fields - schema_fields
        missing_in_chunker = schema_fields - all_chunker_fields
        
        print(f"✅ Fælles felter: {len(all_chunker_fields & schema_fields)}")
        print(f"⚠️  Mangler i schema: {len(missing_in_schema)}")
        print(f"⚠️  Mangler i chunker: {len(missing_in_chunker)}")
        
        if missing_in_schema:
            print(f"\n🔴 FELTER I CHUNKER, MEN IKKE I SCHEMA:")
            for field in sorted(missing_in_schema):
                print(f"  - {field}")
        
        if missing_in_chunker:
            print(f"\n🔴 FELTER I SCHEMA, MEN IKKE I CHUNKER:")
            for field in sorted(missing_in_chunker):
                print(f"  - {field}")
        
        # Kompatibilitets score
        compatibility_score = len(all_chunker_fields & schema_fields) / len(schema_fields) * 100
        print(f"\n🎯 KOMPATIBILITETS SCORE: {compatibility_score:.1f}%")
        
        if compatibility_score >= 90:
            print("✅ HØJE KOMPATIBILITET - Klar til upload")
        elif compatibility_score >= 75:
            print("⚠️  MEDIUM KOMPATIBILITET - Mindre justeringer nødvendige")
        else:
            print("❌ LAV KOMPATIBILITET - Større ændringer nødvendige")

def analyze_chunk_compatibility(chunk, schema_fields, chunk_type):
    """Analyserer en specifik chunk mod schema"""
    
    print(f"Chunk type: {chunk.get('type', 'unknown')}")
    print(f"Is table: {chunk.get('is_table', False)}")
    
    # Tjek datatyper
    type_mapping = {
        'str': 'string',
        'int': 'int', 
        'bool': 'boolean',
        'list': 'string[]',
        'NoneType': 'string'  # None værdier kan være strings
    }
    
    compatible_fields = 0
    incompatible_fields = 0
    
    print(f"\nFELT KOMPATIBILITET:")
    for field, value in sorted(chunk.items()):
        python_type = type(value).__name__
        weaviate_type = type_mapping.get(python_type, python_type)
        expected_type = schema_fields.get(field, 'IKKE_I_SCHEMA')
        
        if field in schema_fields:
            if expected_type in ['text', 'string'] and weaviate_type in ['string']:
                status = "✅"
                compatible_fields += 1
            elif expected_type == weaviate_type:
                status = "✅"
                compatible_fields += 1
            elif expected_type == 'string[]' and weaviate_type == 'string[]':
                status = "✅"
                compatible_fields += 1
            else:
                status = "❌"
                incompatible_fields += 1
        else:
            status = "⚠️"
        
        print(f"  {status} {field}: {weaviate_type} (forventet: {expected_type})")
    
    print(f"\nKOMPATIBILITET FOR {chunk_type}:")
    print(f"  ✅ Kompatible: {compatible_fields}")
    print(f"  ❌ Inkompatible: {incompatible_fields}")

if __name__ == "__main__":
    analyze_compatibility() 