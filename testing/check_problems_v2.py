#!/usr/bin/env python3
"""
Check problems in the latest Kildeskatteloven parsing
"""

import json

def check_parsing_issues():
    """Check for parsing issues in the latest file"""
    
    filename = 'kildeskatteloven_COMPLETE_ENRICHED_20250611_143342.json'
    
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        print("=== CHECKING PARSING ISSUES ===")
        
        # Check § 1 specifically
        para1_entities = [e for e in data['entities'] if e.get('paragraph') == 1]
        print(f"\n§ 1 entities found: {len(para1_entities)}")
        
        # Group by type
        para1_by_type = {}
        for entity in para1_entities:
            entity_type = entity.get('type', 'unknown')
            if entity_type not in para1_by_type:
                para1_by_type[entity_type] = []
            para1_by_type[entity_type].append(entity)
        
        for entity_type, entities in para1_by_type.items():
            print(f"  {entity_type}: {len(entities)}")
            
        # Check numre specifically
        para1_numre = [e for e in para1_entities if e.get('type') == 'nummer']
        print(f"\n§ 1 numre found: {len(para1_numre)}")
        
        for entity in para1_numre:
            print(f"  ID: {entity.get('id')}")
            print(f"  Stykke: {entity.get('stykke')}")
            print(f"  Nummer: {entity.get('nummer')}")
            print(f"  Title: {entity.get('title', '')[:80]}...")
            print()
        
        # Check stykker in § 1
        para1_stykker = [e for e in para1_entities if e.get('type') == 'stykke']
        print(f"§ 1 stykker found: {len(para1_stykker)}")
        
        for entity in para1_stykker:
            print(f"  ID: {entity.get('id')}")
            print(f"  Stykke: {entity.get('stykke')}")
            print(f"  Title: {entity.get('title', '')[:80]}...")
            print()
        
        # Look for duplicate entries
        print("=== CHECKING FOR DUPLICATES ===")
        all_ids = [e.get('id') for e in data['entities']]
        duplicates = {}
        for entity_id in all_ids:
            if all_ids.count(entity_id) > 1:
                if entity_id not in duplicates:
                    duplicates[entity_id] = all_ids.count(entity_id)
        
        if duplicates:
            print("Found duplicates:")
            for entity_id, count in duplicates.items():
                print(f"  {entity_id}: {count} occurrences")
        else:
            print("No duplicates found")
        
        # Check overall statistics
        print("\n=== OVERALL STATISTICS ===")
        print(f"Total entities: {len(data['entities'])}")
        
        # Count by type
        type_counts = {}
        for entity in data['entities']:
            entity_type = entity.get('type', 'unknown')
            type_counts[entity_type] = type_counts.get(entity_type, 0) + 1
        
        for entity_type, count in sorted(type_counts.items()):
            print(f"  {entity_type}: {count}")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    check_parsing_issues() 