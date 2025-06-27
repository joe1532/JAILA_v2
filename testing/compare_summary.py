#!/usr/bin/env python3
"""
Simple comparison of Ligningsloven vs Kildeskatteloven files
"""

import json
import os

def main():
    """Main comparison function"""
    print("COMPARISON: LIGNINGSLOVEN vs KILDESKATTELOVEN")
    print("=" * 50)
    
    # File paths
    lignings_file = "graph retriever/færdige grapher/ligningsloven_lbk_1162_2016_enriched.json"
    kilde_file = "kildeskatteloven_CORRECTED_V3_20250611_144656.json"
    
    # File sizes
    print("\n1. FILE SIZES:")
    lignings_size = os.path.getsize(lignings_file) if os.path.exists(lignings_file) else 0
    kilde_size = os.path.getsize(kilde_file) if os.path.exists(kilde_file) else 0
    
    print(f"Ligningsloven: {lignings_size:,} bytes ({lignings_size/1024/1024:.2f} MB)")
    print(f"Kildeskatteloven: {kilde_size:,} bytes ({kilde_size/1024/1024:.2f} MB)")
    print(f"Difference: {kilde_size-lignings_size:,} bytes ({(kilde_size-lignings_size)/1024/1024:.2f} MB)")
    print(f"Kildeskatteloven is {kilde_size/lignings_size:.1f}x larger")
    
    # Load data
    try:
        with open(lignings_file, 'r', encoding='utf-8') as f:
            lignings_data = json.load(f)
    except:
        print("Could not load Ligningsloven file")
        return
        
    try:
        with open(kilde_file, 'r', encoding='utf-8') as f:
            kilde_data = json.load(f)
    except:
        print("Could not load Kildeskatteloven file")
        return
    
    # Basic counts
    print("\n2. BASIC COUNTS:")
    lignings_entities = len(lignings_data.get('entities', []))
    kilde_entities = len(kilde_data.get('entities', []))
    
    lignings_relations = len(lignings_data.get('relations', []))
    kilde_relations = len(kilde_data.get('relations', []))
    
    print(f"Entities:")
    print(f"  Ligningsloven: {lignings_entities}")
    print(f"  Kildeskatteloven: {kilde_entities}")
    print(f"  Difference: +{kilde_entities - lignings_entities}")
    
    print(f"Relations:")
    print(f"  Ligningsloven: {lignings_relations}")
    print(f"  Kildeskatteloven: {kilde_relations}")
    print(f"  Difference: +{kilde_relations - lignings_relations}")
    
    # Entity type breakdown
    print("\n3. ENTITY TYPE BREAKDOWN:")
    
    def count_entity_types(data):
        entities = data.get('entities', [])
        types = {}
        for entity in entities:
            entity_type = entity.get('type', 'unknown')
            types[entity_type] = types.get(entity_type, 0) + 1
        return types
    
    lignings_types = count_entity_types(lignings_data)
    kilde_types = count_entity_types(kilde_data)
    
    print("Ligningsloven entity types:")
    for entity_type, count in sorted(lignings_types.items()):
        print(f"  {entity_type}: {count}")
    
    print("\nKildeskatteloven entity types:")
    for entity_type, count in sorted(kilde_types.items()):
        print(f"  {entity_type}: {count}")
    
    # Key differences
    print("\n4. KEY DIFFERENCES:")
    
    # Check if Ligningsloven uses detailed paragraph types vs generic types
    lignings_has_specific_types = any('paragraph_' in t for t in lignings_types.keys())
    kilde_has_generic_types = 'hovedparagraf' in kilde_types
    
    print(f"Ligningsloven uses specific paragraph types: {lignings_has_specific_types}")
    print(f"Kildeskatteloven uses generic types: {kilde_has_generic_types}")
    
    # Check enrichment completeness
    lignings_sample = lignings_data.get('entities', [{}])[0]
    kilde_sample = kilde_data.get('entities', [{}])[0]
    
    enrichment_fields = ['summary', 'entities', 'rule_type']
    
    print(f"\nEnrichment fields (sample entity):")
    for field in enrichment_fields:
        lignings_has = field in lignings_sample
        kilde_has = field in kilde_sample
        print(f"  {field}: Ligningsloven={lignings_has}, Kildeskatteloven={kilde_has}")
    
    # Content analysis
    print("\n5. CONTENT ANALYSIS:")
    
    def analyze_content(data, name):
        entities = data.get('entities', [])
        if not entities:
            return
            
        total_content_length = 0
        for entity in entities:
            content = entity.get('content', '')
            total_content_length += len(content)
        
        avg_content = total_content_length / len(entities)
        print(f"{name}:")
        print(f"  Average content length: {avg_content:.1f} characters")
        print(f"  Total content: {total_content_length:,} characters")
    
    analyze_content(lignings_data, "Ligningsloven")
    analyze_content(kilde_data, "Kildeskatteloven")
    
    # Why is Kildeskatteloven so much larger?
    print("\n6. SIZE ANALYSIS - WHY IS KILDESKATTELOVEN LARGER?")
    
    entity_ratio = kilde_entities / lignings_entities
    size_ratio = kilde_size / lignings_size
    
    print(f"Entity count ratio: {entity_ratio:.1f}x")
    print(f"File size ratio: {size_ratio:.1f}x")
    print(f"Size per entity - Ligningsloven: {lignings_size/lignings_entities:.0f} bytes")
    print(f"Size per entity - Kildeskatteloven: {kilde_size/kilde_entities:.0f} bytes")
    
    # Possible reasons for size difference
    print("\nPossible reasons for size difference:")
    print("1. More entities (470 vs 197)")
    print("2. More relations (998 vs 156)")
    print("3. Different entity structure (generic vs specific types)")
    print("4. Potentially redundant/duplicate content")
    print("5. More verbose content or metadata")

if __name__ == "__main__":
    main() 