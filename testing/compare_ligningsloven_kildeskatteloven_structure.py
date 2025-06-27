#!/usr/bin/env python3
"""
Compare Ligningsloven vs Kildeskatteloven LIGNINGSLOVEN STRUCTURE
Analysis of structural matching and differences
"""

import json
from pathlib import Path

def load_json_file(filepath):
    """Load JSON file and return data"""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"Error loading {filepath}: {e}")
        return None

def analyze_file_structure(data, filename):
    """Analyze structure of a legal JSON file"""
    if not data:
        return None
    
    entities = data.get('entities', [])
    relations = data.get('relations', [])
    edge_chunks = data.get('edge_chunks', [])
    metadata = data.get('metadata', {})
    
    # Analyze entity types
    entity_types = {}
    domains = {}
    content_lengths = []
    
    for entity in entities:
        entity_type = entity.get('type', 'unknown')
        entity_types[entity_type] = entity_types.get(entity_type, 0) + 1
        
        domain = entity.get('domain', 'unknown')
        domains[domain] = domains.get(domain, 0) + 1
        
        content = entity.get('content', '')
        content_lengths.append(len(content))
    
    # Analyze relations
    relation_types = {}
    for relation in relations:
        rel_type = relation.get('type', 'unknown')
        relation_types[rel_type] = relation_types.get(rel_type, 0) + 1
    
    avg_content_length = sum(content_lengths) / len(content_lengths) if content_lengths else 0
    
    analysis = {
        'file': filename,
        'total_entities': len(entities),
        'total_relations': len(relations),
        'total_edge_chunks': len(edge_chunks),
        'relation_density': len(relations) / len(entities) if entities else 0,
        'entity_types': len(entity_types),
        'unique_entity_types': list(entity_types.keys()),
        'entity_type_counts': entity_types,
        'domains': len(domains),
        'unique_domains': list(domains.keys()),
        'domain_counts': domains,
        'relation_types': relation_types,
        'avg_content_length': avg_content_length,
        'metadata_features': metadata.get('features', []),
        'version': metadata.get('version', 'unknown')
    }
    
    return analysis

def compare_structures(ligningsloven_analysis, kildeskatteloven_analysis):
    """Compare two structure analyses"""
    print("=== STRUCTURAL COMPARISON: LIGNINGSLOVEN vs KILDESKATTELOVEN ===\n")
    
    # Basic metrics
    print("📊 BASIC METRICS:")
    print(f"Entities: {ligningsloven_analysis['total_entities']} → {kildeskatteloven_analysis['total_entities']}")
    print(f"Relations: {ligningsloven_analysis['total_relations']} → {kildeskatteloven_analysis['total_relations']}")
    print(f"Edge chunks: {ligningsloven_analysis['total_edge_chunks']} → {kildeskatteloven_analysis['total_edge_chunks']}")
    print(f"Relation density: {ligningsloven_analysis['relation_density']:.2f} → {kildeskatteloven_analysis['relation_density']:.2f}")
    print(f"Avg content length: {ligningsloven_analysis['avg_content_length']:.0f} → {kildeskatteloven_analysis['avg_content_length']:.0f} chars")
    
    # Entity types comparison
    print(f"\n🏷️ ENTITY TYPES:")
    print(f"Unique types: {ligningsloven_analysis['entity_types']} → {kildeskatteloven_analysis['entity_types']}")
    
    print(f"\nLigningsloven types:")
    for etype, count in sorted(ligningsloven_analysis['entity_type_counts'].items()):
        print(f"  {etype}: {count}")
    
    print(f"\nKildeskatteloven types:")
    for etype, count in sorted(kildeskatteloven_analysis['entity_type_counts'].items()):
        print(f"  {etype}: {count}")
    
    # Domains comparison  
    print(f"\n🏛️ DOMAINS:")
    print(f"Unique domains: {ligningsloven_analysis['domains']} → {kildeskatteloven_analysis['domains']}")
    
    print(f"\nLigningsloven domains:")
    for domain, count in sorted(ligningsloven_analysis['domain_counts'].items()):
        print(f"  {domain}: {count}")
    
    print(f"\nKildeskatteloven domains:")
    for domain, count in sorted(kildeskatteloven_analysis['domain_counts'].items()):
        print(f"  {domain}: {count}")
    
    # Relations comparison
    print(f"\n🔗 RELATIONS:")
    print(f"Ligningsloven relation types: {ligningsloven_analysis['relation_types']}")
    print(f"Kildeskatteloven relation types: {kildeskatteloven_analysis['relation_types']}")
    
    # Features comparison
    print(f"\n⚡ FEATURES:")
    print(f"Ligningsloven: {ligningsloven_analysis['metadata_features']}")
    print(f"Kildeskatteloven: {kildeskatteloven_analysis['metadata_features']}")
    
    # Success assessment
    print(f"\n✅ LIGNINGSLOVEN STRUCTURE MATCH ASSESSMENT:")
    
    # Check semantic categorization
    has_semantic_types = any('_' in t for t in kildeskatteloven_analysis['unique_entity_types'] if t != 'structural_chapter')
    print(f"✓ Semantic categorization: {'Yes' if has_semantic_types else 'No'}")
    
    # Check compact structure  
    compact_structure = kildeskatteloven_analysis['avg_content_length'] < 300
    print(f"✓ Compact content (< 300 chars): {'Yes' if compact_structure else 'No'}")
    
    # Check targeted relations
    targeted_relations = kildeskatteloven_analysis['relation_density'] < 3.0
    print(f"✓ Targeted relations (< 3.0 density): {'Yes' if targeted_relations else 'No'}")
    
    # Check required fields
    has_required_fields = 'ligningsloven_structure' in kildeskatteloven_analysis['metadata_features']
    print(f"✓ Ligningsloven structure features: {'Yes' if has_required_fields else 'No'}")
    
    # Overall assessment
    matches = [has_semantic_types, compact_structure, targeted_relations, has_required_fields]
    match_percent = (sum(matches) / len(matches)) * 100
    print(f"\n🎯 OVERALL STRUCTURE MATCH: {match_percent:.0f}%")
    
    if match_percent >= 75:
        print("✅ SUCCESS: Kildeskatteloven successfully matches Ligningsloven structure!")
        print("Ready for relation-focused use in database with existing lovbekendtgørelser.")
    elif match_percent >= 50:
        print("⚠️ PARTIAL: Some adjustments needed for full Ligningsloven structure match.")
    else:
        print("❌ MISMATCH: Significant structural differences remain.")
    
    return match_percent

def main():
    # File paths
    ligningsloven_file = "graph retriever/ligningsloven_lbk_1162_2016_enriched.json"
    kildeskatteloven_file = "kildeskatteloven_LIGNINGSLOVEN_STRUCTURE_20250611_212222.json"
    
    # Load files
    print("Loading files...")
    ligningsloven_data = load_json_file(ligningsloven_file)
    kildeskatteloven_data = load_json_file(kildeskatteloven_file)
    
    if not ligningsloven_data or not kildeskatteloven_data:
        print("Error: Could not load one or both files")
        return
    
    # Analyze structures
    print("Analyzing structures...")
    ligningsloven_analysis = analyze_file_structure(ligningsloven_data, "Ligningsloven")
    kildeskatteloven_analysis = analyze_file_structure(kildeskatteloven_data, "Kildeskatteloven")
    
    # Compare
    match_percent = compare_structures(ligningsloven_analysis, kildeskatteloven_analysis)
    
    # File size comparison
    print(f"\n📁 FILE SIZE COMPARISON:")
    try:
        ligningsloven_size = Path(ligningsloven_file).stat().st_size
        kildeskatteloven_size = Path(kildeskatteloven_file).stat().st_size
        
        print(f"Ligningsloven: {ligningsloven_size:,} bytes ({ligningsloven_size/1024:.0f} KB)")
        print(f"Kildeskatteloven: {kildeskatteloven_size:,} bytes ({kildeskatteloven_size/1024:.0f} KB)")
        print(f"Size ratio: {kildeskatteloven_size/ligningsloven_size:.2f}x")
        
        # Size efficiency assessment
        entity_ratio = kildeskatteloven_analysis['total_entities'] / ligningsloven_analysis['total_entities']
        size_efficiency = (kildeskatteloven_size/ligningsloven_size) / entity_ratio
        print(f"Size efficiency (size_ratio/entity_ratio): {size_efficiency:.2f}")
        
        if size_efficiency < 1.5:
            print("✅ Good size efficiency for entity count")
        elif size_efficiency < 2.0:
            print("⚠️ Moderate size efficiency")
        else:
            print("❌ Poor size efficiency - file larger than expected")
            
    except Exception as e:
        print(f"Could not compare file sizes: {e}")

if __name__ == "__main__":
    main() 