#!/usr/bin/env python3
"""
Phase 1: Kildeskatteloven Cleanup Script
"""

import json

def cleanup_kildeskatteloven():
    input_file = "graph retriever/færdige grapher/kildeskatteloven_ENHANCED_RELATIONS.json"
    output_file = "graph retriever/færdige grapher/kildeskatteloven_UNIFIED_V8.json"
    
    print("🧹 Starting cleanup...")
    
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Clean entities
    for entity in data['entities']:
        if 'version_metadata' in entity:
            del entity['version_metadata']
    
    # Save
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    
    print("✅ Done!")

if __name__ == "__main__":
    cleanup_kildeskatteloven() 