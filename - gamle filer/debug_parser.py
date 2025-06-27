#!/usr/bin/env python3
import re
import json

def debug_parsing():
    file_path = "JAILA/graph retriever/Bekendtgørelse af lov om påligningen af indkomstskat til staten_with_yaml.md"
    
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Find all paragraph patterns
    patterns = re.findall(r'§\s*(\d+[A-Z]*(?:\s+[A-Z])*)', content)
    print(f"Found {len(patterns)} paragraph patterns:")
    for i, pattern in enumerate(patterns[:10]):  # First 10
        print(f"  {i+1}: '§{pattern}'")
    
    # Test splitting
    sections = re.split(r'§\s*(\d+[A-Z]*(?:\s+[A-Z])*)\.\s*', content)
    print(f"\nSplit into {len(sections)} sections")
    
    # Check first few sections
    for i in range(min(6, len(sections))):
        print(f"Section {i}: '{sections[i][:50]}...'")

if __name__ == "__main__":
    debug_parsing() 