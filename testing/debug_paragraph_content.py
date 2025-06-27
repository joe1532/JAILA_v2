#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Debug: Undersøg hvad kildeskattelovens § 7, stk. 1 faktisk handler om
"""

import sys
import os
import weaviate

# Add project root to path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

def debug_paragraph_content():
    """Undersøg indholdet af kildeskattelovens § 7, stk. 1"""
    
    print("🔍 Debugging: Hvad handler kildeskattelovens § 7, stk. 1 faktisk om?")
    
    # Connect to Weaviate
    client = weaviate.Client("http://localhost:8080")
    
    # Search for § 7 in kildeskatteloven
    print("\n📋 Søger efter kildeskattelovens § 7, stk. 1...")
    
    # Search in LegalDocument first (real documents)
    result = client.query \
        .get("LegalDocument", ["text", "title", "chunk_id", "paragraph"]) \
        .with_where({
            "operator": "And",
            "operands": [
                {
                    "path": ["text"],
                    "operator": "Like",
                    "valueText": "*§ 7*"
                },
                {
                    "path": ["text"],
                    "operator": "Like",
                    "valueText": "*kildeskat*"
                }
            ]
        }) \
        .with_limit(10) \
        .do()
    
    documents = result.get('data', {}).get('Get', {}).get('LegalDocument', [])
    
    print(f"\n📄 Fandt {len(documents)} dokumenter i LegalDocument klassen:")
    
    for i, doc in enumerate(documents, 1):
        title = doc.get('title', 'N/A')
        text = doc.get('text', '')[:500]
        paragraph = doc.get('paragraph', 'N/A')
        chunk_id = doc.get('chunk_id', 'N/A')
        
        print(f"\n{i}. {title}")
        print(f"   Paragraf: {paragraph}")
        print(f"   Chunk ID: {chunk_id}")
        print(f"   Indhold (første 500 tegn):")
        print(f"   {text}...")
        print("-" * 80)
    
    # Also check Enhanced Graph class
    print(f"\n🔍 Tjekker også EnhancedGraphDocument klassen...")
    
    result2 = client.query \
        .get("EnhancedGraphDocument", ["text", "title", "chunk_id", "paragraph"]) \
        .with_where({
            "operator": "And",
            "operands": [
                {
                    "path": ["text"],
                    "operator": "Like",
                    "valueText": "*§ 7*"
                },
                {
                    "path": ["text"],
                    "operator": "Like",
                    "valueText": "*kildeskat*"
                }
            ]
        }) \
        .with_limit(10) \
        .do()
    
    graph_docs = result2.get('data', {}).get('Get', {}).get('EnhancedGraphDocument', [])
    
    print(f"\n📊 Fandt {len(graph_docs)} dokumenter i EnhancedGraphDocument klassen:")
    
    for i, doc in enumerate(graph_docs, 1):
        title = doc.get('title', 'N/A')
        text = doc.get('text', '')[:500]
        paragraph = doc.get('paragraph', 'N/A')
        chunk_id = doc.get('chunk_id', 'N/A')
        
        print(f"\n{i}. {title}")
        print(f"   Paragraf: {paragraph}")
        print(f"   Chunk ID: {chunk_id}")
        print(f"   Indhold (første 500 tegn):")
        print(f"   {text}...")
        print("-" * 80)
    
    # Search more specifically for § 7, stk. 1
    print(f"\n🎯 Specifik søgning efter '§ 7, stk. 1'...")
    
    result3 = client.query \
        .get("LegalDocument", ["text", "title", "chunk_id", "paragraph"]) \
        .with_where({
            "path": ["text"],
            "operator": "Like",
            "valueText": "*§ 7, stk. 1*"
        }) \
        .with_limit(5) \
        .do()
    
    specific_docs = result3.get('data', {}).get('Get', {}).get('LegalDocument', [])
    
    print(f"\n📝 Fandt {len(specific_docs)} dokumenter med '§ 7, stk. 1':")
    
    for i, doc in enumerate(specific_docs, 1):
        title = doc.get('title', 'N/A')
        text = doc.get('text', '')
        paragraph = doc.get('paragraph', 'N/A')
        chunk_id = doc.get('chunk_id', 'N/A')
        
        print(f"\n{i}. {title}")
        print(f"   Paragraf: {paragraph}")
        print(f"   Chunk ID: {chunk_id}")
        print(f"   FULDT INDHOLD:")
        print(f"   {text}")
        print("=" * 100)

if __name__ == "__main__":
    debug_paragraph_content() 