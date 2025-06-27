#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Simple search for kildeskattelovens § 7 content
"""

import weaviate

def search_kildeskat_7():
    """Find kildeskattelovens § 7 content"""
    
    print("🔍 Searching for kildeskattelovens § 7...")
    
    client = weaviate.Client("http://localhost:8080")
    
    # Search for documents containing both "kildeskatteloven" and "§ 7"
    result = client.query \
        .get("LegalDocument", ["text", "title", "chunk_id"]) \
        .with_where({
            "operator": "And",
            "operands": [
                {
                    "path": ["title"],
                    "operator": "Like",
                    "valueText": "*kildeskatteloven*"
                },
                {
                    "path": ["text"],
                    "operator": "Like",
                    "valueText": "*§ 7*"
                }
            ]
        }) \
        .with_limit(3) \
        .do()
    
    documents = result.get('data', {}).get('Get', {}).get('LegalDocument', [])
    
    print(f"Found {len(documents)} documents:")
    
    for i, doc in enumerate(documents, 1):
        title = doc.get('title', 'N/A')
        text = doc.get('text', '')
        chunk_id = doc.get('chunk_id', 'N/A')[:8]
        
        print(f"\n{i}. {title} [{chunk_id}]")
        print(f"Text: {text}")
        print("-" * 50)

if __name__ == "__main__":
    search_kildeskat_7() 