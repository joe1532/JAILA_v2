#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Search for specific paragraph content
"""

import weaviate

def search_specific():
    """Search for kildeskattelovens § 7, stk. 1"""
    
    print("🔍 Searching for kildeskattelovens § 7, stk. 1 specifically...")
    
    client = weaviate.Client("http://localhost:8080")
    
    # Search 1: Look for § 7, stk. 1 in any kildeskatteloven document
    print("\n1. Searching for '§ 7, stk. 1' in kildeskatteloven documents:")
    result1 = client.query \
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
                    "valueText": "*§ 7, stk. 1*"
                }
            ]
        }) \
        .with_limit(5) \
        .do()
    
    docs1 = result1.get('data', {}).get('Get', {}).get('LegalDocument', [])
    print(f"Found {len(docs1)} documents with '§ 7, stk. 1'")
    
    for i, doc in enumerate(docs1, 1):
        print(f"\n{i}. {doc.get('title', 'N/A')}")
        print(f"Text: {doc.get('text', '')}")
        print("-" * 50)
    
    # Search 2: Look for any § 7 paragraph text pattern
    print("\n2. Searching for text starting with '§ 7.' in kildeskatteloven:")
    result2 = client.query \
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
                    "valueText": "§ 7.*"
                }
            ]
        }) \
        .with_limit(5) \
        .do()
    
    docs2 = result2.get('data', {}).get('Get', {}).get('LegalDocument', [])
    print(f"Found {len(docs2)} documents starting with '§ 7.'")
    
    for i, doc in enumerate(docs2, 1):
        print(f"\n{i}. {doc.get('title', 'N/A')}")
        print(f"Text: {doc.get('text', '')}")
        print("-" * 50)
    
    # Search 3: Get all kildeskatteloven documents and examine them
    print("\n3. Getting all kildeskatteloven documents to examine manually:")
    result3 = client.query \
        .get("LegalDocument", ["text", "title", "chunk_id"]) \
        .with_where({
            "path": ["title"],
            "operator": "Like",
            "valueText": "*kildeskatteloven*"
        }) \
        .with_limit(20) \
        .do()
    
    docs3 = result3.get('data', {}).get('Get', {}).get('LegalDocument', [])
    print(f"Found {len(docs3)} total kildeskatteloven documents")
    
    # Look for § 7 in the content
    for i, doc in enumerate(docs3, 1):
        text = doc.get('text', '')
        if '§ 7' in text:
            print(f"\n{i}. {doc.get('title', 'N/A')} - Contains § 7")
            print(f"Relevant excerpt: {text[:1000]}...")
            print("-" * 50)

if __name__ == "__main__":
    search_specific() 