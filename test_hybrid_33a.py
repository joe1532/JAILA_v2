#!/usr/bin/env python3
"""
TEST: Hybrid search for § 33A efter bruger påpegning
"""

import weaviate
import sys
import os
sys.path.append('.')

from core.rag_system.config.database_config import DatabaseConfig

def test_hybrid_33a():
    """Tester hybrid search for § 33A"""
    
    print("🔍 TESTING HYBRID SEARCH FOR § 33A...")
    db_config = DatabaseConfig.from_env()
    client = weaviate.Client(db_config.weaviate_url)
    
    # Test 1: Hybrid search med § 33A
    print("\n1. HYBRID SEARCH FOR § 33A:")
    try:
        result = (client.query
                 .get('LegalDocument', ['title', 'text', 'chunk_id', 'paragraph'])
                 .with_hybrid('§ 33A ligningsloven', alpha=0.5)
                 .with_limit(5)
                 .do())
        
        print(f"   Raw result keys: {list(result.keys()) if result else 'None'}")
        
        docs = result.get('data', {}).get('Get', {}).get('LegalDocument', []) if result else []
        if docs is None:
            docs = []
            print(f"   WARNING: No 'LegalDocument' key found")
        
        print(f"   Hybrid search results: {len(docs)}")
        
        for i, doc in enumerate(docs[:3]):
            title = doc.get('title', 'N/A')[:30]
            paragraph = doc.get('paragraph', 'N/A')
            text = doc.get('text', '')[:100]
            print(f"   [{i+1}] {title} - {paragraph}: {text}...")
    
    except Exception as e:
        print(f"   ERROR in hybrid search: {e}")
    
    # Test 2: Forskellige søgemønstre
    print("\n2. TESTING DIFFERENT PATTERNS:")
    patterns = ['§ 33 A', '§33A', 'ligningslovens § 33A', 'udlandslempelse']
    
    for pattern in patterns:
        try:
            result = (client.query
                     .get('LegalDocument', ['title', 'paragraph'])
                     .with_hybrid(pattern, alpha=0.5)
                     .with_limit(2)
                     .do())
            docs = result.get('data', {}).get('Get', {}).get('LegalDocument', []) if result else []
            if docs is None:
                docs = []
            print(f"   '{pattern}': {len(docs)} results")
        except Exception as e:
            print(f"   '{pattern}': ERROR - {e}")
    
    # Test 3: Simple WHERE search for § 33A
    print("\n3. WHERE SEARCH FOR § 33A:")
    try:
        result = (client.query
                 .get('LegalDocument', ['title', 'text', 'chunk_id', 'paragraph'])
                 .with_where({
                     'path': ['text'],
                     'operator': 'Like',
                     'valueText': '*§ 33A*'
                 })
                 .with_limit(5)
                 .do())
        
        docs = result.get('data', {}).get('Get', {}).get('LegalDocument', []) if result else []
        if docs is None:
            docs = []
        print(f"   WHERE search results: {len(docs)}")
        
        for i, doc in enumerate(docs[:2]):
            title = doc.get('title', 'N/A')[:30]
            paragraph = doc.get('paragraph', 'N/A') 
            text = doc.get('text', '')[:100]
            print(f"   [{i+1}] {title} - {paragraph}: {text}...")
    
    except Exception as e:
        print(f"   ERROR in WHERE search: {e}")

if __name__ == "__main__":
    test_hybrid_33a() 