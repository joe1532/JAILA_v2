#!/usr/bin/env python3
"""
TEST: Database Retrieval Structure Issues
"""

import weaviate
import sys
import os
sys.path.append('.')

from core.rag_system.config.database_config import DatabaseConfig

def test_retrieval_structure():
    """Tester retrieval med forskellige patterns"""
    
    print("🔍 TESTING DATABASE RETRIEVAL STRUCTURE...")
    db_config = DatabaseConfig.from_env()
    print(f"🌐 Connected to: {db_config.weaviate_url}")
    
    client = weaviate.Client(db_config.weaviate_url)
    
    # Test different search patterns
    search_tests = [
        ("§ 8", "LegalDocument"),
        ("ligningsloven", "LegalDocument"), 
        ("skat", "LegalDocument"),
        ("indkomst", "LegalDocument"),
        ("skattefri", "LegalDocument")
    ]
    
    for search_term, class_name in search_tests:
        print(f"\n🔍 Testing: \"{search_term}\" in {class_name}")
        try:
            result = (client.query
                     .get(class_name, ['title', 'content', 'chunk_id'])
                     .with_where({
                         'path': ['content'],
                         'operator': 'Like', 
                         'valueText': f'*{search_term}*'
                     })
                     .with_limit(3)
                     .do())
            
            docs = result.get('data', {}).get('Get', {}).get(class_name, [])
            count = len(docs)
            print(f"   Results: {count}")
            
            if count > 0:
                doc = docs[0]
                title = doc.get('title', 'N/A')[:50]
                content = doc.get('content', '')[:100]
                print(f"   Example: {title}...")
                print(f"   Content: {content}...")
            else:
                print("   ❌ No results found")
            
        except Exception as e:
            print(f"   Error: {e}")

    # Test schema structure
    print(f"\n📋 CHECKING SCHEMA STRUCTURE...")
    try:
        schema = client.schema.get()
        for cls in schema['classes']:
            if cls['class'] == 'LegalDocument':
                print(f"   LegalDocument properties:")
                for prop in cls['properties']:
                    print(f"      - {prop['name']}: {prop['dataType']}")
    except Exception as e:
        print(f"   Schema error: {e}")

if __name__ == "__main__":
    test_retrieval_structure() 