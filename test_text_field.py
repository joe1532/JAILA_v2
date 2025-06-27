#!/usr/bin/env python3
"""
TEST: Database TEXT field search
"""

import weaviate
import sys
import os
sys.path.append('.')

from core.rag_system.config.database_config import DatabaseConfig

def test_text_field():
    """Tester søgning i TEXT feltet"""
    
    print("🔧 TESTING TEXT FIELD SEARCH...")
    db_config = DatabaseConfig.from_env()
    client = weaviate.Client(db_config.weaviate_url)
    
    # Test search in TEXT field
    result = (client.query
             .get('LegalDocument', ['title', 'text', 'chunk_id'])
             .with_where({
                 'path': ['text'],  
                 'operator': 'Like',
                 'valueText': '*§ 8*'
             })
             .with_limit(3)
             .do())
    
    docs = result.get('data', {}).get('Get', {}).get('LegalDocument', [])
    count = len(docs)
    print(f"Results in TEXT field: {count}")
    
    if count > 0:
        doc = docs[0]
        title = doc.get('title', 'N/A')[:50]
        text_content = doc.get('text', '')[:150]
        print(f"   Title: {title}")
        print(f"   Text: {text_content}...")
        
        # Now test § 33A
        print(f"\n🔍 Testing § 33A in TEXT field...")
        result_33a = (client.query
                     .get('LegalDocument', ['title', 'text', 'chunk_id'])
                     .with_where({
                         'path': ['text'],  
                         'operator': 'Like',
                         'valueText': '*§ 33A*'
                     })
                     .with_limit(3)
                     .do())
        
        docs_33a = result_33a.get('data', {}).get('Get', {}).get('LegalDocument', [])
        count_33a = len(docs_33a)
        print(f"§ 33A results in TEXT field: {count_33a}")
        
        if count_33a > 0:
            doc_33a = docs_33a[0]
            title_33a = doc_33a.get('title', 'N/A')[:50]
            text_33a = doc_33a.get('text', '')[:150]
            print(f"   § 33A Title: {title_33a}")
            print(f"   § 33A Text: {text_33a}...")
    else:
        print("❌ No results found in TEXT field")

if __name__ == "__main__":
    test_text_field() 