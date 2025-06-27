#!/usr/bin/env python3
"""
Simple fallback test
"""

import weaviate

def test_direct_paragraph_search():
    """Test direct paragraph search in LegalDocument"""
    print("🔍 DIRECT PARAGRAPH SEARCH TEST")
    print("=" * 50)
    
    try:
        client = weaviate.Client('http://localhost:8080')
        
        # Test exactly what our new fallback does
        entity_conditions = [
            {"path": ["paragraph"], "operator": "Equal", "valueText": "§ 1"},
            {"path": ["paragraph"], "operator": "Equal", "valueText": "1"},
            {"path": ["paragraph"], "operator": "Like", "valueText": "*§ 1*"},
            {"path": ["paragraph"], "operator": "Like", "valueText": "*1*"}
        ]
        
        query = client.query.get("LegalDocument", [
            "chunk_id", "text", "paragraph"
        ]).with_where({
            "operator": "Or",
            "operands": entity_conditions
        }).with_limit(10)
        
        result = query.do()
        
        if result.get('data', {}).get('Get', {}).get('LegalDocument'):
            docs = result['data']['Get']['LegalDocument']
            print(f"✅ Found {len(docs)} documents")
            
            # Show § 1 specifically
            para1_docs = [doc for doc in docs if doc.get('paragraph', '') in ['§ 1', '1']]
            print(f"§ 1 documents: {len(para1_docs)}")
            for doc in para1_docs:
                print(f"  - {doc.get('chunk_id', 'N/A')}: [{doc.get('paragraph', 'N/A')}]")
            
            return True
        else:
            print("❌ No documents found")
            return False
            
    except Exception as e:
        print(f"❌ Test failed: {e}")
        return False

if __name__ == "__main__":
    test_direct_paragraph_search() 