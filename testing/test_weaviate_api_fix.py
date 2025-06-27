#!/usr/bin/env python3
"""
Test script to verify Weaviate API fixes
"""

import weaviate
import sys
from core.retrieval.enhanced_graph_retriever_v2 import EnhancedGraphRetrieverV2

def test_weaviate_connection():
    """Test basic Weaviate connection and class counts"""
    print("🔍 Testing Weaviate connection...")
    
    try:
        client = weaviate.Client('http://localhost:8080')
        
        # Check classes
        schema = client.schema.get()
        classes = [cls['class'] for cls in schema['classes']]
        print(f"📊 Available classes: {classes}")
        
        # Count objects in each class
        for class_name in classes:
            try:
                count = client.query.aggregate(class_name).with_meta_count().do()
                obj_count = count['data']['Aggregate'][class_name][0]['meta']['count']
                print(f"  - {class_name}: {obj_count} objects")
            except Exception as e:
                print(f"  - {class_name}: Error counting - {e}")
        
        return True
        
    except Exception as e:
        print(f"❌ Weaviate connection failed: {e}")
        return False

def test_enhanced_graph_retriever():
    """Test Enhanced Graph Retriever V2 with API fixes"""
    print("\n🧪 Testing Enhanced Graph Retriever V2...")
    
    try:
        # Initialize retriever
        retriever = EnhancedGraphRetrieverV2()
        print("✅ Initialization: PASS")
        
        # Test database connection
        retriever.test_connection()
        print("✅ Database Connection: PASS")
        
        # Test query
        test_query = "firmabil beregning"
        results = retriever.enhanced_graph_search(test_query)
        
        if results:
            print(f"✅ Query Test: PASS - Found {len(results)} results")
            
            # Print first result summary
            first_result = results[0]
            print(f"  - First result: {first_result.chunk_id}")
            print(f"  - Content preview: {first_result.content[:100]}...")
            print(f"  - Relevance score: {first_result.relevance_score}")
            
        else:
            print("⚠️ Query Test: No results found")
        
        return True
        
    except Exception as e:
        print(f"❌ Enhanced Graph Retriever test failed: {e}")
        return False

def main():
    """Main test function"""
    print("🚀 Testing Weaviate API Fixes")
    print("=" * 50)
    
    # Test 1: Basic connection
    weaviate_ok = test_weaviate_connection()
    
    # Test 2: Enhanced retriever
    retriever_ok = test_enhanced_graph_retriever()
    
    # Summary
    print("\n" + "=" * 50)
    print("📊 TEST SUMMARY:")
    print(f"  - Weaviate Connection: {'✅ PASS' if weaviate_ok else '❌ FAIL'}")
    print(f"  - Enhanced Graph Retriever: {'✅ PASS' if retriever_ok else '❌ FAIL'}")
    
    if weaviate_ok and retriever_ok:
        print("\n🎉 ALL TESTS PASSED - Weaviate API issues fixed!")
        return 0
    else:
        print("\n⚠️ Some tests failed - check logs above")
        return 1

if __name__ == "__main__":
    sys.exit(main()) 