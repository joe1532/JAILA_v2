#!/usr/bin/env python3
"""
Test script to verify the multihop RAG fix
"""

from core.multihop_rag import MultihopRAG

def test_multihop_fix():
    """Test that multihop RAG generates proper answers without errors"""
    print("🧪 Testing multihop RAG fix...")
    
    try:
        # Initialize the multihop RAG
        rag = MultihopRAG()
        print("✅ MultihopRAG initialized successfully")
        
        # Test with a simple query
        test_query = "Hvad er skattepligt efter kildeskatteloven § 1?"
        print(f"🔍 Testing query: {test_query}")
        
        result = rag.ask(test_query)
        print("✅ Query processed successfully")
        
        # Check the results
        print(f"📊 Complexity: {result.complexity.value}")
        print(f"📝 Sub-questions generated: {len(result.sub_questions)}")
        print(f"🔗 Hops executed: {len(result.hop_results)}")
        
        # Check each hop result
        for i, hop in enumerate(result.hop_results):
            print(f"  Hop {i+1}: {hop.question[:50]}...")
            if "Beklager, kunne ikke generere svar" in hop.answer:
                print(f"  ❌ Error in hop {i+1}: {hop.answer}")
                return False
            else:
                print(f"  ✅ Hop {i+1} successful: {len(hop.answer)} chars")
        
        # Check final answer
        if "Beklager, kunne ikke generere svar" in result.final_answer:
            print(f"❌ Error in final answer: {result.final_answer}")
            return False
        else:
            print(f"✅ Final answer generated: {len(result.final_answer)} chars")
        
        print("🎉 All tests passed! The fix is working correctly.")
        return True
        
    except Exception as e:
        print(f"❌ Test failed with error: {e}")
        return False

if __name__ == "__main__":
    test_multihop_fix() 