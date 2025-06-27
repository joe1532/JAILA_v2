#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test Simple RAG Implementation
"""

import sys
import os

# Add project root to path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

def test_simple_rag():
    """Test SimpleRAG with legal queries"""
    
    print("🚀 Testing SimpleRAG Implementation")
    print("=" * 50)
    
    try:
        from core.simple_rag import SimpleRAG, RAGConfig
        
        # Configure SimpleRAG
        config = RAGConfig(
            verbose=True,
            max_documents=5,
            search_type="auto",
            temperature=0.1
        )
        
        # Initialize RAG
        print("🔧 Initializing SimpleRAG...")
        rag = SimpleRAG(config)
        
        # Test queries
        test_queries = [
            "kildeskattelovens § 7, stk. 1",
            "hvad er forskellen på kildeskattelovens § 1, stk. 1, nr. 1 og kildeskattelovens § 7, stk. 1?"
        ]
        
        for i, query in enumerate(test_queries, 1):
            print(f"\n{'='*60}")
            print(f"🔍 TEST {i}: {query}")
            print(f"{'='*60}")
            
            try:
                response = rag.ask(query)
                
                print(f"💡 ANSWER:")
                print(f"   {response.answer}")
                print(f"\n📊 METADATA:")
                print(f"   Confidence: {response.confidence:.2f}")
                print(f"   Documents: {len(response.sources)}")
                print(f"   Template: {response.metadata.get('template_used', 'N/A')}")
                print(f"   Model: {response.metadata.get('model_used', 'N/A')}")
                
                print(f"\n📚 SOURCES:")
                for j, source in enumerate(response.sources, 1):
                    title = source.get('title', 'No title')
                    paragraph = source.get('paragraph', '')
                    text_preview = source.get('text', '')[:100] + "..."
                    
                    print(f"   {j}. {title} {paragraph}")
                    print(f"      {text_preview}")
                
                # Check for quality indicators
                if response.confidence > 0.7:
                    print("✅ HIGH CONFIDENCE RESPONSE")
                elif response.confidence > 0.5:
                    print("⚠️ MEDIUM CONFIDENCE RESPONSE")
                else:
                    print("❌ LOW CONFIDENCE RESPONSE")
                
                # Check for specific issues
                if "beklager" in response.answer.lower():
                    print("⚠️ ERROR IN RESPONSE")
                
                if len(response.sources) == 0:
                    print("❌ NO SOURCES FOUND")
                
            except Exception as e:
                print(f"❌ TEST FAILED: {e}")
                import traceback
                traceback.print_exc()
        
        print(f"\n✅ SimpleRAG testing completed!")
        
    except Exception as e:
        print(f"❌ SimpleRAG initialization failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_simple_rag() 