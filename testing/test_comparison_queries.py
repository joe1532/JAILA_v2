#!/usr/bin/env python3
"""Test SimpleRAG with comparison queries across different laws"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def test_comparison_queries():
    """Test SimpleRAG with comparison queries"""
    
    print("🚀 Testing SimpleRAG - Sammenlignende spørgsmål")
    print("=" * 70)
    
    try:
        from core.simple_rag import SimpleRAG, RAGConfig
        
        # Configure SimpleRAG for comparison queries
        config = RAGConfig(
            verbose=True,
            max_documents=6,  # More docs for comparisons
            search_type="auto",
            temperature=0.1,
            max_tokens=1500   # Longer answers for comparisons
        )
        
        # Initialize
        print("🔧 Initializing SimpleRAG...")
        rag = SimpleRAG(config)
        
        # Test queries
        test_queries = [
            "Hvad er forskellen på Ligningslovens § 15 P og § 15 O?",
            "Hvad er forskellen på Kildeskattelovens § 1 og § 2?", 
            "Hvad er forskellen på Aktieavancebeskatningslovens § 19 B og § 19 C?",
            "Hvad er forskellen på Ligningslovens § 16 og § 16 A?"
        ]
        
        results = []
        
        for i, query in enumerate(test_queries, 1):
            print(f"\n{'='*70}")
            print(f"🔍 TEST {i}: {query}")
            print(f"{'='*70}")
            
            try:
                response = rag.ask(query)
                results.append(response)
                
                print(f"💡 SVAR:")
                print(f"   {response.answer}")
                
                print(f"\n📊 METADATA:")
                print(f"   Confidence: {response.confidence:.2f}")
                print(f"   Documents: {len(response.sources)}")
                print(f"   Template: {response.metadata.get('template_used')}")
                
                print(f"\n📚 KILDER:")
                for j, source in enumerate(response.sources, 1):
                    title = source.get('title', 'No title')
                    paragraph = source.get('paragraph', '')
                    law_name = source.get('law_number', '')
                    text_preview = source.get('text', '')[:80] + "..."
                    print(f"   {j}. {title} {paragraph} ({law_name})")
                    print(f"      {text_preview}")
                
                # Quality assessment
                if "beklager" in response.answer.lower() or "fejl" in response.answer.lower():
                    print("❌ ERROR IN RESPONSE")
                elif response.confidence > 0.7:
                    print("✅ HIGH CONFIDENCE RESPONSE")
                elif response.confidence > 0.5:
                    print("⚠️ MEDIUM CONFIDENCE RESPONSE") 
                else:
                    print("❌ LOW CONFIDENCE RESPONSE")
                
                # Check if both paragraphs are mentioned
                query_lower = query.lower()
                if "§ 15 p" in query_lower and "§ 15 o" in query_lower:
                    has_15p = "15 p" in response.answer.lower() or "15p" in response.answer.lower()
                    has_15o = "15 o" in response.answer.lower() or "15o" in response.answer.lower()
                    if has_15p and has_15o:
                        print("✅ BOTH PARAGRAPHS ADDRESSED")
                    else:
                        print("⚠️ MISSING PARAGRAPH COVERAGE")
                        
                elif "§ 1" in query_lower and "§ 2" in query_lower:
                    has_1 = "§ 1" in response.answer or "paragraf 1" in response.answer.lower()
                    has_2 = "§ 2" in response.answer or "paragraf 2" in response.answer.lower()
                    if has_1 and has_2:
                        print("✅ BOTH PARAGRAPHS ADDRESSED")
                    else:
                        print("⚠️ MISSING PARAGRAPH COVERAGE")
                        
                elif "§ 19 b" in query_lower and "§ 19 c" in query_lower:
                    has_19b = "19 b" in response.answer.lower() or "19b" in response.answer.lower()
                    has_19c = "19 c" in response.answer.lower() or "19c" in response.answer.lower()
                    if has_19b and has_19c:
                        print("✅ BOTH PARAGRAPHS ADDRESSED")
                    else:
                        print("⚠️ MISSING PARAGRAPH COVERAGE")
                        
                elif "§ 16 a" in query_lower and "§ 16" in query_lower:
                    has_16 = "§ 16" in response.answer and "§ 16 a" not in response.answer
                    has_16a = "16 a" in response.answer.lower() or "16a" in response.answer.lower()
                    if has_16 and has_16a:
                        print("✅ BOTH PARAGRAPHS ADDRESSED")
                    else:
                        print("⚠️ MISSING PARAGRAPH COVERAGE")
                
            except Exception as e:
                print(f"❌ TEST {i} FAILED: {e}")
                import traceback
                traceback.print_exc()
        
        # Summary
        print(f"\n{'='*70}")
        print(f"📋 SAMMENFATNING")
        print(f"{'='*70}")
        
        successful_tests = [r for r in results if "beklager" not in r.answer.lower()]
        high_confidence = [r for r in results if r.confidence > 0.7]
        comparison_templates = [r for r in results if r.metadata.get('template_used') == 'comparison']
        
        print(f"✅ Successful responses: {len(successful_tests)}/{len(test_queries)}")
        print(f"🎯 High confidence: {len(high_confidence)}/{len(test_queries)}")
        print(f"🔄 Comparison template used: {len(comparison_templates)}/{len(test_queries)}")
        
        # Average metrics
        if results:
            avg_confidence = sum(r.confidence for r in results) / len(results)
            avg_docs = sum(len(r.sources) for r in results) / len(results)
            print(f"📊 Average confidence: {avg_confidence:.2f}")
            print(f"📚 Average documents: {avg_docs:.1f}")
        
        if len(successful_tests) == len(test_queries):
            print(f"\n🎉 ALL COMPARISON TESTS SUCCESSFUL!")
        else:
            print(f"\n⚠️ {len(test_queries) - len(successful_tests)} tests had issues")
        
    except Exception as e:
        print(f"❌ Test setup failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_comparison_queries() 