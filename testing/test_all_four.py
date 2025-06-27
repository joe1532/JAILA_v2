#!/usr/bin/env python3
"""Test all four comparison queries"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from core.simple_rag import SimpleRAG, RAGConfig
    
    print("🔍 Testing All Four Comparison Queries")
    print("=" * 60)
    
    # Quick config
    config = RAGConfig(verbose=False, max_documents=4, max_tokens=600)
    rag = SimpleRAG(config)
    
    queries = [
        "Hvad er forskellen på Ligningslovens § 15 P og § 15 O?",
        "Hvad er forskellen på Kildeskattelovens § 1 og § 2?", 
        "Hvad er forskellen på Aktieavancebeskatningslovens § 19 B og § 19 C?",
        "Hvad er forskellen på Ligningslovens § 16 og § 16 A?"
    ]
    
    results = []
    
    for i, query in enumerate(queries, 1):
        print(f"\n{'='*60}")
        print(f"🔍 TEST {i}: {query}")
        print(f"{'='*60}")
        
        try:
            response = rag.ask(query)
            results.append((query, response, True))
            
            # Show first 200 chars of answer
            answer_preview = response.answer[:200] + "..." if len(response.answer) > 200 else response.answer
            print(f"💡 SVAR: {answer_preview}")
            
            print(f"📊 Confidence: {response.confidence:.2f} | Docs: {len(response.sources)} | Template: {response.metadata.get('template_used')}")
            
            # Quick quality check
            if response.confidence > 0.7:
                print("✅ HIGH CONFIDENCE")
            elif response.confidence > 0.5:
                print("⚠️ MEDIUM CONFIDENCE")
            else:
                print("❌ LOW CONFIDENCE")
                
        except Exception as e:
            print(f"❌ FAILED: {e}")
            results.append((query, None, False))
    
    # Summary
    print(f"\n{'='*60}")
    print(f"📋 SUMMARY")
    print(f"{'='*60}")
    
    successful = sum(1 for _, _, success in results if success)
    avg_confidence = sum(r.confidence for _, r, success in results if success and r) / max(successful, 1)
    
    print(f"✅ Successful: {successful}/{len(queries)}")
    print(f"📊 Average confidence: {avg_confidence:.2f}")
    
    comparison_templates = sum(1 for _, r, success in results if success and r and r.metadata.get('template_used') == 'comparison')
    print(f"🔄 Comparison template used: {comparison_templates}/{successful}")
    
    if successful == len(queries):
        print(f"\n🎉 ALL TESTS SUCCESSFUL!")
    else:
        print(f"\n⚠️ {len(queries) - successful} tests failed")
        
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc() 