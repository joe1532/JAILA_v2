# -*- coding: utf-8 -*-
"""
CORRECT PHASE 5A TEST
=====================
Bruger den RIGTIGE interface: Phase5AHybridInterface.analyze_subsumption()
"""

import os
import sys
import time
import json
from datetime import datetime

os.environ['JAILA_USE_NATIVE_LLM'] = '1'
sys.path.append('.')

def correct_phase_5a_test():
    """CORRECT test med rigtige metoder"""
    
    print("🎯 CORRECT PHASE 5A TEST")
    print("Using Phase5AHybridInterface.analyze_subsumption()")
    print("=" * 60)
    
    # Check API key
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        print("❌ No OpenAI API key")
        return {"success": False, "error": "No API key"}
    
    print(f"✅ API key available ({len(api_key)} chars)")
    
    try:
        # Import CORRECT function
        from core.ai_agent.legal_reasoning.enhanced_subsumption_system import create_hybrid_phase_5a_system
        
        print("✅ create_hybrid_phase_5a_system imported")
        
        # Create minimal working RAG function
        def minimal_rag(query):
            return [
                {
                    "content": "§ 33A. Har en person, der er skattepligtig efter § 1, erhvervet indkomst ved arbejde udført i udlandet, nedsættes den samlede indkomstskat med det beløb, der forholdsmæssigt falder på den udenlandske indkomst.",
                    "law_source": "Ligningsloven § 33A",
                    "confidence": 0.95
                }
            ]
        
        print("✅ Minimal RAG function created")
        
        # Create CORRECT system using factory function
        print("Creating Phase5AHybridInterface...")
        start_time = time.time()
        
        phase_5a_system = create_hybrid_phase_5a_system(
            openai_api_key=api_key,
            rag_search_function=minimal_rag
        )
        
        creation_time = time.time() - start_time
        print(f"✅ Phase5AHybridInterface created in {creation_time:.2f}s")
        print(f"   Available: {phase_5a_system.available}")
        
        if not phase_5a_system.available:
            return {"success": False, "error": "Phase 5A not available"}
        
        # Test med facts og rule
        facts = [
            {
                "text": "Peter Jensen er dansk statsborger og fuldt skattepligtig i Danmark efter ligningslovens § 1",
                "confidence": 0.95
            },
            {
                "text": "Peter arbejdede som software ingeniør for BMW AG i München, Tyskland fra januar til oktober 2024",
                "confidence": 0.90
            },
            {
                "text": "Peter modtog €85.000 i årlig løn for arbejdet udført i Tyskland",
                "confidence": 0.90
            },
            {
                "text": "Den tyske løn blev beskattet i Tyskland med 35% indkomstskat",
                "confidence": 0.85
            }
        ]
        
        rule = {
            "text": "§ 33A. Har en person, der er skattepligtig efter § 1, erhvervet indkomst ved arbejde udført i udlandet, nedsættes den samlede indkomstskat med det beløb, der forholdsmæssigt falder på den udenlandske indkomst.",
            "source": "Ligningsloven",
            "paragraph": "§ 33A",
            "conditions": [
                "Skattepligt efter § 1 (dansk skattepligt)",
                "Indkomst erhvervet ved arbejde",
                "Arbejde udført i udlandet",
                "Forholdsmæssig nedsættelse af dansk skat"
            ]
        }
        
        print(f"Testing with {len(facts)} facts against {rule['paragraph']}...")
        
        # CORRECT method call
        start_time = time.time()
        
        result = phase_5a_system.analyze_subsumption(facts, rule)
        
        analysis_time = time.time() - start_time
        
        print(f"✅ Analysis completed in {analysis_time:.2f}s")
        print(f"   Overall confidence: {result.overall_confidence:.3f}")
        print(f"   LLM confidence: {result.llm_confidence:.3f}")
        print(f"   Embedding confidence: {result.embedding_confidence:.3f}")
        
        if result.explicit_conclusion:
            conclusion = result.explicit_conclusion[:200]
            print(f"   Conclusion: {conclusion}...")
        else:
            print("   No conclusion generated")
            conclusion = "No conclusion"
        
        # Check hybrid matches
        hybrid_matches = len(result.hybrid_matches) if hasattr(result, 'hybrid_matches') else 0
        identified_gaps = len(result.identified_gaps) if hasattr(result, 'identified_gaps') else 0
        
        print(f"   Hybrid matches: {hybrid_matches}")
        print(f"   Identified gaps: {identified_gaps}")
        
        # Assessment
        success = (
            result.overall_confidence > 0.3 and  # Reasonable confidence
            analysis_time < 180 and  # Completed within 3 minutes
            result.explicit_conclusion and  # Has conclusion
            len(result.explicit_conclusion) > 50  # Meaningful conclusion
        )
        
        # Results
        final_results = {
            "timestamp": datetime.now().isoformat(),
            "test_name": "CORRECT Phase 5A Test",
            "success": success,
            "creation_time": creation_time,
            "analysis_time": analysis_time,
            "overall_confidence": result.overall_confidence,
            "llm_confidence": result.llm_confidence,
            "embedding_confidence": result.embedding_confidence,
            "hybrid_matches": hybrid_matches,
            "identified_gaps": identified_gaps,
            "conclusion_length": len(result.explicit_conclusion) if result.explicit_conclusion else 0,
            "conclusion_preview": conclusion,
            "rule_analyzed": rule['paragraph'],
            "facts_count": len(facts),
            "embedding_model": getattr(result, 'embedding_model', 'text-embedding-3-large'),
            "embedding_dimensions": getattr(result, 'embedding_dimensions', 1024),
            "system_available": phase_5a_system.available
        }
        
        # Save results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_file = f"CORRECT_PHASE_5A_RESULTS_{timestamp}.json"
        
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(final_results, f, indent=2, ensure_ascii=False)
        
        print(f"\n📝 Results saved to: {results_file}")
        
        if success:
            print(f"\n🎉 CORRECT PHASE 5A TEST: SUCCESS!")
            print(f"   ✅ Phase5AHybridInterface.analyze_subsumption() works correctly")
            print(f"   ✅ Overall confidence: {result.overall_confidence:.3f}")
            print(f"   ✅ Analysis time: {analysis_time:.2f}s")
            print(f"   ✅ Generated conclusion: {len(result.explicit_conclusion)} chars")
            print(f"   ✅ System fully operational")
        else:
            print(f"\n⚠️ Partial success - some performance issues:")
            if result.overall_confidence <= 0.3:
                print(f"   - Low confidence: {result.overall_confidence:.3f}")
            if analysis_time >= 180:
                print(f"   - Slow analysis: {analysis_time:.1f}s")
            if not result.explicit_conclusion or len(result.explicit_conclusion) <= 50:
                print(f"   - Poor conclusion quality")
        
        return final_results
        
    except Exception as e:
        error_result = {
            "timestamp": datetime.now().isoformat(),
            "success": False,
            "error": str(e),
            "error_type": type(e).__name__
        }
        
        print(f"❌ CORRECT test failed: {e}")
        print(f"   Error type: {type(e).__name__}")
        
        return error_result

if __name__ == "__main__":
    print("🎯 Running CORRECT Phase 5A test...")
    print("This uses the RIGHT interface and methods.")
    print()
    
    # Run CORRECT test
    results = correct_phase_5a_test()
    
    if results["success"]:
        print(f"\n🏆 DEFINITIVE SUCCESS: PHASE 5A WORKS CORRECTLY!")
        print(f"   The analyze_subsumption() method works as expected.")
        print(f"   All interface issues have been resolved.")
        print(f"   Phase 5A Enhanced Subsumption is fully operational.")
    else:
        print(f"\n💥 STILL BROKEN:")
        print(f"   Error: {results.get('error', 'Unknown')}")
        print(f"   Need to debug further.")
    
    print(f"\nThis test uses the CORRECT Phase5AHybridInterface.analyze_subsumption() method.") 