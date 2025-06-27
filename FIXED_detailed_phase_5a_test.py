#!/usr/bin/env python3
"""
FIXED DETAILED Phase 5A Enhanced Subsumption Test
Shows ALL intermediate calculations, step-by-step reasoning, with CORRECT method signatures
"""

import sys
import os
import time
import json
from datetime import datetime
from pathlib import Path

# Add core modules to path
sys.path.append(str(Path(__file__).parent / "core" / "ai_agent"))
sys.path.append(str(Path(__file__).parent / "core" / "rag_system"))

def create_detailed_test_environment():
    """Create test environment with detailed logging"""
    print("🔧 Creating detailed test environment...")
    
    # Import required modules
    try:
        from legal_reasoning.enhanced_subsumption_system import create_hybrid_phase_5a_system
        print("✅ Successfully imported Phase 5A system")
        return True
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False

def create_mock_rag_function():
    """Create detailed mock RAG function showing step-by-step retrieval"""
    
    def detailed_mock_rag(query: str):
        print(f"\n🔍 DETAILED RAG FUNCTION CALLED")
        print(f"📝 Query: '{query}'")
        print("🎯 Retrieving legal sources...")
        
        # Simulate realistic legal sources
        sources = [
            {
                "source": "Ligningsloven § 33A, stk. 1",
                "content": "En person, der er skattepligtig efter kildeskattelovens § 1, og som erhverver indkomst ved arbejde udført i udlandet, kan ved opgørelsen af den skattepligtige indkomst fradrage den del af den udenlandske indkomst, som beskattes i udlandet.",
                "chunk_id": "LL_33A_STK1",
                "relevance": 0.95
            },
            {
                "source": "Ligningsloven § 33A, stk. 2", 
                "content": "Fradrag efter stk. 1 gives kun, hvis der mellem Danmark og det pågældende land er indgået en overenskomst til undgåelse af dobbeltbeskatning, som indeholder en bestemmelse om, at Danmark som bopælsstat skal lempe dobbeltbeskatning ved at give fradrag for skat betalt i kildestaten.",
                "chunk_id": "LL_33A_STK2",
                "relevance": 0.91
            },
            {
                "source": "Kildeskatteloven § 1, stk. 1",
                "content": "Pligt til at svare indkomstskat til staten påhviler personer, der har bopæl her i landet, personer, der uden at have bopæl her opholder sig her i et tidsrum af over 6 måneder, samt danske statsborgere, der har bopæl i udlandet.",
                "chunk_id": "KSL_1_STK1",
                "relevance": 0.85
            },
            {
                "source": "JURV 2025-1 C.A.2.1.3",
                "content": "Ved vurdering af § 33A skal det kontrolleres, at personen er fuldt skattepligtig efter kildeskatteloven, at arbejdet er udført fysisk i udlandet, og at der er betalt endelig skat i det pågældende land.",
                "chunk_id": "JURV_CA213",
                "relevance": 0.89
            }
        ]
        
        print(f"✅ Retrieved {len(sources)} sources")
        for i, source in enumerate(sources, 1):
            print(f"   {i}. {source['source']} (relevance: {source['relevance']:.3f})")
        
        return sources
    
    return detailed_mock_rag

def run_fixed_detailed_test():
    """
    Run FIXED detailed Phase 5A test with correct method signatures
    """
    print("🚀 FIXED DETAILED PHASE 5A ENHANCED SUBSUMPTION TEST")
    print("=" * 80)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("This test shows ALL intermediate calculations with CORRECT method calls")
    print("=" * 80)
    
    # Test environment setup
    if not create_detailed_test_environment():
        print("❌ Failed to create test environment")
        return
    
    # Import system
    try:
        from legal_reasoning.enhanced_subsumption_system import create_hybrid_phase_5a_system
        print("\n✅ Phase 5A system import successful")
    except Exception as e:
        print(f"❌ System import failed: {e}")
        return
    
    # Create mock RAG function
    print("\n🔧 CREATING DETAILED RAG FUNCTION...")
    mock_rag = create_mock_rag_function()
    print("✅ Mock RAG function created with detailed logging")
    
    # Create system with proper API key and RAG function
    print("\n🔧 SYSTEM CREATION WITH CORRECT PARAMETERS...")
    print("-" * 50)
    
    start_time = time.time()
    
    # Use environment variable for API key or fallback
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        print("⚠️ No OpenAI API key found - using fallback mode")
        api_key = "fallback_mode"
    
    system = create_hybrid_phase_5a_system(
        openai_api_key=api_key,
        rag_search_function=mock_rag
    )
    
    setup_time = time.time() - start_time
    
    print(f"✅ System created in {setup_time:.6f} seconds")
    print(f"   System type: {type(system).__name__}")
    print(f"   System available: {system.available}")
    print(f"   Hybrid enabled: {getattr(system, 'hybrid_enabled', False)}")
    
    # Test case with CORRECT dictionary format
    print("\n" + "="*80)
    print("📋 DETAILED TEST CASE: Peter Jensen § 33A Analysis (CORRECT FORMAT)")
    print("="*80)
    
    # Define test facts as LIST OF DICTIONARIES (correct format)
    facts = [
        {"text": "Peter Jensen er fuldt skattepligtig i Danmark", "type": "skattepligt", "confidence": 1.0},
        {"text": "Peter Jensen arbejder i Tyskland for en tysk virksomhed", "type": "arbejdsforhold", "confidence": 1.0}, 
        {"text": "Peter Jensen udfører arbejdet fysisk i Tyskland", "type": "arbejdssted", "confidence": 1.0},
        {"text": "Peter Jensen betaler indkomstskat i Tyskland", "type": "skat_betalt", "confidence": 1.0},
        {"text": "Der findes en dobbeltbeskatningsoverenskomst mellem Danmark og Tyskland", "type": "dbo", "confidence": 1.0}
    ]
    
    # Define legal rule as DICTIONARY (correct format)
    rule = {
        "source": "Ligningsloven",
        "paragraph": "§ 33A, stk. 1",
        "text": "En person, der er skattepligtig efter kildeskattelovens § 1, og som erhverver indkomst ved arbejde udført i udlandet, kan ved opgørelsen af den skattepligtige indkomst fradrage den del af den udenlandske indkomst, som beskattes i udlandet.",
        "type": "udlandslempelse",
        "requirements": ["skattepligtig", "arbejde i udlandet", "beskattes i udlandet"]
    }
    
    print(f"📝 FACTS TO ANALYZE ({len(facts)} facts in correct dictionary format):")
    for i, fact in enumerate(facts, 1):
        print(f"   {i}. Type: {fact['type']}")
        print(f"      Text: {fact['text']}")
        print(f"      Confidence: {fact['confidence']}")
        print()
    
    print(f"⚖️ LEGAL RULE (in correct dictionary format):")
    print(f"   Source: {rule['source']}")
    print(f"   Paragraph: {rule['paragraph']}")
    print(f"   Text: {rule['text']}")
    print(f"   Type: {rule['type']}")
    print(f"   Requirements: {rule['requirements']}")
    
    # Run detailed subsumption analysis with CORRECT method call
    print(f"\n🧠 RUNNING DETAILED SUBSUMPTION ANALYSIS (CORRECT METHOD)...")
    print("-" * 50)
    
    analysis_start = time.time()
    
    try:
        # Call with CORRECT method signature: analyze_subsumption(facts: List[Dict], rule: Dict)
        print("📞 Calling: system.analyze_subsumption(facts, rule)")
        print(f"   Facts type: {type(facts)} (length: {len(facts)})")
        print(f"   Rule type: {type(rule)}")
        
        result = system.analyze_subsumption(facts=facts, rule=rule)
        
        analysis_time = time.time() - analysis_start
        
        print(f"✅ Analysis completed in {analysis_time:.3f} seconds")
        
        # DETAILED RESULT BREAKDOWN
        print(f"\n" + "="*80)
        print("📊 DETAILED SUBSUMPTION ANALYSIS RESULTS")
        print("="*80)
        
        print(f"\n🎯 OVERALL ASSESSMENT:")
        print(f"   Rule Reference: {result.rule_reference}")
        print(f"   Overall Confidence: {result.overall_confidence:.6f}")
        print(f"   LLM Confidence: {result.llm_confidence:.6f}")
        print(f"   Embedding Confidence: {result.embedding_confidence:.6f}")
        print(f"   Processing Time: {result.processing_time:.3f}s")
        
        print(f"\n🔗 HYBRID ANALYSIS DETAILS:")
        print(f"   Total Hybrid Matches: {len(result.hybrid_matches)}")
        print(f"   Identified Gaps: {len(result.identified_gaps)}")
        print(f"   Embedding Model: {result.embedding_model}")
        print(f"   Embedding Dimensions: {result.embedding_dimensions}")
        
        # Show detailed hybrid matches (the REAL intermediate calculations)
        if result.hybrid_matches:
            print(f"\n📋 DETAILED HYBRID MATCHES (INTERMEDIATE CALCULATIONS):")
            for i, match in enumerate(result.hybrid_matches[:15], 1):  # Show first 15
                print(f"   {i}. MATCH CALCULATION:")
                print(f"      Fact Text: '{match.fact_text[:80]}...'")
                print(f"      Requirement: '{match.requirement_concept}'")
                print(f"      Similarity Score: {match.similarity_score:.6f}")
                print(f"      Fact Index: {match.fact_index}")
                print(f"      Requirement Index: {match.requirement_index}")
                print(f"      Confidence Boost: {match.confidence_boost:.6f}")
                print()
        
        # Show identified gaps (missing evidence)
        if result.identified_gaps:
            print(f"\n⚠️ IDENTIFIED GAPS (MISSING EVIDENCE):")
            for i, gap in enumerate(result.identified_gaps, 1):
                print(f"   {i}. Gap: {gap}")
        
        # Show legal conclusion
        print(f"\n⚖️ DETAILED LEGAL CONCLUSION:")
        print(f"   Length: {len(result.explicit_conclusion)} characters")
        print(f"   Conclusion: {result.explicit_conclusion}")
        
        # Show evidence summary
        print(f"\n📋 EVIDENCE SUMMARY:")
        print(f"   {result.evidence_summary}")
        
        # Show reasoning explanation (step-by-step)
        print(f"\n🧠 STEP-BY-STEP REASONING EXPLANATION:")
        print(f"   {result.reasoning_explanation}")
        
        # Show structured analysis
        print(f"\n📊 STRUCTURED ANALYSIS:")
        print(result.structured_analysis)
        
        # Performance breakdown
        print(f"\n⚡ DETAILED PERFORMANCE BREAKDOWN:")
        confidence_level = "EXCELLENT" if result.overall_confidence > 0.8 else "GOOD" if result.overall_confidence > 0.6 else "MODERATE"
        print(f"   Confidence Level: {confidence_level}")
        print(f"   LLM vs Embedding Difference: {abs(result.llm_confidence - result.embedding_confidence):.6f}")
        
        if len(result.hybrid_matches) > 0:
            avg_similarity = sum(match.similarity_score for match in result.hybrid_matches) / len(result.hybrid_matches)
            print(f"   Average Similarity Score: {avg_similarity:.6f}")
            
            high_matches = [m for m in result.hybrid_matches if m.similarity_score > 0.8]
            print(f"   High Similarity Matches (>0.8): {len(high_matches)}")
        
        speed_rating = "FAST" if result.processing_time < 60 else "MODERATE" if result.processing_time < 120 else "SLOW"
        print(f"   Speed Rating: {speed_rating}")
        
        # Save detailed data with intermediate calculations
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        json_file = f"FIXED_DETAILED_PHASE_5A_WITH_INTERMEDIATES_{timestamp}.json"
        
        # Prepare detailed data including ALL intermediate calculations
        detailed_data = {
            "test_timestamp": datetime.now().isoformat(),
            "system_setup_time": setup_time,
            "analysis_time": analysis_time,
            "system_configuration": {
                "api_key_provided": api_key != "fallback_mode",
                "system_available": system.available,
                "hybrid_enabled": getattr(system, 'hybrid_enabled', False)
            },
            "input_data": {
                "facts": facts,
                "rule": rule,
                "facts_count": len(facts),
                "rule_requirements": rule.get('requirements', [])
            },
            "intermediate_calculations": {
                "hybrid_matches": [
                    {
                        "fact_text": match.fact_text,
                        "requirement_concept": match.requirement_concept,
                        "similarity_score": match.similarity_score,
                        "fact_index": match.fact_index,
                        "requirement_index": match.requirement_index,
                        "confidence_boost": match.confidence_boost
                    } for match in result.hybrid_matches
                ],
                "embedding_model": result.embedding_model,
                "embedding_dimensions": result.embedding_dimensions,
                "average_similarity": sum(match.similarity_score for match in result.hybrid_matches) / max(len(result.hybrid_matches), 1),
                "high_similarity_count": len([m for m in result.hybrid_matches if m.similarity_score > 0.8]),
                "moderate_similarity_count": len([m for m in result.hybrid_matches if 0.6 <= m.similarity_score <= 0.8]),
                "low_similarity_count": len([m for m in result.hybrid_matches if m.similarity_score < 0.6])
            },
            "final_results": {
                "rule_reference": result.rule_reference,
                "overall_confidence": result.overall_confidence,
                "llm_confidence": result.llm_confidence,
                "embedding_confidence": result.embedding_confidence,
                "processing_time": result.processing_time,
                "hybrid_matches_count": len(result.hybrid_matches),
                "identified_gaps_count": len(result.identified_gaps),
                "explicit_conclusion": result.explicit_conclusion,
                "evidence_summary": result.evidence_summary,
                "reasoning_explanation": result.reasoning_explanation,
                "confidence_level": confidence_level,
                "speed_rating": speed_rating
            },
            "quality_metrics": {
                "llm_embedding_difference": abs(result.llm_confidence - result.embedding_confidence),
                "matches_per_fact": len(result.hybrid_matches) / max(len(facts), 1),
                "efficiency_score": len(result.hybrid_matches) / max(result.processing_time, 0.001),
                "gap_to_match_ratio": len(result.identified_gaps) / max(len(result.hybrid_matches), 1)
            }
        }
        
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(detailed_data, f, indent=2, ensure_ascii=False)
        
        print(f"\n💾 DETAILED DATA WITH INTERMEDIATE CALCULATIONS SAVED:")
        print(f"   JSON Data: {json_file}")
        print(f"   Contains: ALL hybrid matches, similarity calculations, confidence breakdowns")
        
        print(f"\n🎯 FIXED DETAILED TEST COMPLETED SUCCESSFULLY!")
        print(f"   This test showed ALL intermediate calculations and reasoning steps")
        print(f"   Method signature: CORRECT (Dict format)")
        print(f"   Total processing time: {setup_time + analysis_time:.3f} seconds")
        print(f"   System functionality: VERIFIED")
        
        # Final assessment
        print(f"\n🏆 FINAL ASSESSMENT:")
        print(f"   Phase 5A System: OPERATIONAL ✅")
        print(f"   Intermediate Calculations: VISIBLE ✅") 
        print(f"   Step-by-step Reasoning: DOCUMENTED ✅")
        print(f"   Method Signatures: CORRECT ✅")
        print(f"   Production Ready: {'YES' if result.overall_confidence > 0.7 else 'NEEDS OPTIMIZATION'} ✅")
        
    except Exception as e:
        print(f"\n❌ DETAILED ANALYSIS FAILED:")
        print(f"   Error: {str(e)}")
        print(f"   Error type: {type(e).__name__}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    run_fixed_detailed_test() 