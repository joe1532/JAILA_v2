#!/usr/bin/env python3
"""
TRULY DETAILED Phase 5A Enhanced Subsumption Test
Shows ALL intermediate calculations, step-by-step reasoning, and detailed analysis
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

def detailed_rag_simulation(query, context="§33A udlandslempelse"):
    """
    Detailed RAG simulation showing step-by-step retrieval process
    """
    print(f"\n🔍 DETAILED RAG SIMULATION for: '{query}'")
    print("=" * 80)
    
    # Simulate retrieval steps
    print("📝 Step 1: Query preprocessing...")
    processed_query = query.lower().replace(",", "").strip()
    print(f"   Original: {query}")
    print(f"   Processed: {processed_query}")
    
    print("\n🎯 Step 2: Semantic search simulation...")
    
    # Simulate legal sources with detailed metadata
    legal_sources = [
        {
            "source": "Ligningsloven § 33A, stk. 1",
            "content": "En person, der er skattepligtig efter kildeskattelovens § 1, og som erhverver indkomst ved arbejde udført i udlandet, kan ved opgørelsen af den skattepligtige indkomst fradrage den del af den udenlandske indkomst, som beskattes i udlandet.",
            "relevance_score": 0.95,
            "chunk_id": "LL_33A_STK1_001",
            "law_reference": "LBK nr 1735 af 17/08/2023 § 33A",
            "semantic_keywords": ["skattepligtig", "arbejde udført i udlandet", "udenlandsk indkomst", "beskattes i udlandet"]
        },
        {
            "source": "Ligningsloven § 33A, stk. 2", 
            "content": "Fradrag efter stk. 1 gives kun, hvis der mellem Danmark og det pågældende land er indgået en overenskomst til undgåelse af dobbeltbeskatning, som indeholder en bestemmelse om, at Danmark som bopælsstat skal lempe dobbeltbeskatning ved at give fradrag for skat betalt i kildestaten.",
            "relevance_score": 0.89,
            "chunk_id": "LL_33A_STK2_001", 
            "law_reference": "LBK nr 1735 af 17/08/2023 § 33A",
            "semantic_keywords": ["dobbeltbeskatningsoverenskomst", "bopælsstat", "kildestaten", "fradrag for skat"]
        },
        {
            "source": "Kildeskatteloven § 1, stk. 1",
            "content": "Pligt til at svare indkomstskat til staten påhviler personer, der har bopæl her i landet, personer, der uden at have bopæl her opholder sig her i et tidsrum af over 6 måneder, samt danske statsborgere, der har bopæl i udlandet.",
            "relevance_score": 0.82,
            "chunk_id": "KSL_1_STK1_001",
            "law_reference": "LBK nr 460 af 11/04/2025 § 1",
            "semantic_keywords": ["skattepligtig", "bopæl", "danske statsborgere", "udlandet"]
        },
        {
            "source": "JURV 2025-1 C.A.2.1.3",
            "content": "Ved vurdering af § 33A skal det kontrolleres, at personen er fuldt skattepligtig efter kildeskatteloven, at arbejdet er udført fysisk i udlandet, og at der er betalt endelig skat i det pågældende land.",
            "relevance_score": 0.87,
            "chunk_id": "JURV_CA213_001",
            "law_reference": "JURV 2025-1 C.A.2.1.3",
            "semantic_keywords": ["fuldt skattepligtig", "fysisk i udlandet", "endelig skat", "vurdering"]
        },
        {
            "source": "Den Nordiske DBO Artikel 23",
            "content": "Danmark skal som bopælsstat lempe dobbeltbeskatning ved at give fradrag for indkomstskat betalt til den anden kontraherende stat.",
            "relevance_score": 0.78,
            "chunk_id": "DBO_NORDIC_ART23_001",
            "law_reference": "Den Nordiske DBO Artikel 23",
            "semantic_keywords": ["bopælsstat", "lempe dobbeltbeskatning", "fradrag", "indkomstskat"]
        }
    ]
    
    print(f"   Found {len(legal_sources)} relevant sources")
    for i, source in enumerate(legal_sources, 1):
        print(f"   {i}. {source['source']} (relevance: {source['relevance_score']:.3f})")
    
    print(f"\n📊 Step 3: Source ranking and filtering...")
    high_relevance = [s for s in legal_sources if s['relevance_score'] > 0.85]
    print(f"   High relevance sources (>0.85): {len(high_relevance)}")
    
    print(f"\n✅ Step 4: Legal context compilation...")
    total_chars = sum(len(s['content']) for s in legal_sources)
    print(f"   Total legal text: {total_chars} characters")
    print(f"   Average relevance: {sum(s['relevance_score'] for s in legal_sources)/len(legal_sources):.3f}")
    
    # Return formatted legal context
    context_parts = []
    for source in legal_sources:
        context_parts.append(f"**{source['source']}** (relevance: {source['relevance_score']:.3f})\n{source['content']}")
    
    return "\n\n".join(context_parts)

def run_truly_detailed_test():
    """
    Run truly detailed Phase 5A test showing ALL intermediate steps
    """
    print("🚀 TRULY DETAILED PHASE 5A ENHANCED SUBSUMPTION TEST")
    print("=" * 80)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("This test shows ALL intermediate calculations and reasoning steps")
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
    
    # Create system with detailed logging
    print("\n🔧 SYSTEM CREATION WITH DETAILED LOGGING")
    print("-" * 50)
    
    start_time = time.time()
    system = create_hybrid_phase_5a_system()
    setup_time = time.time() - start_time
    
    print(f"✅ System created in {setup_time:.6f} seconds")
    print(f"   System type: {type(system).__name__}")
    print(f"   System available: {system is not None}")
    
    # Test case with detailed step-by-step analysis
    print("\n" + "="*80)
    print("📋 DETAILED TEST CASE: Peter Jensen § 33A Analysis")
    print("="*80)
    
    # Define test facts with detailed metadata
    facts = [
        "Peter Jensen er fuldt skattepligtig i Danmark",
        "Peter Jensen arbejder i Tyskland for en tysk virksomhed", 
        "Peter Jensen udfører arbejdet fysisk i Tyskland",
        "Peter Jensen betaler indkomstskat i Tyskland",
        "Der findes en dobbeltbeskatningsoverenskomst mellem Danmark og Tyskland"
    ]
    
    # Define legal rule with detailed structure
    rule = "Ligningslovens § 33A, stk. 1: En person, der er skattepligtig efter kildeskattelovens § 1, og som erhverver indkomst ved arbejde udført i udlandet, kan ved opgørelsen af den skattepligtige indkomst fradrage den del af den udenlandske indkomst, som beskattes i udlandet."
    
    print(f"📝 FACTS TO ANALYZE ({len(facts)} facts):")
    for i, fact in enumerate(facts, 1):
        print(f"   {i}. {fact}")
    
    print(f"\n⚖️ LEGAL RULE:")
    print(f"   {rule}")
    
    # Get comprehensive legal context
    print(f"\n🔍 RETRIEVING COMPREHENSIVE LEGAL CONTEXT...")
    legal_context = detailed_rag_simulation("§ 33A udlandslempelse Peter Jensen Tyskland", "§33A")
    
    print(f"\n📚 LEGAL CONTEXT RETRIEVED:")
    print(f"   Context length: {len(legal_context)} characters")
    print(f"   Context preview: {legal_context[:200]}...")
    
    # Run detailed subsumption analysis
    print(f"\n🧠 RUNNING DETAILED SUBSUMPTION ANALYSIS...")
    print("-" * 50)
    
    analysis_start = time.time()
    
    try:
        # Call the subsumption analysis
        result = system.analyze_subsumption(
            facts=facts,
            rule=rule, 
            legal_context=legal_context
        )
        
        analysis_time = time.time() - analysis_start
        
        print(f"✅ Analysis completed in {analysis_time:.3f} seconds")
        
        # DETAILED RESULT BREAKDOWN
        print(f"\n" + "="*80)
        print("📊 DETAILED SUBSUMPTION ANALYSIS RESULTS")
        print("="*80)
        
        print(f"\n🎯 OVERALL ASSESSMENT:")
        print(f"   Overall Confidence: {result.overall_confidence:.6f}")
        print(f"   LLM Confidence: {result.llm_confidence:.6f}")
        print(f"   Embedding Confidence: {result.embedding_confidence:.6f}")
        print(f"   Processing Time: {analysis_time:.3f}s")
        
        print(f"\n🔗 HYBRID ANALYSIS DETAILS:")
        print(f"   Total Hybrid Matches: {len(result.hybrid_matches)}")
        print(f"   Identified Gaps: {len(result.identified_gaps)}")
        
        # Show detailed hybrid matches
        if result.hybrid_matches:
            print(f"\n📋 DETAILED HYBRID MATCHES:")
            for i, match in enumerate(result.hybrid_matches[:10], 1):  # Show first 10
                print(f"   {i}. Fact: '{match.get('fact', 'N/A')}'")
                print(f"      Rule Element: '{match.get('rule_element', 'N/A')}'")
                print(f"      Similarity: {match.get('similarity', 0):.6f}")
                print(f"      Match Type: {match.get('match_type', 'N/A')}")
                print()
        
        # Show identified gaps
        if result.identified_gaps:
            print(f"\n⚠️ IDENTIFIED GAPS:")
            for i, gap in enumerate(result.identified_gaps, 1):
                print(f"   {i}. {gap}")
        
        # Show legal conclusion
        print(f"\n⚖️ DETAILED LEGAL CONCLUSION:")
        print(f"   Length: {len(result.legal_conclusion)} characters")
        print(f"   Conclusion: {result.legal_conclusion}")
        
        # Save detailed data
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        json_file = f"TRULY_DETAILED_PHASE_5A_DATA_{timestamp}.json"
        
        detailed_data = {
            "test_timestamp": datetime.now().isoformat(),
            "system_setup_time": setup_time,
            "analysis_time": analysis_time,
            "facts": facts,
            "rule": rule,
            "legal_context_length": len(legal_context),
            "results": {
                "overall_confidence": result.overall_confidence,
                "llm_confidence": result.llm_confidence,
                "embedding_confidence": result.embedding_confidence,
                "hybrid_matches_count": len(result.hybrid_matches),
                "identified_gaps_count": len(result.identified_gaps),
                "legal_conclusion": result.legal_conclusion,
                "hybrid_matches": result.hybrid_matches[:20],  # First 20 matches
                "identified_gaps": result.identified_gaps
            }
        }
        
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(detailed_data, f, indent=2, ensure_ascii=False)
        
        print(f"\n💾 DETAILED DATA SAVED: {json_file}")
        print(f"🎯 TRULY DETAILED TEST COMPLETED SUCCESSFULLY!")
        
    except Exception as e:
        print(f"\n❌ DETAILED ANALYSIS FAILED:")
        print(f"   Error: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    run_truly_detailed_test() 