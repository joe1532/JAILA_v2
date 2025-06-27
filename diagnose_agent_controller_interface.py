#!/usr/bin/env python3
"""
Diagnose Agent Controller Interface Mismatch
===========================================
Understand exactly why Agent Controller fails to process legal reasoning results correctly
"""

import json
import sys
sys.path.append('.')

def diagnose_process_query_flow():
    """Diagnose the complete process_query flow"""
    
    print("🔬 DIAGNOSING AGENT CONTROLLER PROCESS_QUERY FLOW")
    print("=" * 60)
    
    try:
        from core.ai_agent.agents.agent_controller import AgentController
        from core.ai_agent.legal_reasoning.legal_reasoning_engine import LegalReasoningEngine, ReasoningMode
        
        # Initialize components
        agent_controller = AgentController(verbose=True)
        
        # Test query from ultimate test
        test_query = """PHASE 5A ENHANCED SUBSUMPTION - ULTIMATE TEST

JURIDISK CASE - EFTER SUBSUMPTION FIX

FAKTISKE FORHOLD:
- Person A er fuldt skattepligtig til Danmark efter KSL § 1
- Person A har arbejdet i Sverige i 8 måneder
- Person A modtager løn på 800.000 SEK fra svensk arbejdsgiver  
- Sverige beskatter denne indkomst med 32% (256.000 SEK)
- Danmark vil beskatte samme indkomst med 38% marginal skat

RETSSPØRGSMÅL:
Kan Person A få udlandslempelse efter ligningslovens § 33A stk. 1?"""

        print(f"📋 Test Query Length: {len(test_query)} characters")
        
        # Step 1: Test fact extraction
        print(f"\n1️⃣ TESTING FACT EXTRACTION:")
        facts = agent_controller._extract_facts_from_query_text(test_query)
        print(f"   Facts extracted: {len(facts)}")
        for i, fact in enumerate(facts):
            print(f"   Fact {i+1}: {fact.get('content', 'NO CONTENT')[:60]}...")
        
        # Step 2: Test entity extraction  
        print(f"\n2️⃣ TESTING ENTITY EXTRACTION:")
        entities = agent_controller._extract_entities_from_query_text(test_query)
        print(f"   Entities extracted: {len(entities)}")
        for i, entity in enumerate(entities):
            print(f"   Entity {i+1}: {entity.get('text', 'NO TEXT')} ({entity.get('type', 'NO TYPE')})")
        
        # Step 3: Test research questions
        print(f"\n3️⃣ TESTING RESEARCH QUESTION GENERATION:")
        research_questions = agent_controller._generate_research_questions_from_query(test_query)
        print(f"   Research questions: {len(research_questions)}")
        for i, question in enumerate(research_questions):
            print(f"   Q{i+1}: {question.get('question', 'NO QUESTION')}")
        
        # Step 4: Test research execution (simulated)
        print(f"\n4️⃣ TESTING RESEARCH EXECUTION:")
        from core.ai_agent.agents.agent_controller import CaseAnalysisResult
        
        temp_result = CaseAnalysisResult(
            case_id="temp_query",
            document_path="query_text", 
            phases_completed=[],
            extracted_facts=facts,
            recognized_entities=entities,
            legal_issues=[],
            research_results={}
        )
        
        # Simulate research result
        research_result = {
            'sources': [
                {
                    'title': 'Ligningsloven',
                    'content': '§ 33 A. Har en person, der er skattepligtig efter kildeskattelovens § 1, under ophold uden for riget i mindst 6 måneder erhvervet lønindkomst ved personligt arbejde i tjenesteforhold, nedsættes den samlede indkomstskat.',
                    'chunk_id': 'test-chunk-1',
                    'relevance_score': 0.9,
                    'legal_domain': 'international_tax'
                }
            ]
        }
        
        print(f"   Simulated research sources: {len(research_result['sources'])}")
        
        # Step 5: Test legal reasoning preparation
        print(f"\n5️⃣ TESTING LEGAL REASONING PREPARATION:")
        prepared_facts = agent_controller._prepare_facts_from_query(test_query, facts, entities)
        prepared_research = agent_controller._prepare_research_for_reasoning(research_result)
        
        print(f"   Prepared facts: {len(prepared_facts)}")
        print(f"   Prepared research: {len(prepared_research)}")
        
        # Test fact format
        if prepared_facts:
            print(f"   Sample prepared fact: {prepared_facts[0]}")
        if prepared_research:
            print(f"   Sample prepared research: {prepared_research[0]}")
        
        # Step 6: Test direct legal reasoning
        print(f"\n6️⃣ TESTING DIRECT LEGAL REASONING:")
        reasoning_mode = agent_controller._determine_reasoning_mode_from_query(test_query)
        print(f"   Reasoning mode: {reasoning_mode}")
        
        reasoning_result = agent_controller.legal_reasoning_engine.perform_legal_reasoning(
            case_facts=prepared_facts,
            research_results=prepared_research,
            mode=reasoning_mode
        )
        
        print(f"   Reasoning result type: {type(reasoning_result)}")
        print(f"   Primary conclusion: {reasoning_result.primary_conclusion}")
        print(f"   Confidence score: {reasoning_result.confidence_score}")
        print(f"   Has enhanced_subsumption attribute: {hasattr(reasoning_result, 'enhanced_subsumption')}")
        
        # Step 7: Test result mapping
        print(f"\n7️⃣ TESTING RESULT MAPPING:")
        result_dict = {
            "answer": reasoning_result.primary_conclusion if reasoning_result else "Ingen konklusion",
            "confidence": reasoning_result.confidence_score if reasoning_result else 0.0,
            "sources": research_result.get('sources', []),
            "tools_used": ["Agent Controller", "Legal Reasoning Engine"],
            "research_steps": research_questions,
            "metadata": {
                "query_facts": len(facts),
                "query_entities": len(entities),
                "research_sources": len(research_result.get('sources', [])),
                "phase_5a_enhanced": bool(reasoning_result and hasattr(reasoning_result, 'enhanced_subsumption'))
            }
        }
        
        print(f"   Final answer: {result_dict['answer']}")
        print(f"   Final confidence: {result_dict['confidence']}")
        print(f"   Phase 5A enhanced: {result_dict['metadata']['phase_5a_enhanced']}")
        
        # Step 8: Compare with actual process_query
        print(f"\n8️⃣ TESTING ACTUAL PROCESS_QUERY:")
        actual_result = agent_controller.process_query(test_query)
        
        print(f"   Actual answer: {actual_result.get('answer', 'NO ANSWER')}")
        print(f"   Actual confidence: {actual_result.get('confidence', 0.0)}")
        print(f"   Actual phase_5a_enhanced: {actual_result.get('metadata', {}).get('phase_5a_enhanced', False)}")
        
        # Analysis
        print(f"\n🎯 INTERFACE MISMATCH ANALYSIS:")
        manual_answer = result_dict['answer']
        actual_answer = actual_result.get('answer', 'NO ANSWER')
        
        if manual_answer != actual_answer:
            print(f"   ❌ MISMATCH DETECTED!")
            print(f"      Manual flow: {manual_answer}")
            print(f"      Actual flow: {actual_answer}")
            
            if "Ingen juridisk regel kan anvendes" in actual_answer and "GÆLDER" in manual_answer:
                print(f"   🚨 CRITICAL: Legal reasoning works but gets overridden!")
                return "override_issue"
        else:
            print(f"   ✅ Results match - issue is elsewhere")
            return "match_but_wrong"
            
        return "diagnosed"
        
    except Exception as e:
        print(f"❌ Diagnosis failed: {e}")
        import traceback
        traceback.print_exc()
        return "error"

def check_phase_5a_availability():
    """Check if Phase 5A components are properly initialized"""
    
    print(f"\n🔧 CHECKING PHASE 5A COMPONENT AVAILABILITY:")
    
    try:
        from core.ai_agent.agents.agent_controller import AgentController
        
        agent_controller = AgentController(verbose=True)
        
        print(f"   phase_5a_available: {agent_controller.phase_5a_available}")
        print(f"   subsumption_matcher: {agent_controller.subsumption_matcher is not None}")
        print(f"   evidence_chain_builder: {agent_controller.evidence_chain_builder is not None}")
        print(f"   missing_facts_detector: {agent_controller.missing_facts_detector is not None}")
        print(f"   reasoning_visualizer: {agent_controller.reasoning_visualizer is not None}")
        
        return agent_controller.phase_5a_available
        
    except Exception as e:
        print(f"   ❌ Component check failed: {e}")
        return False

def main():
    """Main diagnostic function"""
    
    # Run diagnostics
    phase_5a_available = check_phase_5a_availability()
    interface_result = diagnose_process_query_flow()
    
    print(f"\n🎯 DIAGNOSTIC SUMMARY:")
    print(f"   Phase 5A Available: {phase_5a_available}")
    print(f"   Interface Analysis: {interface_result}")
    
    print(f"\n💡 RECOMMENDED FIXES:")
    if interface_result == "override_issue":
        print("   1. ✅ Legal Reasoning Engine works correctly")
        print("   2. ❌ Agent Controller overrides correct results")
        print("   3. 🔧 FIX: Update process_query result mapping")
        print("   4. 🔧 FIX: Add Phase 5A enhancement logic")
    elif interface_result == "match_but_wrong":
        print("   1. ❌ Both manual and actual flow produce wrong results")
        print("   2. 🔧 FIX: Issue is deeper in Legal Reasoning Engine")
    else:
        print("   1. 🔧 General debugging needed")
    
    if not phase_5a_available:
        print("   5. 🔧 FIX: Initialize Phase 5A components properly")

if __name__ == "__main__":
    main() 