#!/usr/bin/env python3
"""
Debug Legal Reasoning Engine
============================
Identify exactly where the legal reasoning fails
"""

import json
import sys
sys.path.append('.')

def debug_legal_reasoning():
    """Debug the Legal Reasoning Engine with real data"""
    
    print("🔍 DEBUGGING LEGAL REASONING ENGINE")
    print("=" * 40)
    
    # Load the actual test result
    result_file = "AI-agent output/phase_5a_final_fix_test_complex_legal_20250626_143837.json"
    
    try:
        with open(result_file, 'r', encoding='utf-8') as f:
            test_result = json.load(f)
        
        print("📊 TEST RESULT ANALYSIS:")
        print(f"   Sources found: {len(test_result.get('sources', []))}")
        print(f"   Research steps: {len(test_result.get('research_steps', []))}")
        print(f"   Response: '{test_result.get('response', '')}'")
        print(f"   Confidence: {test_result.get('confidence', 0.0)}")
        
        # Check the sources content
        sources = test_result.get('sources', [])
        if sources:
            print(f"\n📚 SOURCE ANALYSIS:")
            for i, source in enumerate(sources[:3]):
                print(f"   Source {i+1}: {source.get('title', 'Unknown')}")
                content = source.get('content', '')
                print(f"      Content length: {len(content)} chars")
                print(f"      Content preview: {content[:100]}...")
                print(f"      Legal domain: {source.get('legal_domain', 'unknown')}")
        
        # Test Legal Reasoning Engine directly
        print(f"\n🧪 TESTING LEGAL REASONING ENGINE DIRECTLY:")
        
        from core.ai_agent.legal_reasoning.legal_reasoning_engine import LegalReasoningEngine, ReasoningMode
        
        engine = LegalReasoningEngine()
        
        # Prepare test data similar to Agent Controller
        test_facts = [
            {
                "type": "juridisk_fakta",
                "content": "Person A er fuldt skattepligtig til Danmark efter KSL § 1",
                "confidence": 0.8,
                "source": "query_text"
            },
            {
                "type": "juridisk_fakta", 
                "content": "Person A har arbejdet i Sverige i 8 måneder",
                "confidence": 0.8,
                "source": "query_text"
            },
            {
                "type": "juridisk_fakta",
                "content": "Person A modtager løn på 800.000 SEK fra svensk arbejdsgiver",
                "confidence": 0.8,
                "source": "query_text"
            }
        ]
        
        # Prepare research results (simplified version of sources)
        test_research = []
        for source in sources[:5]:  # Use first 5 sources
            test_research.append({
                "content": source.get('content', ''),
                "source": source.get('title', 'Unknown'),
                "relevance_score": source.get('relevance_score', 0.5),
                "legal_domain": source.get('legal_domain', 'general_law')
            })
        
        print(f"   Test facts: {len(test_facts)}")
        print(f"   Test research: {len(test_research)}")
        
        # Run Legal Reasoning
        try:
            reasoning_result = engine.perform_legal_reasoning(
                case_facts=test_facts,
                research_results=test_research,
                mode=ReasoningMode.COMPREHENSIVE
            )
            
            print(f"\n✅ LEGAL REASONING SUCCESS:")
            print(f"   Primary conclusion: {reasoning_result.primary_conclusion}")
            print(f"   Confidence: {reasoning_result.confidence_score}")
            print(f"   Legal rules found: {len(reasoning_result.legal_rules)}")
            print(f"   Subsumption results: {len(reasoning_result.subsumption_results)}")
            print(f"   Warnings: {reasoning_result.warnings}")
            
            # Check if this would trigger Phase 5A
            if len(reasoning_result.legal_rules) > 0 and len(reasoning_result.subsumption_results) > 0:
                print(f"   🎯 PHASE 5A ELIGIBLE: YES")
            else:
                print(f"   ❌ PHASE 5A ELIGIBLE: NO")
                print(f"      Legal rules: {len(reasoning_result.legal_rules)}")
                print(f"      Subsumption results: {len(reasoning_result.subsumption_results)}")
            
        except Exception as e:
            print(f"❌ LEGAL REASONING FAILED: {e}")
            import traceback
            traceback.print_exc()
    
    except Exception as e:
        print(f"❌ Error loading test result: {e}")

def test_rule_extraction():
    """Test rule extraction specifically"""
    
    print(f"\n🔬 TESTING RULE EXTRACTION:")
    
    try:
        from core.ai_agent.legal_reasoning.subsumption_engine import SubsumptionEngine
        
        engine = SubsumptionEngine()
        
        # Test with § 33A content
        test_research = [
            {
                "content": "§ 33 A. Har en person, der er skattepligtig efter kildeskattelovens § 1, under ophold uden for riget i mindst 6 måneder uden andre afbrydelser af opholdet end nødvendigt arbejde her i riget i direkte forbindelse med udlandsopholdet, ferie el.lign. af en sammenlagt varighed på højst 42 dage erhvervet lønindkomst ved personligt arbejde i tjenesteforhold, nedsættes den samlede indkomstskat med det beløb, der forholdsmæssigt falder på den udenlandske indkomst.",
                "source": "Ligningsloven",
                "legal_domain": "international_tax"
            }
        ]
        
        rules = engine.extract_rules_from_research(test_research)
        
        print(f"   Rules extracted: {len(rules)}")
        for i, rule in enumerate(rules):
            print(f"   Rule {i+1}: {rule.paragraph}")
            print(f"      Elements: {len(rule.elements)}")
            print(f"      Applicability: {rule.applicability_test}")
        
        if not rules:
            print("   ❌ NO RULES EXTRACTED - This is the problem!")
        
    except Exception as e:
        print(f"❌ Rule extraction test failed: {e}")
        import traceback
        traceback.print_exc()

def main():
    """Main debugging function"""
    debug_legal_reasoning()
    test_rule_extraction()
    
    print(f"\n🎯 NEXT STEPS:")
    print("1. Fix rule extraction from research results")
    print("2. Ensure legal rules are properly created")
    print("3. Fix subsumption matching")
    print("4. Enable Phase 5A Enhanced Subsumption")

if __name__ == "__main__":
    main() 