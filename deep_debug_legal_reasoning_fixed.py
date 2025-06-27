#!/usr/bin/env python3
"""
Deep Debug Legal Reasoning - FIXED VERSION
==========================================
Understand exactly why legal reasoning still fails
"""

import json
import sys
sys.path.append('.')

def deep_debug_legal_reasoning():
    """Deep debug the exact failure point"""
    
    print("🔬 DEEP DEBUGGING LEGAL REASONING FAILURE")
    print("=" * 50)
    
    try:
        from core.ai_agent.legal_reasoning.legal_reasoning_engine import LegalReasoningEngine, ReasoningMode
        from core.ai_agent.legal_reasoning.subsumption_engine import SubsumptionEngine
        from core.ai_agent.legal_reasoning.legal_types import LegalRule
        
        # 1. Test facts format
        print("📊 TESTING FACTS FORMAT:")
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
            }
        ]
        
        print(f"   Facts format: {[list(fact.keys()) for fact in test_facts]}")
        
        # 2. Test subsumption engine rule extraction
        print(f"\n🧪 TESTING RULE EXTRACTION:")
        subsumption_engine = SubsumptionEngine()
        
        test_research = [
            {
                "content": "§ 33 A. Har en person, der er skattepligtig efter kildeskattelovens § 1, under ophold uden for riget i mindst 6 måneder erhvervet lønindkomst ved personligt arbejde i tjenesteforhold, nedsættes den samlede indkomstskat.",
                "source": "Ligningsloven",
                "legal_domain": "international_tax"
            }
        ]
        
        rules = subsumption_engine.extract_rules_from_research(test_research)
        print(f"   Rules extracted: {len(rules)}")
        
        if rules:
            for i, rule in enumerate(rules):
                print(f"   Rule {i+1}:")
                print(f"      Paragraph: {rule.paragraph}")
                print(f"      Law Source: {rule.law_source}")
                print(f"      Elements: {rule.elements}")
                print(f"      Number of elements: {len(rule.elements)}")
                print(f"      Rule text: {rule.rule_text[:100]}...")
        
        # 3. Test fact-to-element matching
        if rules and test_facts:
            print(f"\n🎯 TESTING FACT-TO-ELEMENT MATCHING:")
            rule = rules[0]
            
            for i, element in enumerate(rule.elements):
                print(f"\n   Element {i+1}: '{element}'")
                
                for j, fact in enumerate(test_facts):
                    fact_text = fact.get('content', '')
                    print(f"      vs Fact {j+1}: '{fact_text}'")
                    
                    # Test the matching directly
                    match = subsumption_engine._find_best_fact_match(test_facts, element)
                    if match:
                        print(f"         ✅ MATCH FOUND!")
                        print(f"         Strength: {match.match_strength}")
                        print(f"         Confidence: {match.confidence:.2f}")
                        print(f"         Reasoning: {match.reasoning}")
                    else:
                        print(f"         ❌ NO MATCH")
        
        # 4. Test full subsumption analysis
        if rules:
            print(f"\n🔍 TESTING FULL SUBSUMPTION ANALYSIS:")
            result = subsumption_engine._analyze_rule_application(test_facts, rules[0])
            
            print(f"   Overall match strength: {result.overall_match_strength}")
            print(f"   Confidence: {result.confidence:.2f}")
            print(f"   Fact matches: {len(result.fact_matches)}")
            print(f"   Fulfilled elements: {len(result.fulfilled_elements)}")
            print(f"   Missing elements: {len(result.missing_elements)}")
            print(f"   Legal conclusion: {result.legal_conclusion}")
            
            if result.fact_matches:
                print(f"   ✅ SUCCESS: Fact matches found!")
                for match in result.fact_matches:
                    print(f"      - {match.fact_text[:50]}... -> {match.rule_element}")
            else:
                print(f"   ❌ PROBLEM: No fact matches despite having facts and rules")
        
        # 5. Test full legal reasoning
        print(f"\n⚖️ TESTING FULL LEGAL REASONING:")
        engine = LegalReasoningEngine()
        
        reasoning_result = engine.perform_legal_reasoning(
            case_facts=test_facts,
            research_results=test_research,
            mode=ReasoningMode.COMPREHENSIVE
        )
        
        print(f"   Legal rules: {len(reasoning_result.legal_rules)}")
        print(f"   Subsumption results: {len(reasoning_result.subsumption_results)}")
        print(f"   Primary conclusion: {reasoning_result.primary_conclusion}")
        print(f"   Confidence: {reasoning_result.confidence_score:.2f}")
        print(f"   Warnings: {reasoning_result.warnings}")
        
        if reasoning_result.subsumption_results:
            print(f"   ✅ Subsumption results found!")
            for result in reasoning_result.subsumption_results:
                print(f"      Rule: {result.rule.paragraph}")
                print(f"      Strength: {result.overall_match_strength}")
                print(f"      Confidence: {result.confidence:.2f}")
        else:
            print(f"   ❌ NO SUBSUMPTION RESULTS")
            
        return reasoning_result.primary_conclusion != "Ingen juridisk regel kan anvendes på de foreliggende fakta."
        
    except Exception as e:
        print(f"❌ Deep debug failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_element_matching_details():
    """Test element matching in extreme detail"""
    
    print(f"\n🔬 EXTREME DETAIL ELEMENT MATCHING:")
    
    try:
        from core.ai_agent.legal_reasoning.subsumption_engine import SubsumptionEngine
        
        engine = SubsumptionEngine()
        
        # Simple test case
        test_fact = {
            "type": "juridisk_fakta", 
            "content": "Person A er fuldt skattepligtig til Danmark efter KSL § 1",
            "confidence": 0.8,
            "source": "query_text"
        }
        
        test_element = "skattepligtig efter kildeskattelovens § 1"
        
        print(f"   Fact: '{test_fact['content']}'")
        print(f"   Element: '{test_element}'")
        
        # Test the calculation method directly
        fact_text = test_fact.get('content', '')
        score, reasoning = engine._calculate_fact_element_match(fact_text, test_element)
        
        print(f"   Score: {score:.3f}")
        print(f"   Reasoning: {reasoning}")
        
        # Test with single fact list
        match = engine._find_best_fact_match([test_fact], test_element)
        
        if match:
            print(f"   ✅ MATCH FOUND!")
            print(f"   Match strength: {match.match_strength}")
            print(f"   Confidence: {match.confidence:.3f}")
        else:
            print(f"   ❌ NO MATCH FOUND")
            
    except Exception as e:
        print(f"❌ Element matching test failed: {e}")
        import traceback
        traceback.print_exc()

def test_thresholds():
    """Test various threshold scenarios"""
    
    print(f"\n🎚️ TESTING THRESHOLD SCENARIOS:")
    
    try:
        from core.ai_agent.legal_reasoning.subsumption_engine import SubsumptionEngine
        
        engine = SubsumptionEngine()
        
        # Test different similarity levels
        test_cases = [
            ("Person A er fuldt skattepligtig til Danmark efter KSL § 1", "skattepligtig efter kildeskattelovens § 1", "High similarity"),
            ("Person A er skattepligtig", "skattepligtig efter kildeskattelovens § 1", "Medium similarity"),
            ("Person A bor i Danmark", "skattepligtig efter kildeskattelovens § 1", "Low similarity"),
            ("Person A har arbejdet i Sverige i 8 måneder", "ophold uden for riget i mindst 6 måneder", "Duration match"),
        ]
        
        for fact_text, element, description in test_cases:
            score, reasoning = engine._calculate_fact_element_match(fact_text, element)
            print(f"   {description}:")
            print(f"      Score: {score:.3f}")
            print(f"      Reasoning: {reasoning}")
            print(f"      Meets threshold (0.3): {'✅' if score >= 0.3 else '❌'}")
            print()
            
    except Exception as e:
        print(f"❌ Threshold test failed: {e}")
        import traceback
        traceback.print_exc()

def main():
    """Main function"""
    success = deep_debug_legal_reasoning()
    test_element_matching_details()
    test_thresholds()
    
    print(f"\n🎯 DEEP DIAGNOSIS COMPLETE")
    if success:
        print("✅ Legal reasoning should be working now")
    else:
        print("❌ Legal reasoning still has fundamental issues")
        print("\n💡 POTENTIAL SOLUTIONS:")
        print("1. Fix fact field access in subsumption matching")
        print("2. Lower matching thresholds")
        print("3. Improve element extraction from rules")
        print("4. Force Phase 5A activation regardless of subsumption results")

if __name__ == "__main__":
    main() 