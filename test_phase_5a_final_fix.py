#!/usr/bin/env python3
"""
Test Phase 5A Final Fix
======================
Quick test to verify subsumption matching now works
"""

def test_fixed_subsumption():
    """Test subsumption with corrected fact field access"""
    
    print("🧪 TESTING FIXED SUBSUMPTION")
    print("=" * 35)
    
    try:
        from core.ai_agent.legal_reasoning.subsumption_engine import SubsumptionEngine
        from core.ai_agent.legal_reasoning.legal_types import LegalRule
        
        engine = SubsumptionEngine()
        
        # Test facts with 'content' field (the corrected format)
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
        
        # Create test rule similar to § 33A
        test_rule = LegalRule(
            paragraph="§ 33A",
            source="Ligningsloven",
            elements=[
                "skattepligtig efter kildeskattelovens § 1",
                "ophold uden for riget i mindst 6 måneder",
                "lønindkomst ved personligt arbejde"
            ]
        )
        
        print(f"📊 Test setup:")
        print(f"   Facts: {len(test_facts)}")
        print(f"   Rule elements: {len(test_rule.elements)}")
        
        # Test the fixed subsumption
        result = engine._analyze_rule_application(test_facts, test_rule)
        
        print(f"\n🎯 SUBSUMPTION RESULTS:")
        print(f"   Overall strength: {result.overall_match_strength}")
        print(f"   Confidence: {result.confidence:.2f}")
        print(f"   Fact matches: {len(result.fact_matches)}")
        print(f"   Fulfilled elements: {len(result.fulfilled_elements)}")
        print(f"   Missing elements: {len(result.missing_elements)}")
        
        if result.fact_matches:
            print(f"\n✅ FACT MATCHES FOUND:")
            for i, match in enumerate(result.fact_matches):
                print(f"   Match {i+1}: {match.fact_text[:50]}...")
                print(f"      Strength: {match.match_strength}")
                print(f"      Confidence: {match.confidence:.2f}")
        
        if result.fulfilled_elements:
            print(f"\n✅ FULFILLED ELEMENTS:")
            for elem in result.fulfilled_elements:
                print(f"   - {elem}")
        
        if result.missing_elements:
            print(f"\n⚠️ MISSING ELEMENTS:")
            for elem in result.missing_elements:
                print(f"   - {elem}")
        
        # Success criteria
        if len(result.fact_matches) >= 1 and result.confidence > 0.1:
            print(f"\n🎉 SUCCESS! Subsumption matching now works!")
            print(f"💡 Phase 5A should now activate correctly")
            return True
        else:
            print(f"\n❌ Still not working optimally")
            return False
            
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_full_legal_reasoning():
    """Test full legal reasoning pipeline"""
    
    print(f"\n🔬 TESTING FULL LEGAL REASONING")
    print("=" * 35)
    
    try:
        from core.ai_agent.legal_reasoning.legal_reasoning_engine import LegalReasoningEngine, ReasoningMode
        
        engine = LegalReasoningEngine()
        
        # Test with corrected facts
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
        
        # Simplified research results
        test_research = [
            {
                "content": "§ 33 A. Har en person, der er skattepligtig efter kildeskattelovens § 1, under ophold uden for riget i mindst 6 måneder erhvervet lønindkomst ved personligt arbejde i tjenesteforhold, nedsættes den samlede indkomstskat.",
                "source": "Ligningsloven",
                "legal_domain": "international_tax"
            }
        ]
        
        # Run legal reasoning
        result = engine.perform_legal_reasoning(
            case_facts=test_facts,
            research_results=test_research,
            mode=ReasoningMode.COMPREHENSIVE
        )
        
        print(f"📊 LEGAL REASONING RESULTS:")
        print(f"   Primary conclusion: {result.primary_conclusion}")
        print(f"   Confidence: {result.confidence_score:.2f}")
        print(f"   Legal rules: {len(result.legal_rules)}")
        print(f"   Subsumption results: {len(result.subsumption_results)}")
        
        # Check if improved
        if "Ingen juridisk regel kan anvendes" not in result.primary_conclusion:
            print(f"\n🎉 IMPROVED! No longer getting generic failure")
            return True
        else:
            print(f"\n⚠️ Still getting generic failure response")
            return False
        
    except Exception as e:
        print(f"❌ Legal reasoning test failed: {e}")
        return False

def main():
    """Main test function"""
    print("🚀 PHASE 5A FINAL FIX VERIFICATION")
    print("=" * 40)
    
    success1 = test_fixed_subsumption()
    success2 = test_full_legal_reasoning()
    
    print(f"\n🏁 TEST RESULTS:")
    print(f"   Subsumption Fix: {'✅' if success1 else '❌'}")
    print(f"   Legal Reasoning: {'✅' if success2 else '❌'}")
    
    if success1 and success2:
        print(f"\n🎉 PHASE 5A IS NOW READY!")
        print(f"🔄 Test with AI-Agent Terminal")
    elif success1:
        print(f"\n⚠️ Subsumption works, but legal reasoning needs more work")
    else:
        print(f"\n❌ Still needs debugging")

if __name__ == "__main__":
    main() 