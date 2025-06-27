#!/usr/bin/env python3
"""
Fix Subsumption Fact Matching
=============================
Fixes the fact field access in subsumption engine
"""

def fix_subsumption_fact_matching():
    """Fix the fact field access in subsumption engine"""
    
    print("🔧 FIXING SUBSUMPTION FACT MATCHING")
    print("=" * 40)
    
    file_path = "core/ai_agent/legal_reasoning/subsumption_engine.py"
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Fix the fact field access
        old_line = "fact_text = fact.get('text', '') or fact.get('value', '')"
        new_line = "fact_text = fact.get('content', '') or fact.get('text', '') or fact.get('value', '')"
        
        if old_line in content:
            content = content.replace(old_line, new_line)
            print("✅ Fixed fact field access in _find_best_fact_match")
        else:
            print("⚠️ Original line not found")
        
        # Additional fixes for the fact field access
        old_pattern = "if not fact_text:"
        context_fix = """fact_text = fact.get('content', '') or fact.get('text', '') or fact.get('value', '')
            
            # Debug logging
            if not fact_text:
                self.logger.debug(f"Empty fact text for fact: {fact}")
                continue"""
        
        # Replace the fact_text assignment and the check
        content = content.replace(
            f"{new_line}\n            if not fact_text:",
            context_fix
        )
        
        # Write back
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content)
        
        print("✅ Subsumption fact matching fixed")
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def test_subsumption_fix():
    """Test the subsumption fix"""
    
    print(f"\n🧪 TESTING SUBSUMPTION FIX")
    print("=" * 30)
    
    try:
        from core.ai_agent.legal_reasoning.subsumption_engine import SubsumptionEngine
        from core.ai_agent.legal_reasoning.legal_rule import LegalRule
        
        engine = SubsumptionEngine()
        
        # Test facts with 'content' field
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
        
        # Create a simple test rule
        test_rule = LegalRule(
            paragraph="§ 33A",
            source="Ligningsloven",
            elements=["skattepligtig efter kildeskattelovens § 1", "ophold uden for riget i mindst 6 måneder"]
        )
        
        # Test subsumption
        result = engine._analyze_rule_application(test_facts, test_rule)
        
        print(f"✅ Subsumption result:")
        print(f"   Overall strength: {result.overall_match_strength}")
        print(f"   Confidence: {result.confidence}")
        print(f"   Fact matches: {len(result.fact_matches)}")
        print(f"   Fulfilled elements: {len(result.fulfilled_elements)}")
        print(f"   Missing elements: {len(result.missing_elements)}")
        
        if len(result.fact_matches) > 0:
            print("🎉 SUCCESS! Facts are now being matched!")
            return True
        else:
            print("❌ Still no fact matches")
            return False
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Main function"""
    print("🚀 SUBSUMPTION FACT MATCHING FIX")
    print("=" * 40)
    
    # Fix the fact matching
    success1 = fix_subsumption_fact_matching()
    
    # Test the fix
    if success1:
        success2 = test_subsumption_fix()
    else:
        success2 = False
    
    print(f"\n🏁 FIX RESULTS")
    print(f"   Fact Matching Fix: {'✅' if success1 else '❌'}")
    print(f"   Test Results: {'✅' if success2 else '❌'}")
    
    if success1 and success2:
        print("\n🎉 SUBSUMPTION MATCHING NOW WORKS!")
        print("💡 Phase 5A should now activate correctly")
        print("🔄 Restart AI-Agent Terminal to test")
    else:
        print("\n⚠️ Some fixes failed - manual investigation needed")

if __name__ == "__main__":
    main() 