#!/usr/bin/env python3
"""
Direct Test af Phase 5A Routing
==============================
Tester om Phase 5A routing virker direkte uden fil system
"""

def test_phase_5a_routing_direct():
    """Test Phase 5A routing direkte"""
    print("🧪 DIRECT PHASE 5A ROUTING TEST")
    print("=" * 35)
    
    try:
        from ai_agent_terminal import AIAgentTerminal
        
        terminal = AIAgentTerminal()
        
        # Test content med Phase 5A indikatorer
        test_content = """
        PHASE 5A ENHANCED SUBSUMPTION TEST
        ==================================
        
        JURIDISK CASE - EKSPLICIT SUBSUMPTION ANALYSE
        
        FAKTISKE FORHOLD:
        - Person A er fuldt skattepligtig til Danmark efter KSL § 1
        - Person A har arbejdet i Sverige i 8 måneder
        
        RETSSPØRGSMÅL:
        Kan Person A få udlandslempelse efter ligningslovens § 33A stk. 1?
        
        FORVENTET PHASE 5A ENHANCED SUBSUMPTION ANALYSE:
        1. Eksplicit fact-to-rule matching under § 33A betingelser
        2. Evidence chain building for dobbeltbeskatning
        3. Missing facts detector analyse
        """
        
        print("🔍 Testing content:")
        print(f"   Length: {len(test_content)} chars")
        print(f"   Preview: {test_content[:100]}...")
        
        # Test 1: Processing type detection
        processing_type = terminal.determine_processing_type(test_content)
        print(f"\n1️⃣ Processing Type: {processing_type}")
        
        # Test 2: Phase 5A detection
        phase_5a_indicators = [
            'phase 5a', 'enhanced subsumption', 'evidence chain',
            'missing facts', 'reasoning visualization', 'subsumption',
            'juridisk case', 'faktiske forhold', 'retsspørgsmål'
        ]
        
        content_lower = test_content.lower()
        detected_indicators = [ind for ind in phase_5a_indicators if ind in content_lower]
        
        print(f"\n2️⃣ Phase 5A Indicators Detected: {len(detected_indicators)}")
        for indicator in detected_indicators:
            print(f"   ✅ {indicator}")
        
        # Test 3: Processing routing
        is_phase_5a_case = any(indicator in content_lower for indicator in phase_5a_indicators)
        print(f"\n3️⃣ Is Phase 5A Case: {is_phase_5a_case}")
        
        if processing_type == "complex_legal" and is_phase_5a_case:
            print("✅ SHOULD route to Agent Controller!")
            
            # Test actual processing (quick version)
            print("\n4️⃣ Testing actual routing...")
            try:
                # This should route to Agent Controller
                result = terminal.process_complex_legal_query(test_content)
                
                print(f"   Processing result type: {result.get('type', 'unknown')}")
                
                if result.get('type') == 'agent_analysis':
                    print("   ✅ ROUTED TO AGENT CONTROLLER!")
                    print("   🎉 Phase 5A routing works!")
                elif result.get('type') == 'enhanced_multihop':
                    print("   ❌ Still routed to Enhanced Multihop RAG")
                else:
                    print(f"   ⚠️ Unexpected routing: {result.get('type')}")
                
                return result.get('type') == 'agent_analysis'
                
            except Exception as e:
                print(f"   ❌ Processing error: {e}")
                return False
        else:
            print("❌ Should NOT route to Agent Controller")
            return False
            
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Main test"""
    print("🚀 PHASE 5A ROUTING DIRECT TEST")
    print("=" * 35)
    
    success = test_phase_5a_routing_direct()
    
    print(f"\n🏁 RESULT: {'✅ SUCCESS' if success else '❌ FAILED'}")
    
    if success:
        print("🎉 Phase 5A routing virker!")
        print("💡 AI-Agent Terminal routes korrekt til Agent Controller")
    else:
        print("⚠️ Phase 5A routing virker ikke endnu")
        print("🔧 Mere debugging nødvendigt")

if __name__ == "__main__":
    main() 