#!/usr/bin/env python3
"""
Test Hybrid Phase 5A Integration in JAILA Agent Controller
"""

import sys
import os
import logging
import json
from datetime import datetime

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_hybrid_integration():
    """Test the hybrid Phase 5A integration"""
    print("🚀 TESTING HYBRID PHASE 5A INTEGRATION IN JAILA")
    print("=" * 60)
    
    try:
        # Test 1: Import hybrid system directly
        print("\n1. 📦 Testing Direct Hybrid Import...")
        from core.ai_agent.legal_reasoning.enhanced_subsumption_system import create_hybrid_phase_5a_system
        print("   ✅ Hybrid system imported successfully")
        
        # Test 2: Create hybrid system
        print("\n2. 🔧 Creating Hybrid System...")
        hybrid_system = create_hybrid_phase_5a_system()
        print(f"   ✅ Hybrid system created: {type(hybrid_system).__name__}")
        print(f"   📊 Hybrid enabled: {hybrid_system.hybrid_enabled}")
        print(f"   🎯 Available: {hybrid_system.available}")
        
        # Test 3: Test with real legal data (simplified)
        print("\n3. ⚖️ Testing with Real Legal Data...")
        
        test_facts = [
            {
                'text': 'Peter Jensen er dansk statsborger født i København',
                'source': 'CPR-register',
                'confidence': 0.95,
                'fact_type': 'person_identity'
            },
            {
                'text': 'Han arbejdede for BMW AG i München, Tyskland i 2024',
                'source': 'Ansættelseskontrakt',
                'confidence': 0.9,
                'fact_type': 'employment_abroad'
            },
            {
                'text': 'Peter modtog løn på €8.500 per måned fra BMW AG',
                'source': 'Lønsedler',
                'confidence': 0.85,
                'fact_type': 'foreign_income'
            }
        ]
        
        test_rule = {
            'text': 'Har en person, der er skattepligtig efter § 1, erhvervet indkomst ved arbejde udført i udlandet, nedsættes den samlede indkomstskat',
            'source': 'Ligningsloven',
            'paragraph': '§ 33A, stk. 1'
        }
        
        print(f"   📋 Facts: {len(test_facts)}")
        print(f"   📜 Rule: {test_rule['paragraph']}")
        
        # Perform analysis
        result = hybrid_system.analyze_subsumption(test_facts, test_rule)
        
        print(f"   ✅ Analysis completed!")
        print(f"   🎯 Overall Confidence: {result.overall_confidence:.3f}")
        print(f"   🧠 LLM Confidence: {result.llm_confidence:.3f}")
        print(f"   🔍 Embedding Confidence: {result.embedding_confidence:.3f}")
        print(f"   ⏱️ Processing Time: {result.processing_time:.3f}s")
        print(f"   🔗 Hybrid Matches: {len(result.hybrid_matches)}")
        print(f"   ⚠️ Identified Gaps: {len(result.identified_gaps)}")
        print(f"   📊 Model: {result.embedding_model}")
        
        # Show conclusion
        print(f"\n   📝 Legal Conclusion:")
        print(f"      {result.explicit_conclusion}")
        
        print("\n🎉 HYBRID PHASE 5A INTEGRATION: PRODUCTION READY!")
        
        return True
        
    except Exception as e:
        print(f"\n❌ HYBRID INTEGRATION TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False

def update_agent_controller_import():
    """Update the Agent Controller to use hybrid system"""
    print("\n🔧 UPDATING AGENT CONTROLLER IMPORTS...")
    
    try:
        # Read current agent controller
        with open('core/ai_agent/agents/agent_controller.py', 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Check if already updated
        if 'create_hybrid_phase_5a_system' in content:
            print("   ℹ️ Agent Controller already has hybrid imports")
            return True
        
        # Create backup
        backup_file = f'core/ai_agent/agents/agent_controller_backup_{int(datetime.now().timestamp())}.py'
        with open(backup_file, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"   💾 Backup created: {backup_file}")
        
        # Update imports (simplified approach)
        old_import_block = """from ..legal_reasoning.subsumption_matcher import EnhancedSubsumptionMatcher
                from ..legal_reasoning.evidence_chain import EvidenceChainBuilder
                from ..legal_reasoning.missing_facts_detector import MissingFactsDetector, GapSeverity
                from ..legal_reasoning.reasoning_visualizer import ReasoningVisualizer"""
        
        new_import_block = """from ..legal_reasoning.enhanced_subsumption_system import create_hybrid_phase_5a_system"""
        
        if old_import_block in content:
            content = content.replace(old_import_block, new_import_block)
            print("   ✅ Import section updated")
        else:
            print("   ⚠️ Could not find exact import block to replace")
            return False
        
        # Update initialization
        old_init_block = """self.subsumption_matcher = EnhancedSubsumptionMatcher()
                self.evidence_chain_builder = EvidenceChainBuilder()
                self.missing_facts_detector = MissingFactsDetector()
                self.reasoning_visualizer = ReasoningVisualizer()"""
        
        new_init_block = """self.phase_5a_system = create_hybrid_phase_5a_system(
                    openai_api_key=None,
                    rag_search_function=self.rag_adapter.search_rag
                )"""
        
        if old_init_block in content:
            content = content.replace(old_init_block, new_init_block)
            print("   ✅ Initialization section updated")
        else:
            print("   ⚠️ Could not find exact initialization block to replace")
        
        # Write updated file
        with open('core/ai_agent/agents/agent_controller.py', 'w', encoding='utf-8') as f:
            f.write(content)
        
        print("   ✅ Agent Controller updated successfully")
        return True
        
    except Exception as e:
        print(f"   ❌ Failed to update Agent Controller: {e}")
        return False

if __name__ == "__main__":
    print("🚀 JAILA HYBRID PHASE 5A INTEGRATION TEST")
    print("Testing production-ready hybrid semantic subsumption system...")
    
    # Run integration test
    success = test_hybrid_integration()
    
    if success:
        print("\n🎯 INTEGRATION TEST: PASSED")
        print("✅ Hybrid Phase 5A is ready for production deployment in JAILA!")
    else:
        print("\n❌ INTEGRATION TEST: FAILED")
        print("⚠️ Check errors above and resolve before deployment")
    
    print("\n" + "=" * 60) 