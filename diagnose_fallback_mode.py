# -*- coding: utf-8 -*-
"""
DIAGNOSE FALLBACK MODE - Phase 5A Hybrid System
===============================================
Find ud af præcis HVORFOR fallback mode aktiveres og fix det
"""

import os
import sys
from typing import Dict, Any, List

os.environ['JAILA_USE_NATIVE_LLM'] = '1'
sys.path.append('.')

def diagnose_fallback_causes():
    """Diagnose why fallback mode is triggered"""
    
    print("🔍 DIAGNOSE FALLBACK MODE - Phase 5A Hybrid System")
    print("=" * 60)
    
    issues_found = []
    fixes_needed = []
    
    # 1. Check imports
    print("\n1. 🔧 Checking imports...")
    try:
        from core.ai_agent.legal_reasoning.enhanced_subsumption_system import (
            create_hybrid_phase_5a_system,
            HybridSemanticSubsumption,
            Phase5AHybridInterface
        )
        print("   ✅ All imports successful")
    except Exception as e:
        print(f"   ❌ Import error: {e}")
        issues_found.append("Import failure")
        return
    
    # 2. Check OpenAI configuration
    print("\n2. 🔑 Checking OpenAI configuration...")
    
    # Check environment variables
    api_key_env = os.getenv('OPENAI_API_KEY')
    if api_key_env:
        print(f"   ✅ OPENAI_API_KEY found in environment (length: {len(api_key_env)})")
    else:
        print("   ⚠️ OPENAI_API_KEY not found in environment")
        issues_found.append("Missing OpenAI API key")
        fixes_needed.append("Set OPENAI_API_KEY environment variable")
    
    # Check LLM manager
    try:
        from core.rag_system.llm.llm_manager import LLMManager
        llm_manager = LLMManager()
        print(f"   ✅ LLM Manager created: {type(llm_manager)}")
        
        # Test if it has API key
        if hasattr(llm_manager, 'api_key') and llm_manager.api_key:
            print(f"   ✅ LLM Manager has API key (length: {len(llm_manager.api_key)})")
        else:
            print("   ⚠️ LLM Manager missing API key")
            issues_found.append("LLM Manager has no API key")
            
    except Exception as e:
        print(f"   ❌ LLM Manager error: {e}")
        issues_found.append("LLM Manager initialization failed")
    
    # 3. Check RAG system connectivity
    print("\n3. 🔍 Checking RAG system connectivity...")
    try:
        from core.rag_system.enhanced_multihop_rag import EnhancedMultihopRAG
        
        rag_system = EnhancedMultihopRAG()
        print(f"   ✅ RAG system created: {type(rag_system)}")
        
        # Test a simple search
        test_query = "§ 33A udlandslempelse"
        try:
            results = rag_system.search(test_query, max_results=1)
            if results and len(results) > 0:
                print(f"   ✅ RAG search working: {len(results)} results for '{test_query}'")
            else:
                print(f"   ⚠️ RAG search returned no results for '{test_query}'")
                issues_found.append("RAG search returns empty results")
        except Exception as e:
            print(f"   ❌ RAG search failed: {e}")
            issues_found.append("RAG search functionality broken")
            
    except Exception as e:
        print(f"   ❌ RAG system error: {e}")
        issues_found.append("RAG system initialization failed")
    
    # 4. Test hybrid system creation with real components
    print("\n4. 🧪 Testing hybrid system with real components...")
    
    try:
        # Create real RAG function
        def create_real_rag_function():
            try:
                from core.rag_system.enhanced_multihop_rag import EnhancedMultihopRAG
                rag_system = EnhancedMultihopRAG()
                
                def rag_search_function(query: str) -> List[Dict]:
                    results = rag_system.search(query, max_results=3)
                    formatted_results = []
                    for result in results:
                        formatted_results.append({
                            'content': result.get('text', result.get('content', '')),
                            'law_source': result.get('source', result.get('law_source', 'Unknown')),
                            'confidence': result.get('confidence', 0.8)
                        })
                    return formatted_results
                
                return rag_search_function
            except Exception as e:
                print(f"   ⚠️ Could not create real RAG function: {e}")
                return None
        
        real_rag_function = create_real_rag_function()
        
        if real_rag_function:
            print("   ✅ Real RAG function created")
            
            # Test RAG function
            test_results = real_rag_function("§ 33A")
            print(f"   📊 RAG function test: {len(test_results)} results")
            
            # Create hybrid system with real components
            hybrid_system = create_hybrid_phase_5a_system(
                openai_api_key=api_key_env,  # Use real API key if available
                rag_search_function=real_rag_function
            )
            
            print(f"   ✅ Hybrid system created with real components")
            print(f"   📊 Available: {hybrid_system.available}")
            print(f"   🔧 Hybrid enabled: {hybrid_system.hybrid_enabled}")
            
            if not hybrid_system.available:
                print("   ⚠️ System still not available - checking internal system...")
                if hasattr(hybrid_system, 'system') and hybrid_system.system:
                    print(f"   🔍 Internal system exists: {type(hybrid_system.system)}")
                else:
                    print("   ❌ No internal system created")
                    issues_found.append("Internal hybrid system not created")
            
        else:
            print("   ❌ Could not create real RAG function")
            issues_found.append("Real RAG function creation failed")
            
    except Exception as e:
        print(f"   ❌ Hybrid system creation with real components failed: {e}")
        issues_found.append("Hybrid system creation with real components failed")
    
    # 5. Analyze system requirements
    print("\n5. 📋 Analyzing system requirements...")
    
    # Check if HybridSemanticSubsumption requires both API key AND RAG function
    try:
        from core.ai_agent.legal_reasoning.enhanced_subsumption_system import HybridSemanticSubsumption
        
        print("   🔍 Checking HybridSemanticSubsumption requirements...")
        
        # Look at the constructor
        import inspect
        sig = inspect.signature(HybridSemanticSubsumption.__init__)
        params = list(sig.parameters.keys())
        print(f"   📊 Constructor parameters: {params}")
        
        # Test what happens with None values
        try:
            test_system = HybridSemanticSubsumption(None, lambda x: [])
            print("   ✅ HybridSemanticSubsumption accepts None API key")
        except Exception as e:
            print(f"   ❌ HybridSemanticSubsumption rejects None API key: {e}")
            issues_found.append("HybridSemanticSubsumption requires non-None API key")
            fixes_needed.append("Provide valid OpenAI API key")
            
    except Exception as e:
        print(f"   ❌ Could not analyze HybridSemanticSubsumption: {e}")
    
    # Summary
    print("\n" + "=" * 60)
    print("📊 DIAGNOSTIC SUMMARY")
    print(f"Issues found: {len(issues_found)}")
    print(f"Fixes needed: {len(fixes_needed)}")
    
    if issues_found:
        print("\n❌ ISSUES IDENTIFIED:")
        for i, issue in enumerate(issues_found, 1):
            print(f"   {i}. {issue}")
    
    if fixes_needed:
        print("\n🔧 FIXES NEEDED:")
        for i, fix in enumerate(fixes_needed, 1):
            print(f"   {i}. {fix}")
    
    if not issues_found:
        print("\n🎉 NO CRITICAL ISSUES FOUND")
        print("The fallback mode might be due to configuration, not technical problems.")
    
    return {
        'issues_found': issues_found,
        'fixes_needed': fixes_needed,
        'diagnostic_complete': True
    }

if __name__ == "__main__":
    results = diagnose_fallback_causes()
    
    if results['issues_found']:
        print(f"\n🚨 DIAGNOSTIC COMPLETE: {len(results['issues_found'])} issues need attention")
        exit(1)
    else:
        print("\n✅ DIAGNOSTIC COMPLETE: System appears technically sound")
        exit(0) 