#!/usr/bin/env python3
"""
Diagnostic script to test where Agent Controller hangs during initialization
"""

import time
import sys

def test_component(name, import_func):
    """Test loading a component with timing"""
    print(f"🔄 Testing {name}...")
    start_time = time.time()
    try:
        result = import_func()
        elapsed = time.time() - start_time
        print(f"✅ {name} loaded in {elapsed:.2f}s")
        return result, elapsed
    except Exception as e:
        elapsed = time.time() - start_time
        print(f"❌ {name} failed after {elapsed:.2f}s: {e}")
        return None, elapsed

def main():
    print("🧪 JAILA Agent Controller Startup Diagnostic")
    print("=" * 50)
    
    total_start = time.time()
    
    # Test 1: RAGAdapter (this might be the slow one)
    def load_rag_adapter():
        from core.ai_agent.tools.rag_adapter import RAGAdapter
        return RAGAdapter()
    
    rag_adapter, rag_time = test_component("RAGAdapter", load_rag_adapter)
    
    if rag_adapter is None:
        print("💥 RAGAdapter failed - stopping test")
        return
    
    # Test 2: Phase 5A system
    def load_phase_5a():
        from core.ai_agent.legal_reasoning.enhanced_subsumption_system import create_hybrid_phase_5a_system
        import os
        return create_hybrid_phase_5a_system(
            openai_api_key=os.getenv('OPENAI_API_KEY'),
            rag_search_function=rag_adapter.search_rag
        )
    
    phase_5a, phase5a_time = test_component("Phase 5A Hybrid System", load_phase_5a)
    
    # Test 3: Individual Agent Controller components
    def load_document_processor():
        from core.ai_agent.document_processing.document_processor import DocumentProcessor
        return DocumentProcessor()
    
    doc_proc, doc_time = test_component("DocumentProcessor", load_document_processor)
    
    def load_legal_reasoning():
        from core.ai_agent.legal_reasoning import LegalReasoningEngine
        return LegalReasoningEngine()
    
    legal_engine, legal_time = test_component("LegalReasoningEngine", load_legal_reasoning)
    
    # Test 4: Full Agent Controller
    def load_agent_controller():
        from core.ai_agent.agents.agent_controller import AgentController
        return AgentController(verbose=False)
    
    agent, agent_time = test_component("Full AgentController", load_agent_controller)
    
    # Summary
    total_time = time.time() - total_start
    print("\n📊 TIMING SUMMARY:")
    print(f"RAGAdapter: {rag_time:.2f}s")
    print(f"Phase 5A: {phase5a_time:.2f}s") 
    print(f"DocumentProcessor: {doc_time:.2f}s")
    print(f"LegalReasoningEngine: {legal_time:.2f}s")
    print(f"Full AgentController: {agent_time:.2f}s")
    print(f"Total time: {total_time:.2f}s")
    
    if agent:
        print(f"\n✅ SUCCESS! Agent Controller loaded successfully")
        print(f"Phase 5A System: {type(agent.phase_5a_system).__name__}")
    else:
        print(f"\n❌ FAILED! Agent Controller could not load")

if __name__ == "__main__":
    main() 