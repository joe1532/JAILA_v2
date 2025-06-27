#!/usr/bin/env python3
"""
MINIMAL MAIN.PY - Test version for Phase 4
"""

import os
import sys

# Add current directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

class MultihopJuridiskRAG:
    """Minimal RAG interface for testing"""
    
    def __init__(self, weaviate_url="http://localhost:8080", verbose=True):
        self.verbose = verbose
        
        if verbose:
            print("🚀 MINIMAL JAILA RAG - TESTING VERSION")
        
        # Import components individually to avoid circular imports
        try:
            from core.search import SearchEngine
            self.search_engine = SearchEngine(weaviate_url=weaviate_url, verbose=verbose)
            if verbose:
                print("✅ Search Engine loaded")
        except Exception as e:
            if verbose:
                print(f"❌ Search Engine failed: {e}")
            self.search_engine = None
        
        try:
            from core.llm import LLMManager, LLMConfig
            llm_config = LLMConfig()
            self.llm_manager = LLMManager(config=llm_config, verbose=verbose)
            if verbose:
                print("✅ LLM Manager loaded")
        except Exception as e:
            if verbose:
                print(f"❌ LLM Manager failed: {e}")
            self.llm_manager = None
    
    def ask(self, question: str) -> dict:
        """Simple ask method"""
        if not self.search_engine:
            return {
                "answer": "Search engine not available",
                "confidence": 0.0,
                "reasoning_type": "error",
                "generation_time": 0.0
            }
        
        # Simple search and return
        try:
            results = self.search_engine.semantic_search(question, limit=3)
            if results:
                answer = f"Found {len(results)} results for: {question}"
                if results[0].get("text"):
                    answer = results[0]["text"][:200] + "..."
            else:
                answer = "No results found"
            
            return {
                "answer": answer,
                "confidence": 0.8,
                "reasoning_type": "simple_search",
                "generation_time": 0.1
            }
        except Exception as e:
            return {
                "answer": f"Error: {e}",
                "confidence": 0.0,
                "reasoning_type": "error",
                "generation_time": 0.0
            }
    
    def test_connection(self) -> bool:
        """Test system connection"""
        if not self.search_engine:
            return False
        return self.search_engine.test_connection()
    
    def get_system_status(self) -> dict:
        """Get system status"""
        return {
            "system_healthy": self.test_connection(),
            "components": {
                "search_engine": self.search_engine is not None,
                "llm_manager": self.llm_manager is not None
            }
        }

if __name__ == "__main__":
    print("🧪 TESTING MINIMAL MAIN.PY")
    
    # Test initialization
    rag = MultihopJuridiskRAG(verbose=True)
    
    # Test connection
    healthy = rag.test_connection()
    print(f"System healthy: {'✅' if healthy else '❌'}")
    
    # Test question
    if healthy:
        result = rag.ask("§ 2")
        print(f"Answer: {result['answer'][:100]}...")
        print(f"Confidence: {result['confidence']}")
    
    print("✅ MINIMAL TEST COMPLETE") 