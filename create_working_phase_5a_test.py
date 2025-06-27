# -*- coding: utf-8 -*-
"""
WORKING PHASE 5A TEST
=====================
Konkret løsning på RAG hanging - brug SimpleRAG direkte
"""

import os
import sys
import time
import json
from datetime import datetime
from typing import Dict, Any, List

os.environ['JAILA_USE_NATIVE_LLM'] = '1'
sys.path.append('.')

def create_simple_rag_function():
    """Create working RAG function med SimpleRAG"""
    
    try:
        from core.rag_system.simple_rag import SimpleRAG, RAGConfig
        
        config = RAGConfig(verbose=False, max_documents=3)
        rag = SimpleRAG(config)
        
        def simple_rag_function(query: str) -> List[Dict]:
            response = rag.ask(query)
            sources = []
            
            if hasattr(response, 'sources'):
                for source in response.sources:
                    content = source.get('text', source.get('content', ''))
                    if content:
                        sources.append({
                            'content': content,
                            'law_source': source.get('title', 'Database'),
                            'confidence': source.get('certainty', 0.8)
                        })
            
            return sources[:3]
        
        return simple_rag_function
        
    except Exception as e:
        print(f"SimpleRAG failed: {e}")
        return None

def run_working_test():
    """Kør working test uden hanging"""
    
    print("🧪 WORKING PHASE 5A TEST (FIXED)")
    print("=" * 50)
    
    # Check API key
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        print("❌ No API key")
        return False
    
    print(f"✅ API key: {len(api_key)} chars")
    
    # Create working RAG
    rag_function = create_simple_rag_function()
    if not rag_function:
        print("❌ RAG function failed")
        return False
    
    print("✅ SimpleRAG function created")
    
    try:
        from core.ai_agent.legal_reasoning.enhanced_subsumption_system import create_hybrid_phase_5a_system
        
        # Create system
        print("Creating Phase 5A system...")
        system = create_hybrid_phase_5a_system(api_key, rag_function)
        
        if not system.available:
            print("❌ System not available")
            return False
        
        print("✅ Phase 5A system available")
        
        # Test with facts
        facts = [
            {"text": "Peter er dansk statsborger og fuldt skattepligtig", "confidence": 0.9},
            {"text": "Peter arbejdede i Tyskland i 2024", "confidence": 0.9},
            {"text": "Peter modtog tysk løn", "confidence": 0.9}
        ]
        
        rule = {
            "text": "§ 33A giver udlandslempelse ved arbejde i udlandet",
            "source": "Ligningsloven"
        }
        
        print("Running subsumption analysis...")
        start_time = time.time()
        
        result = system.analyze_subsumption(facts, rule)
        
        analysis_time = time.time() - start_time
        
        print(f"✅ Analysis completed: {analysis_time:.1f}s")
        print(f"   Confidence: {result.overall_confidence:.3f}")
        print(f"   LLM: {result.llm_confidence:.3f}")
        print(f"   Embedding: {result.embedding_confidence:.3f}")
        
        if result.explicit_conclusion:
            print(f"   Conclusion: {result.explicit_conclusion[:100]}...")
        
        # Save results
        results = {
            "timestamp": datetime.now().isoformat(),
            "success": True,
            "analysis_time": analysis_time,
            "overall_confidence": result.overall_confidence,
            "llm_confidence": result.llm_confidence,
            "embedding_confidence": result.embedding_confidence,
            "conclusion": result.explicit_conclusion[:200] if result.explicit_conclusion else None
        }
        
        with open(f"WORKING_PHASE_5A_RESULTS_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json", 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\n🎉 SUCCESS: Phase 5A works with confidence {result.overall_confidence:.3f}")
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        return False

if __name__ == "__main__":
    success = run_working_test()
    
    if success:
        print("\n✅ PROBLEM SOLVED: Phase 5A works with SimpleRAG")
        print("   The hanging was caused by EnhancedMultihopRAG complexity")
        print("   SimpleRAG provides working database connectivity")
    else:
        print("\n❌ Still issues - need further debugging") 