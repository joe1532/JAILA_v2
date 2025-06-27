# Quick Fallback Diagnosis
import os
import sys

os.environ['JAILA_USE_NATIVE_LLM'] = '1'
sys.path.append('.')

def quick_diagnosis():
    print("🔍 QUICK FALLBACK DIAGNOSIS")
    
    # 1. Check OpenAI API key
    api_key = os.getenv('OPENAI_API_KEY')
    print(f"OpenAI API key: {'Found' if api_key else 'Missing'}")
    
    # 2. Check imports
    try:
        from core.ai_agent.legal_reasoning.enhanced_subsumption_system import create_hybrid_phase_5a_system
        print("✅ Hybrid system import OK")
    except Exception as e:
        print(f"❌ Import error: {e}")
        return
    
    # 3. Test system creation with/without API key
    def mock_rag(q):
        return [{"content": "test", "law_source": "test"}]
    
    print("\nTesting system creation:")
    
    # Test with None API key
    system1 = create_hybrid_phase_5a_system(None, mock_rag)
    print(f"With None API key - Available: {system1.available}")
    
    # Test with real API key if available
    if api_key:
        system2 = create_hybrid_phase_5a_system(api_key, mock_rag)
        print(f"With real API key - Available: {system2.available}")
    else:
        print("No API key to test with")
    
    # 4. Check Phase5AHybridInterface logic
    print(f"\nSystem1 details:")
    print(f"- Available: {system1.available}")
    print(f"- Hybrid enabled: {system1.hybrid_enabled}")
    print(f"- Has system: {hasattr(system1, 'system') and system1.system is not None}")
    
    return system1

if __name__ == "__main__":
    system = quick_diagnosis() 