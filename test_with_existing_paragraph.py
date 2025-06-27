#!/usr/bin/env python3
"""
TEST: AI-Agent Terminal med en paragraf der FINDES (§ 8)
"""

import os
import sys
sys.path.append('.')

def test_with_existing_paragraph():
    """Tester AI-Agent Terminal med § 8 som vi ved findes"""
    
    print("🧪 TESTING AI-Agent Terminal med § 8...")
    
    # Set Hetzner server URL
    os.environ['WEAVIATE_URL'] = "http://37.27.205.43:8080"
    
    # Import AI-Agent Terminal 
    from ai_agent_terminal_enhanced import process_query_enhanced
    
    # Test query med § 8 som vi ved findes
    test_query = """En dansk skatteyder har en aktiepost på 15% i et dansk selskab. 
    Selskabet sælger nu alle sine aktiver og vil blive opløst. 
    Hvilke skattemæssige konsekvenser har dette for aktionæren under § 8 reglerne?"""
    
    print(f"Query: {test_query}")
    
    try:
        result = process_query_enhanced(test_query)
        
        print(f"\n📊 RESULTAT:")
        print(f"Response: {result.get('response', 'N/A')[:200]}...")
        print(f"Confidence: {result.get('confidence', 'N/A')}")
        print(f"Phase 5A Enhanced: {result.get('metadata', {}).get('phase_5a_enhanced', 'N/A')}")
        print(f"Sources count: {len(result.get('sources', []))}")
        
        # Check if sources have content
        if result.get('sources'):
            first_source = result['sources'][0]
            print(f"First source title: {first_source.get('title', 'N/A')}")
            print(f"First source relevance: {first_source.get('relevance_score', 'N/A')}")
            
        return result
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    test_with_existing_paragraph() 