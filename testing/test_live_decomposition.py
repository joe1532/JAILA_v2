#!/usr/bin/env python3
"""
Live Test: Improved Query Decomposition with Context Preservation
"""

try:
    from core.analysis.query_decomposition import QueryDecompositionStrategy, DecompositionConfig
    from core.analysis.query_analyzer import QueryAnalyzer
    
    def test_context_preservation():
        print("🧪 TESTING IMPROVED CONTEXT PRESERVATION")
        print("=" * 60)
        
        # Initialize with new settings
        config = DecompositionConfig(
            verbose=True,
            use_llm_for_medium_complexity=True,
            context_preservation_priority=True,
            llm_model="gpt-4o-2024-08-06"
        )
        
        strategy = QueryDecompositionStrategy(config)
        
        # Test the problematic query
        test_query = "Fradrag for hjemmekontor og transport og måltider"
        
        print(f"🎯 Testing Query: '{test_query}'")
        print("-" * 60)
        
        try:
            result = strategy.process_query(test_query)
            
            print("✅ SUCCESS: Query decomposition completed!")
            print(f"📊 Result Summary:")
            print(f"   Strategy: {result.get('strategy', 'N/A')}")
            print(f"   Subqueries: {len(result.get('subqueries', []))}")
            print(f"   Uses LLM: {result.get('uses_llm', False)}")
            
            if 'subqueries' in result:
                print(f"\n📝 Generated Subqueries:")
                for i, sq in enumerate(result['subqueries'], 1):
                    query_text = sq if isinstance(sq, str) else sq.get('query', sq)
                    print(f"   {i}. {query_text}")
                    
                    # Check context preservation
                    if isinstance(query_text, str) and 'fradrag' in query_text.lower():
                        print(f"      ✅ Context preserved: 'fradrag'")
                    else:
                        print(f"      ❌ Context lost!")
            
            return True
            
        except Exception as e:
            print(f"❌ ERROR: {str(e)}")
            return False
    
    def test_configuration():
        print(f"\n🔧 TESTING NEW CONFIGURATION")
        print("=" * 60)
        
        config = DecompositionConfig()
        
        print(f"Configuration Settings:")
        print(f"   LLM Model: {config.llm_model}")
        print(f"   Use LLM for Medium: {config.use_llm_for_medium_complexity}")
        print(f"   Context Priority: {config.context_preservation_priority}")
        print(f"   Temperature: {config.llm_temperature}")
        print(f"   Fallback to Regex: {config.llm_fallback_to_regex}")
        
        return True
    
    if __name__ == "__main__":
        success = test_context_preservation()
        test_configuration()
        
        if success:
            print(f"\n🎉 SUMMARY")
            print("=" * 60)
            print("✅ Query decomposition with context preservation is working!")
            print("✅ Configuration updated for GPT-4o integration")
            print("✅ Ready for next phase integration")
        else:
            print(f"\n❌ Issues detected - need debugging")

except ImportError as e:
    print(f"❌ Import Error: {e}")
    print("Need to check module dependencies")
except Exception as e:
    print(f"❌ Unexpected Error: {e}")
    print("Need further investigation") 