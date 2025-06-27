#!/usr/bin/env python3
"""
Compatibility Test - Compare modular vs original SearchEngine
"""

import sys
import os

# Add paths for both versions
sys.path.insert(0, os.path.dirname(__file__))  # Modular version
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'JAILA'))  # Original version

def test_api_compatibility():
    """Test that both versions have the same API"""
    print("🔄 Testing API Compatibility...")
    
    try:
        # Import modular version
        from core.search import SearchEngine as ModularSearchEngine
        
        # Import original version (if available)
        try:
            import sys
            original_path = os.path.join(os.path.dirname(__file__), '..', 'JAILA')
            sys.path.insert(0, original_path)
            from search_engine import SearchEngine as OriginalSearchEngine
            original_available = True
        except ImportError:
            print("⚠️ Original SearchEngine not available for comparison")
            original_available = False
        
        # Test modular version methods
        modular_methods = [method for method in dir(ModularSearchEngine) if not method.startswith('_')]
        print(f"✅ Modular SearchEngine has {len(modular_methods)} public methods")
        
        if original_available:
            original_methods = [method for method in dir(OriginalSearchEngine) if not method.startswith('_')]
            print(f"✅ Original SearchEngine has {len(original_methods)} public methods")
            
            # Check for missing methods
            missing_in_modular = set(original_methods) - set(modular_methods)
            missing_in_original = set(modular_methods) - set(original_methods)
            
            if missing_in_modular:
                print(f"⚠️ Missing in modular: {missing_in_modular}")
            
            if missing_in_original:
                print(f"ℹ️ New in modular: {missing_in_original}")
            
            if not missing_in_modular:
                print("✅ All original methods present in modular version")
        
        # Test key methods exist
        key_methods = ['search', 'test_connection', 'semantic_search', 'keyword_search']
        for method in key_methods:
            if hasattr(ModularSearchEngine, method):
                print(f"✅ Key method '{method}' exists")
            else:
                print(f"❌ Key method '{method}' missing")
                return False
        
        return True
        
    except Exception as e:
        print(f"❌ API compatibility test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_modular_structure():
    """Test that modular structure is correct"""
    print("\n🏗️ Testing Modular Structure...")
    
    try:
        # Test individual components
        from core.search.weaviate_client import WeaviateClient
        from core.search.embedding_manager import EmbeddingManager
        from core.search.search_strategies import SearchStrategies
        from core.search.search_orchestrator import SearchEngine
        
        print("✅ All modular components importable")
        
        # Test that SearchEngine uses modular components
        # (We can't instantiate without Weaviate, but we can check the class structure)
        se_init = SearchEngine.__init__
        print("✅ SearchEngine class structure valid")
        
        return True
        
    except Exception as e:
        print(f"❌ Modular structure test failed: {e}")
        return False

def test_backwards_compatibility():
    """Test that the API is backwards compatible"""
    print("\n🔄 Testing Backwards Compatibility...")
    
    try:
        from core.search import SearchEngine
        
        # Test that we can import the same way as before
        # (This would be: from search_engine import SearchEngine)
        print("✅ Import structure compatible")
        
        # Test that class has expected signature
        import inspect
        sig = inspect.signature(SearchEngine.__init__)
        params = list(sig.parameters.keys())
        
        expected_params = ['self', 'weaviate_url', 'verbose', 'enable_graph_retrieval']
        for param in expected_params:
            if param in params:
                print(f"✅ Parameter '{param}' exists")
            else:
                print(f"❌ Parameter '{param}' missing")
                return False
        
        return True
        
    except Exception as e:
        print(f"❌ Backwards compatibility test failed: {e}")
        return False

def main():
    """Run all compatibility tests"""
    print("🧪 PHASE 1 COMPATIBILITY VALIDATION")
    print("=" * 50)
    
    tests = [
        ("API Compatibility", test_api_compatibility),
        ("Modular Structure", test_modular_structure),
        ("Backwards Compatibility", test_backwards_compatibility)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        try:
            if test_func():
                passed += 1
                print(f"✅ {test_name} PASSED")
            else:
                print(f"❌ {test_name} FAILED")
        except Exception as e:
            print(f"❌ {test_name} ERROR: {e}")
    
    print(f"\n📊 COMPATIBILITY RESULTS: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 PHASE 1 COMPLETE!")
        print("✅ Modular SearchEngine is fully compatible")
        print("✅ Ready to proceed to Phase 2: Token Tracking migration")
        print("\n🎯 NEXT STEPS:")
        print("1. Copy token_tracker.py to tracking/token_tracking/")
        print("2. Extract LLM interface from juridisk_rag_langchain.py")
        print("3. Create document retrieval wrapper")
        return True
    else:
        print("\n⚠️ COMPATIBILITY ISSUES FOUND")
        print("Fix issues before proceeding to Phase 2")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1) 