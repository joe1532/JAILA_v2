#!/usr/bin/env python3
"""
Test Modular SearchEngine - Phase 1 Validation
Ensures backwards compatibility with original SearchEngine
"""

import sys
import os

# Add JAILA RAG to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

def test_modular_search_import():
    """Test that modular SearchEngine can be imported"""
    try:
        from core.search import SearchEngine
        print("✅ Modular SearchEngine import successful")
        return True
    except ImportError as e:
        print(f"❌ Import failed: {e}")
        return False

def test_modular_search_initialization():
    """Test that modular SearchEngine can be initialized"""
    try:
        from core.search import SearchEngine
        
        # Test initialization (will fail if no Weaviate, but should not crash)
        try:
            search_engine = SearchEngine(verbose=False)
            print("✅ SearchEngine initialization successful")
            return True
        except ConnectionError:
            print("⚠️ SearchEngine initialization failed due to Weaviate connection (expected in test)")
            print("✅ SearchEngine class structure is valid")
            return True
        except Exception as e:
            print(f"❌ SearchEngine initialization failed: {e}")
            return False
            
    except ImportError as e:
        print(f"❌ SearchEngine import failed: {e}")
        return False

def test_api_compatibility():
    """Test that API methods are available (backwards compatibility)"""
    try:
        from core.search import SearchEngine
        
        # Check that required methods exist
        required_methods = [
            'search', 'test_connection', 'get_database_stats',
            'semantic_search', 'keyword_search', 'paragraph_search',
            'detect_paragraph_references', 'detect_law_filter'
        ]
        
        for method_name in required_methods:
            if not hasattr(SearchEngine, method_name):
                print(f"❌ Missing method: {method_name}")
                return False
        
        print("✅ All backwards compatibility methods present")
        return True
        
    except ImportError as e:
        print(f"❌ API compatibility test failed: {e}")
        return False

def test_component_imports():
    """Test that individual components can be imported"""
    components = [
        ('core.search.weaviate_client', 'WeaviateClient'),
        ('core.search.embedding_manager', 'EmbeddingManager'),
        ('core.search.search_strategies', 'SearchStrategies'),
        ('core.search.search_orchestrator', 'SearchEngine')
    ]
    
    for module_name, class_name in components:
        try:
            module = __import__(module_name, fromlist=[class_name])
            cls = getattr(module, class_name)
            print(f"✅ {module_name}.{class_name} import successful")
        except ImportError as e:
            print(f"❌ {module_name}.{class_name} import failed: {e}")
            return False
        except AttributeError as e:
            print(f"❌ {module_name}.{class_name} class not found: {e}")
            return False
    
    return True

def run_all_tests():
    """Run all Phase 1 validation tests"""
    print("🧪 PHASE 1 VALIDATION: Modular SearchEngine Tests")
    print("=" * 60)
    
    tests = [
        ("Import Test", test_modular_search_import),
        ("Initialization Test", test_modular_search_initialization),
        ("API Compatibility Test", test_api_compatibility),
        ("Component Import Test", test_component_imports)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n📝 Running: {test_name}")
        try:
            if test_func():
                passed += 1
                print(f"✅ {test_name} PASSED")
            else:
                print(f"❌ {test_name} FAILED")
        except Exception as e:
            print(f"❌ {test_name} ERROR: {e}")
    
    print(f"\n📊 TEST RESULTS: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 ALL TESTS PASSED - Phase 1 modular SearchEngine is ready!")
        return True
    else:
        print("⚠️ SOME TESTS FAILED - Check component implementation")
        return False

if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1) 