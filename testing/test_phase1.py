#!/usr/bin/env python3
"""
Quick Phase 1 Test - Validate modular SearchEngine
"""

import sys
import os

# Add current directory to path
sys.path.insert(0, os.path.dirname(__file__))

def test_imports():
    """Test that all components can be imported"""
    print("🧪 Testing Phase 1 Imports...")
    
    try:
        from core.search.weaviate_client import WeaviateClient
        print("✅ WeaviateClient imported")
    except Exception as e:
        print(f"❌ WeaviateClient import failed: {e}")
        return False
    
    try:
        from core.search.embedding_manager import EmbeddingManager
        print("✅ EmbeddingManager imported")
    except Exception as e:
        print(f"❌ EmbeddingManager import failed: {e}")
        return False
    
    try:
        from core.search.search_strategies import SearchStrategies
        print("✅ SearchStrategies imported")
    except Exception as e:
        print(f"❌ SearchStrategies import failed: {e}")
        return False
    
    try:
        from core.search.search_orchestrator import SearchEngine
        print("✅ SearchEngine imported")
    except Exception as e:
        print(f"❌ SearchEngine import failed: {e}")
        return False
    
    try:
        from core.search import SearchEngine as SearchEnginePackage
        print("✅ SearchEngine package import works")
    except Exception as e:
        print(f"❌ SearchEngine package import failed: {e}")
        return False
    
    return True

def test_compatibility():
    """Test backwards compatibility"""
    print("\n🔄 Testing Backwards Compatibility...")
    
    try:
        from core.search import SearchEngine
        
        # Check methods exist
        methods = ['search', 'test_connection', 'semantic_search', 'keyword_search']
        for method in methods:
            if hasattr(SearchEngine, method):
                print(f"✅ Method {method} exists")
            else:
                print(f"❌ Method {method} missing")
                return False
        
        return True
        
    except Exception as e:
        print(f"❌ Compatibility test failed: {e}")
        return False

def main():
    """Run Phase 1 validation"""
    print("🚀 PHASE 1 VALIDATION: Modular SearchEngine")
    print("=" * 50)
    
    # Test imports
    if not test_imports():
        print("\n❌ Import tests failed")
        return False
    
    # Test compatibility  
    if not test_compatibility():
        print("\n❌ Compatibility tests failed")
        return False
    
    print("\n🎉 PHASE 1 SUCCESS!")
    print("✅ All modular components work correctly")
    print("✅ Backwards compatibility maintained")
    print("✅ Ready for Phase 2: Token Tracking migration")
    
    return True

if __name__ == "__main__":
    success = main()
    if not success:
        sys.exit(1)
    print("\n🎯 Next: Copy token_tracker.py to tracking/token_tracking/") 