#!/usr/bin/env python3
"""
Simple test without external dependencies
"""

import sys
import os

# Add current directory to path
sys.path.insert(0, os.path.dirname(__file__))

def test_basic_import():
    """Test basic import without Weaviate connection"""
    print("🧪 Testing basic imports...")
    
    try:
        # Test if we can import the classes without initializing them
        from core.search.weaviate_client import WeaviateClient
        print("✅ WeaviateClient class imported")
        
        from core.search.embedding_manager import EmbeddingManager  
        print("✅ EmbeddingManager class imported")
        
        from core.search.search_strategies import SearchStrategies
        print("✅ SearchStrategies class imported")
        
        from core.search.search_orchestrator import SearchEngine
        print("✅ SearchEngine class imported")
        
        # Test package import
        from core.search import SearchEngine as SE
        print("✅ Package import works")
        
        return True
        
    except Exception as e:
        print(f"❌ Import failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run simple test"""
    print("🚀 SIMPLE PHASE 1 TEST")
    print("=" * 30)
    
    if test_basic_import():
        print("\n🎉 SUCCESS!")
        print("✅ All modular components can be imported")
        print("✅ Phase 1 structure is correct")
        return True
    else:
        print("\n❌ FAILED!")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1) 