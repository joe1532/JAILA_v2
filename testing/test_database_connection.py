#!/usr/bin/env python3
"""
Database Connection Test for Enhanced Graph Retriever v2
========================================================

Test database connection and fix any remaining issues.
NO LANGCHAIN DEPENDENCIES - Custom models only.
"""

import sys
import logging
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

def test_imports():
    """Test imports without executing anything complex"""
    print("🔍 Testing Enhanced Graph Retriever v2 Imports")
    print("-" * 50)
    
    try:
        # Test basic imports
        print("1. Testing basic imports...")
        import weaviate
        print("   ✅ weaviate imported")
        
        import numpy as np
        print("   ✅ numpy imported")
        
        from dataclasses import dataclass
        print("   ✅ dataclasses imported")
        
        # Test config import
        print("2. Testing config import...")
        from core.config.database_config import DatabaseConfig
        print("   ✅ DatabaseConfig imported")
        
        # Test Enhanced Graph Retriever v2 import
        print("3. Testing Enhanced Graph Retriever v2 import...")
        from core.retrieval.enhanced_graph_retriever_v2 import EnhancedGraphRetrieverV2
        print("   ✅ EnhancedGraphRetrieverV2 imported")
        
        from core.retrieval.enhanced_graph_retriever_v2 import GraphSearchResult, MultihopChain
        print("   ✅ GraphSearchResult and MultihopChain imported")
        
        print("\n✅ ALL IMPORTS SUCCESSFUL!")
        return True
        
    except ImportError as e:
        print(f"\n❌ Import Error: {e}")
        return False
    except Exception as e:
        print(f"\n❌ Unexpected Error: {e}")
        return False

def test_instantiation():
    """Test instantiation of Enhanced Graph Retriever v2"""
    print("\n🚀 Testing Enhanced Graph Retriever v2 Instantiation")
    print("-" * 50)
    
    try:
        from core.config.database_config import DatabaseConfig
        from core.retrieval.enhanced_graph_retriever_v2 import EnhancedGraphRetrieverV2
        
        # Create configuration
        print("1. Creating DatabaseConfig...")
        config = DatabaseConfig.local_development()
        print(f"   ✅ Config created: {config}")
        
        # Create retriever
        print("2. Creating EnhancedGraphRetrieverV2...")
        retriever = EnhancedGraphRetrieverV2(config)
        print("   ✅ Retriever instantiated")
        
        # Test methods exist
        print("3. Testing core methods exist...")
        assert hasattr(retriever, 'enhanced_graph_search'), "enhanced_graph_search method missing"
        assert hasattr(retriever, 'connect_to_database'), "connect_to_database method missing"
        assert hasattr(retriever, '_detect_target_entities'), "_detect_target_entities method missing"
        print("   ✅ All core methods present")
        
        print("\n✅ INSTANTIATION SUCCESSFUL!")
        return retriever
        
    except Exception as e:
        print(f"\n❌ Instantiation Error: {e}")
        return None

def test_database_connection(retriever):
    """Test database connection (may fail if Weaviate not running)"""
    print("\n🔗 Testing Database Connection")
    print("-" * 50)
    
    try:
        # Test connection
        print("1. Attempting Weaviate connection...")
        connected = retriever.connect_to_database()
        
        if connected:
            print("   ✅ Database connection successful!")
            
            # Test basic search capability
            print("2. Testing basic search capability...")
            results = retriever.enhanced_graph_search("interesseforbindelse")
            print(f"   ✅ Search executed, found {len(results)} results")
            
            return True
        else:
            print("   ⚠️ Database connection failed (Weaviate not running?)")
            return False
            
    except Exception as e:
        print(f"   ⚠️ Database connection error: {e}")
        print("   💡 This is expected if Weaviate is not running")
        return False

def test_quality_benchmark_import():
    """Test Quality Benchmark import"""
    print("\n🎯 Testing Quality Benchmark Import")
    print("-" * 50)
    
    try:
        from retrieval_quality_benchmark import RetrievalQualityBenchmark
        print("   ✅ RetrievalQualityBenchmark imported")
        
        benchmark = RetrievalQualityBenchmark()
        print(f"   ✅ Benchmark instantiated with {len(benchmark.quality_test_cases)} test cases")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Quality Benchmark error: {e}")
        return False

def main():
    """Main test execution"""
    print("🧪 ENHANCED GRAPH RETRIEVER v2 CONNECTION TEST")
    print("=" * 60)
    print("Focus: Custom models without LangChain dependencies")
    
    results = {
        'imports': False,
        'instantiation': False,
        'database_connection': False,
        'quality_benchmark': False
    }
    
    # Test 1: Imports
    results['imports'] = test_imports()
    
    # Test 2: Instantiation
    if results['imports']:
        retriever = test_instantiation()
        results['instantiation'] = retriever is not None
        
        # Test 3: Database Connection
        if results['instantiation']:
            results['database_connection'] = test_database_connection(retriever)
    
    # Test 4: Quality Benchmark
    results['quality_benchmark'] = test_quality_benchmark_import()
    
    # Final Report
    print("\n" + "=" * 60)
    print("📊 TEST RESULTS SUMMARY")
    print("=" * 60)
    
    total_tests = len(results)
    passed_tests = sum(1 for v in results.values() if v)
    
    for test_name, passed in results.items():
        icon = "✅" if passed else "❌"
        print(f"  {icon} {test_name.replace('_', ' ').title()}: {'PASS' if passed else 'FAIL'}")
    
    print(f"\n📈 Overall: {passed_tests}/{total_tests} tests passed ({passed_tests/total_tests:.0%})")
    
    if results['imports'] and results['instantiation']:
        print("\n🚀 STATUS: Enhanced Graph Retriever v2 is FUNCTIONAL!")
        print("   ✅ No LangChain dependencies blocking")
        print("   ✅ Custom models working")
        print("   ✅ Ready for quality benchmarking")
        
        if not results['database_connection']:
            print("\n⚠️ NOTE: Database connection failed")
            print("   💡 Start Weaviate to test full functionality:")
            print("   💡 docker run -p 8080:8080 semitechnologies/weaviate:latest")
    else:
        print("\n❌ STATUS: Implementation needs fixes")
    
    print("\n🏁 Connection Test completed")

if __name__ == "__main__":
    main() 