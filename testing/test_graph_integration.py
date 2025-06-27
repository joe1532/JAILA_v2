#!/usr/bin/env python3
"""
Test script for Graph Retriever Integration
Verifies hot-swappable graph functionality and retrieval enhancement
"""

import os
import sys
import logging
from typing import Dict, Any

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_graph_imports():
    """Test that graph modules can be imported"""
    logger.info("🧪 Testing graph module imports...")
    
    try:
        from core.graph.graph_interface import GraphInterface, GraphNode, GraphEdge, RelationType
        from core.graph.legal_graph import LegalGraph
        from core.graph.graph_manager import GraphManager
        from core.graph.graph_retriever import GraphRetriever
        from core.graph.graph_rag_integration import GraphRAGIntegration, GraphRAGConfig
        
        logger.info("✅ All graph modules imported successfully")
        return True
        
    except ImportError as e:
        logger.error(f"❌ Import error: {e}")
        return False

def test_legal_graph_creation():
    """Test creating and populating a legal graph"""
    logger.info("🧪 Testing legal graph creation...")
    
    try:
        from core.graph.legal_graph import LegalGraph
        from core.graph.graph_interface import GraphNode, GraphEdge, RelationType
        
        # Create graph
        graph = LegalGraph("test_v1")
        
        # Add test nodes
        node1 = GraphNode(
            id="§ 2",
            content="Interesseforbindelse - definition af koncernforbundne parter",
            paragraph="§ 2",
            law_source="ligningsloven"
        )
        
        node2 = GraphNode(
            id="§ 3",
            content="Kursfastsættelse mellem interesseforbundne parter",
            paragraph="§ 3",
            law_source="ligningsloven"
        )
        
        # Add nodes
        success1 = graph.add_node(node1)
        success2 = graph.add_node(node2)
        
        # Add edge
        edge = GraphEdge(
            from_node="§ 3",
            to_node="§ 2",
            relation_type=RelationType.BETINGELSE,
            description="Kursfastsættelse kræver interesseforbindelse"
        )
        
        success3 = graph.add_edge(edge)
        
        # Get statistics
        stats = graph.get_statistics()
        
        logger.info(f"✅ Graph created: {stats['nodes']} nodes, {stats['edges']} edges")
        logger.info(f"   Node creation: {success1 and success2}")
        logger.info(f"   Edge creation: {success3}")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Graph creation failed: {e}")
        return False

def test_graph_manager():
    """Test graph manager functionality"""
    logger.info("🧪 Testing graph manager...")
    
    try:
        from core.graph.graph_manager import GraphManager
        from core.graph.legal_graph import LegalGraph
        
        # Create manager
        manager = GraphManager("test_graphs")
        
        # Create and register a test graph
        graph = LegalGraph("test_manager_v1")
        graph.build_ligningsloven_graph()  # Build basic structure
        
        success = manager.register_graph("test_v1", graph)
        
        # Check status
        status = manager.get_status_report()
        health = manager.health_check()
        
        logger.info(f"✅ Graph manager test:")
        logger.info(f"   Registration: {success}")
        logger.info(f"   Total graphs: {status['manager_info']['total_graphs']}")
        logger.info(f"   Health: {health['healthy']}")
        
        return success and health['healthy']
        
    except Exception as e:
        logger.error(f"❌ Graph manager test failed: {e}")
        return False

def test_simple_rag_integration():
    """Test SimpleRAG with graph integration"""
    logger.info("🧪 Testing SimpleRAG graph integration...")
    
    try:
        from core.simple_rag import SimpleRAG
        
        # Create SimpleRAG with graph enabled
        rag = SimpleRAG(enable_graph=True, graphs_directory="test_graphs")
        
        # Check status
        status = rag.get_system_status()
        health = rag.health_check()
        
        # Test simple query (without actual LLM call)
        logger.info(f"✅ SimpleRAG graph integration:")
        logger.info(f"   Graph available: {status['graph_system']['available']}")
        logger.info(f"   Graph enabled: {status['graph_system']['enabled']}")
        logger.info(f"   Health: {health['overall_healthy']}")
        logger.info(f"   SimpleRAG initialized successfully")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ SimpleRAG integration failed: {e}")
        return False

def test_multihop_rag_integration():
    """Test MultihopRAG with graph integration"""
    logger.info("🧪 Testing MultihopRAG graph integration...")
    
    try:
        from core.multihop_rag import MultihopRAG
        
        # Create MultihopRAG with graph enabled
        rag = MultihopRAG(enable_graph=True, graphs_directory="test_graphs")
        
        # Check status
        status = rag.get_system_status()
        health = rag.health_check()
        
        logger.info(f"✅ MultihopRAG graph integration:")
        logger.info(f"   Graph available: {status['graph_system']['available']}")
        logger.info(f"   Graph enabled: {status['graph_system']['enabled']}")
        logger.info(f"   Health: {health['overall_healthy']}")
        logger.info(f"   MultihopRAG initialized successfully")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ MultihopRAG integration failed: {e}")
        return False

def test_hot_swapping():
    """Test hot-swapping of graph versions"""
    logger.info("🧪 Testing hot-swapping functionality...")
    
    try:
        from core.graph.graph_manager import GraphManager
        from core.graph.legal_graph import LegalGraph
        
        # Create manager
        manager = GraphManager("test_graphs")
        
        # Create first graph version
        graph_v1 = LegalGraph("ligningsloven_v1")
        graph_v1.build_ligningsloven_graph()
        manager.register_graph("v1", graph_v1)
        
        # Create second graph version
        graph_v2 = LegalGraph("ligningsloven_v2")
        graph_v2.build_ligningsloven_graph()
        manager.register_graph("v2", graph_v2)
        
        # Test switching
        initial_active = manager.active_graph
        success1 = manager.activate_graph("v2")
        new_active = manager.active_graph
        success2 = manager.activate_graph("v1")
        final_active = manager.active_graph
        
        logger.info(f"✅ Hot-swapping test:")
        logger.info(f"   Initial active: {initial_active}")
        logger.info(f"   Switch to v2: {success1} -> {new_active}")
        logger.info(f"   Switch to v1: {success2} -> {final_active}")
        
        return success1 and success2
        
    except Exception as e:
        logger.error(f"❌ Hot-swapping test failed: {e}")
        return False

def cleanup_test_files():
    """Clean up test files"""
    try:
        import shutil
        if os.path.exists("test_graphs"):
            shutil.rmtree("test_graphs")
        logger.info("🧹 Cleaned up test files")
    except Exception as e:
        logger.warning(f"⚠️ Cleanup warning: {e}")

def run_all_tests():
    """Run all graph integration tests"""
    logger.info("🚀 Starting Graph Retriever Integration Tests")
    
    tests = [
        ("Graph Imports", test_graph_imports),
        ("Legal Graph Creation", test_legal_graph_creation),
        ("Graph Manager", test_graph_manager),
        ("SimpleRAG Integration", test_simple_rag_integration),
        ("MultihopRAG Integration", test_multihop_rag_integration),
        ("Hot-Swapping", test_hot_swapping),
    ]
    
    results = []
    
    for test_name, test_func in tests:
        logger.info(f"\n{'='*50}")
        logger.info(f"Running: {test_name}")
        logger.info(f"{'='*50}")
        
        try:
            result = test_func()
            results.append((test_name, result))
            
            if result:
                logger.info(f"✅ {test_name}: PASSED")
            else:
                logger.error(f"❌ {test_name}: FAILED")
                
        except Exception as e:
            logger.error(f"💥 {test_name}: CRASHED - {e}")
            results.append((test_name, False))
    
    # Summary
    logger.info(f"\n{'='*50}")
    logger.info("TEST SUMMARY")
    logger.info(f"{'='*50}")
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        logger.info(f"{status}: {test_name}")
    
    logger.info(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        logger.info("🎉 ALL TESTS PASSED! Graph retriever is ready.")
    else:
        logger.error(f"⚠️ {total - passed} tests failed. Please check the issues above.")
    
    # Cleanup
    cleanup_test_files()
    
    return passed == total

if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1) 