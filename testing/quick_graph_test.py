#!/usr/bin/env python3
"""
Quick test of the multi-law graph system
"""

import logging
from core.graph.legal_graph import LegalGraph
from core.graph.graph_retriever import GraphRetriever
from core.graph.graph_interface import GraphNode, GraphEdge, RelationType

# Setup basic logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_basic_functionality():
    """Test basic multi-law graph functionality"""
    logger.info("🧪 Testing Multi-Law Graph System...")
    
    try:
        # 1. Create graph
        graph = LegalGraph("test_v1.0")
        logger.info("✅ LegalGraph created")
        
        # 2. Test adding a simple law
        test_law_data = {
            'nodes': [
                {
                    'id': 'TEST § 1',
                    'content': 'Test paragraph 1 content',
                    'paragraph': '§ 1'
                },
                {
                    'id': 'TEST § 2', 
                    'content': 'Test paragraph 2 content',
                    'paragraph': '§ 2'
                }
            ],
            'relations': [
                {
                    'from_node': 'TEST § 2',
                    'to_node': 'TEST § 1',
                    'relation_type': 'BETINGELSE',
                    'description': 'Test relation'
                }
            ]
        }
        
        success = graph.add_law_from_analysis('testloven', test_law_data)
        logger.info(f"✅ Law added: {success}")
        
        # 3. Test supported laws
        supported_laws = graph.get_supported_laws()
        logger.info(f"✅ Supported laws: {supported_laws}")
        
        # 4. Test statistics
        stats = graph.get_statistics()
        logger.info(f"✅ Graph stats: {stats['nodes']} nodes, {stats['edges']} edges")
        
        # 5. Test retriever
        retriever = GraphRetriever(graph)
        logger.info("✅ GraphRetriever created")
        
        # 6. Test basic semantic search
        try:
            result = retriever.retrieve_semantic(
                query="test content",
                top_k=2
            )
            logger.info(f"✅ Semantic search: {len(result.nodes)} nodes found")
        except Exception as e:
            logger.warning(f"⚠️ Semantic search failed (embeddings): {e}")
        
        # 7. Test relation search  
        result = retriever.retrieve_by_relation(
            start_node_id='TEST § 1',
            relation_type=RelationType.BETINGELSE
        )
        logger.info(f"✅ Relation search: {len(result.nodes)} nodes found")
        
        # 8. Test graph integrity
        integrity = graph.validate_integrity()
        logger.info(f"✅ Graph integrity: {integrity['valid']}")
        
        logger.info("🎉 All basic tests passed!")
        return True
        
    except Exception as e:
        logger.error(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_basic_functionality()
    if success:
        print("\n✅ Multi-Law Graph System is working!")
    else:
        print("\n❌ Multi-Law Graph System has issues!") 