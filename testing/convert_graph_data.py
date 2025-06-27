#!/usr/bin/env python3
"""
Konverter uploaded graf data til LegalGraph format
"""

import pickle
from core.graph.legal_graph import LegalGraph
from core.graph.graph_interface import GraphNode, GraphEdge, RelationType

def convert_raw_graph_data():
    print("="*60)
    print("KONVERTERING AF RAW GRAF DATA")
    print("="*60)
    
    # Load raw data
    raw_file = "data/graphs/ligningsloven_v1.pkl"
    output_file = "data/graphs/ligningsloven_converted.pkl"
    
    try:
        print(f"\n1. LOADING RAW DATA: {raw_file}")
        with open(raw_file, 'rb') as f:
            raw_data = pickle.load(f)
        
        print(f"   Type: {type(raw_data)}")
        print(f"   Keys: {list(raw_data.keys())}")
        
        # Extract components
        networkx_graph = raw_data['graph']
        embeddings = raw_data['node_embeddings']
        schema = raw_data['schema']
        supported_laws = raw_data['supported_laws']
        
        print(f"   NetworkX nodes: {networkx_graph.number_of_nodes()}")
        print(f"   NetworkX edges: {networkx_graph.number_of_edges()}")
        print(f"   Embeddings: {len(embeddings)}")
        print(f"   Supported laws: {supported_laws}")
        
        # Create new LegalGraph
        print(f"\n2. CREATING LEGAL GRAPH...")
        legal_graph = LegalGraph("ligningsloven_converted")
        
        # Add law sources
        for law in supported_laws:
            legal_graph.add_law_source(law)
        
        # Convert nodes
        print(f"\n3. CONVERTING NODES...")
        nodes_converted = 0
        for node_id in networkx_graph.nodes():
            node_data = networkx_graph.nodes[node_id]
            
            # Create GraphNode
            graph_node = GraphNode(
                id=node_id,
                content=node_data.get('content', ''),
                paragraph=node_data.get('paragraph', ''),
                section=node_data.get('section'),
                number=node_data.get('number'),
                law_source=node_data.get('law_source', 'ligningsloven'),
                metadata=node_data.get('metadata', {})
            )
            
            # Add embedding if available
            if node_id in embeddings:
                graph_node.metadata['embedding'] = embeddings[node_id]
            
            # Add to legal graph
            legal_graph.add_node(graph_node)
            nodes_converted += 1
            
            if nodes_converted <= 3:  # Show first few
                print(f"   {node_id}: {graph_node.content[:50]}...")
        
        print(f"   ✅ Converted {nodes_converted} nodes")
        
        # Convert edges
        print(f"\n4. CONVERTING EDGES...")
        edges_converted = 0
        for from_node, to_node, edge_data in networkx_graph.edges(data=True):
            
            # Determine relation type
            relation_type_str = edge_data.get('relation_type', 'REFERENCE')
            try:
                relation_type = RelationType(relation_type_str)
            except ValueError:
                relation_type = RelationType.REFERENCE
            
            # Create GraphEdge
            graph_edge = GraphEdge(
                from_node=from_node,
                to_node=to_node,
                relation_type=relation_type,
                strength=edge_data.get('strength', 1.0),
                description=edge_data.get('description', '')
            )
            
            # Add to legal graph
            legal_graph.add_edge(graph_edge)
            edges_converted += 1
            
            if edges_converted <= 3:  # Show first few
                print(f"   {from_node} --[{relation_type.value}]--> {to_node}")
        
        print(f"   ✅ Converted {edges_converted} edges")
        
        # Save converted graph
        print(f"\n5. SAVING CONVERTED GRAPH: {output_file}")
        with open(output_file, 'wb') as f:
            pickle.dump(legal_graph, f)
        
        print(f"   ✅ Saved successfully")
        
        # Test the converted graph
        print(f"\n6. TESTING CONVERTED GRAPH...")
        
        # Test basic methods
        nodes = list(legal_graph.graph.nodes())
        print(f"   Nodes accessible: {len(nodes)}")
        
        if nodes:
            first_node_id = nodes[0]
            node = legal_graph.get_node(first_node_id)
            print(f"   get_node works: {node is not None}")
            
            neighbors = legal_graph.get_neighbors(first_node_id)
            print(f"   get_neighbors works: {len(neighbors)} neighbors")
        
        # Test with GraphRetriever
        print(f"\n7. TESTING GRAPH RETRIEVER...")
        try:
            from core.graph.graph_retriever import GraphRetriever
            retriever = GraphRetriever(legal_graph)
            
            # Test semantic search
            result = retriever.retrieve_semantic(
                query="ligningsloven",
                top_k=2
            )
            print(f"   ✅ Semantic search: {len(result.nodes)} nodes found")
            
            for node in result.nodes:
                print(f"      - {node.id}: {node.content[:50]}...")
        
        except Exception as e:
            print(f"   ❌ GraphRetriever test failed: {e}")
            import traceback
            traceback.print_exc()
        
        print(f"\n" + "="*60)
        print("KONVERTERING SUCCESFULD!")
        print(f"Original fil: {raw_file}")
        print(f"Konverteret fil: {output_file}")
        print("="*60)
        
        return output_file
        
    except Exception as e:
        print(f"❌ Konvertering fejlede: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    convert_raw_graph_data()