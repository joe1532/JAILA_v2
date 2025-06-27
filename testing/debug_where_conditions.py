#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Debug where conditions in Enhanced Graph search
"""

import sys
import os

# Add project root to path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

def debug_where_conditions():
    """Debug where conditions in Enhanced Graph search"""
    
    print("🔍 Debugging where conditions in Enhanced Graph search...")
    
    try:
        from core.retrieval.enhanced_graph_retriever_v2 import EnhancedGraphRetrieverV2
        
        retriever = EnhancedGraphRetrieverV2()
        
        query = "kildeskattelovens § 7, stk. 1"
        
        # Test law filter detection
        law_filter = retriever._detect_law_filter(query)
        print(f"📋 Detected law filter: '{law_filter}'")
        
        # Test entity detection  
        target_entities = retriever._detect_target_entities(query)
        print(f"🎯 Detected entities: {target_entities}")
        
        # Now let's manually build and test the where conditions
        import weaviate
        client = weaviate.Client("http://localhost:8080")
        
        print(f"\n🔍 Testing Enhanced Graph search with law filter...")
        
        # Build the query like Enhanced Graph Retriever does
        query_builder = client.query.get("EnhancedGraphDocument", [
            "chunk_id", "content", "law_name", "paragraph", "stykke", "nummer",
            "centrality_score", "is_central_node", "relation_types", 
            "outgoing_relations", "incoming_relations", "legal_context", "complexity"
        ])
        
        where_conditions = []
        
        # Add law filtering like Enhanced Graph Retriever does
        if law_filter:
            law_condition = {
                "path": ["law_name"],
                "operator": "Like",
                "valueText": f"*{law_filter}*"
            }
            where_conditions.append(law_condition)
            print(f"📋 Law condition: {law_condition}")
        
        # Add entity filtering
        if target_entities:
            entity_conditions = []
            for entity in target_entities:
                entity_conditions.append({
                    "path": ["paragraph"],
                    "operator": "Equal",
                    "valueText": entity.replace("§", "").strip()
                })
                if "§" in entity:
                    entity_conditions.append({
                        "path": ["paragraph"],
                        "operator": "Equal",
                        "valueText": entity
                    })
            
            if len(entity_conditions) == 1:
                where_conditions.append(entity_conditions[0])
            elif len(entity_conditions) > 1:
                where_conditions.append({
                    "operator": "Or",
                    "operands": entity_conditions
                })
        
        print(f"🎯 All where conditions: {where_conditions}")
        
        # Apply where conditions
        if where_conditions:
            if len(where_conditions) == 1:
                query_builder = query_builder.with_where(where_conditions[0])
            else:
                query_builder = query_builder.with_where({
                    "operator": "And",
                    "operands": where_conditions
                })
        
        # Execute the filtered query
        result = query_builder.with_limit(5).do()
        
        docs = result.get('data', {}).get('Get', {}).get('EnhancedGraphDocument', [])
        
        print(f"\n📊 Results with law filter applied: {len(docs)}")
        
        for i, doc in enumerate(docs, 1):
            chunk_id = doc.get('chunk_id', 'N/A')
            law_name = doc.get('law_name', 'N/A')
            paragraph = doc.get('paragraph', 'N/A')
            content = doc.get('content', '')[:100]
            
            print(f"{i}. {chunk_id}: law='{law_name}', para='{paragraph}', content='{content}...'")
            
            # Check if this should be filtered out
            if law_filter and law_filter not in law_name:
                print(f"   ❌ THIS SHOULD BE FILTERED OUT! (law_name '{law_name}' doesn't contain '{law_filter}')")
            else:
                print(f"   ✅ Correctly included (matches law filter)")
        
        # Test without law filter for comparison
        print(f"\n🔍 Testing same query WITHOUT law filter for comparison...")
        
        query_builder_no_filter = client.query.get("EnhancedGraphDocument", [
            "chunk_id", "content", "law_name", "paragraph"
        ])
        
        # Only entity filtering
        if target_entities:
            entity_conditions = []
            for entity in target_entities:
                entity_conditions.append({
                    "path": ["paragraph"],
                    "operator": "Equal",
                    "valueText": entity.replace("§", "").strip()
                })
            
            if entity_conditions:
                query_builder_no_filter = query_builder_no_filter.with_where({
                    "operator": "Or",
                    "operands": entity_conditions
                })
        
        result_no_filter = query_builder_no_filter.with_limit(10).do()
        docs_no_filter = result_no_filter.get('data', {}).get('Get', {}).get('EnhancedGraphDocument', [])
        
        print(f"📊 Results WITHOUT law filter: {len(docs_no_filter)}")
        
        for i, doc in enumerate(docs_no_filter, 1):
            chunk_id = doc.get('chunk_id', 'N/A')
            law_name = doc.get('law_name', 'N/A')
            paragraph = doc.get('paragraph', 'N/A')
            
            print(f"{i}. {chunk_id}: law='{law_name}', para='{paragraph}'")
        
    except Exception as e:
        print(f"❌ Debug failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    debug_where_conditions() 