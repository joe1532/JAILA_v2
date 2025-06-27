#!/usr/bin/env python3
"""
JAILA RAG - Hybrid System Functions
Funktioner til hybrid three-tier system integration
"""

import time

def perform_hybrid_query(hybrid_router, hybrid_manager, query: str):
    """Perform query using hybrid three-tier system"""
    print(f"\n🔥 HYBRID QUERY: {query}")
    print("=" * 50)
    
    try:
        # Analyze query and route to optimal tier
        routing_decision = hybrid_router.route_query(query)
        
        print(f"🧠 Smart Router Analysis:")
        print(f"   Primary Tier: {routing_decision['primary_tier'].upper()}")
        print(f"   Confidence: {routing_decision['confidence']:.2f}")
        print(f"   Estimated Time: {routing_decision['estimated_response_time']}")
        print(f"   Complexity: {routing_decision['query_complexity']}")
        print(f"   Reasoning: {routing_decision['reasoning']}")
        
        # Execute query with performance measurement
        start_time = time.time()
        
        primary_tier = routing_decision['primary_tier']
        
        if primary_tier == "current":
            # Use performance-optimized Current tier
            result = execute_current_tier_query(hybrid_manager.client, query)
        elif primary_tier == "graph":
            # Use Graph tier for relationship queries
            result = execute_graph_tier_query(hybrid_manager.client, query)
        else:
            # Use Complete tier (fallback)
            result = execute_complete_tier_query(hybrid_manager.client, query)
        
        execution_time = (time.time() - start_time) * 1000
        
        print(f"\n⚡ PERFORMANCE:")
        print(f"   Execution Time: {execution_time:.1f}ms")
        print(f"   Target Time: {routing_decision['estimated_response_time']}")
        
        # Show results
        if result and result.get('results'):
            print(f"\n📊 RESULTS: {len(result['results'])} documents found")
            for i, doc in enumerate(result['results'][:3], 1):
                print(f"\n{i}. {doc.get('title', 'Untitled')}")
                if doc.get('topic'):
                    print(f"   Topic: {doc['topic']}")
                if doc.get('text'):
                    text_preview = doc['text'][:200] + "..." if len(doc['text']) > 200 else doc['text']
                    print(f"   Text: {text_preview}")
        else:
            print("\n📊 RESULTS: No documents found")
        
        # Performance analysis
        actual_vs_estimated = execution_time / float(routing_decision['estimated_response_time'].replace('ms', ''))
        if actual_vs_estimated <= 1.2:
            print(f"✅ Performance target met ({actual_vs_estimated:.1f}x estimated time)")
        else:
            print(f"⚠️  Performance target missed ({actual_vs_estimated:.1f}x estimated time)")
        
    except Exception as e:
        print(f"❌ Hybrid query error: {e}")
        import traceback
        traceback.print_exc()

def perform_tier_performance_test(hybrid_manager):
    """Test performance across all three tiers"""
    print(f"\n⚡ TIER PERFORMANCE TEST")
    print("=" * 40)
    
    test_queries = [
        "ligningslovens § 16",
        "statsskattelovens § 4", 
        "aktieavancebeskatning",
        "skattepligt"
    ]
    
    tier_configs = {
        "Current (Ligningsloven)": {
            "class": "LigningslovenCurrent",
            "properties": ["chunk_id", "topic", "title"]
        },
        "Current (Statsskatteloven)": {
            "class": "StatsskattelovenCurrent", 
            "properties": ["chunk_id", "topic", "title"]
        },
        "Complete": {
            "class": "LegalDocument",
            "properties": ["chunk_id", "topic", "title"]
        },
        "Graph": {
            "class": "LigningslovenGraphDocument",
            "properties": ["chunk_id", "title"]
        }
    }
    
    print("Testing queries across all tiers...\n")
    
    results = {}
    
    for query in test_queries:
        print(f"🔍 Testing: '{query}'")
        query_results = {}
        
        for tier_name, config in tier_configs.items():
            try:
                start_time = time.time()
                
                result = hybrid_manager.client.query.get(
                    config["class"],
                    config["properties"] 
                ).with_near_text({
                    "concepts": [query]
                }).with_limit(5).do()
                
                elapsed = (time.time() - start_time) * 1000
                docs = result.get('data', {}).get('Get', {}).get(config["class"], [])
                
                query_results[tier_name] = {
                    "time": elapsed,
                    "results": len(docs),
                    "success": True
                }
                
                print(f"   {tier_name}: {elapsed:.1f}ms ({len(docs)} results)")
                
            except Exception as e:
                query_results[tier_name] = {
                    "time": 0,
                    "results": 0,
                    "success": False,
                    "error": str(e)
                }
                print(f"   {tier_name}: ❌ Error")
        
        results[query] = query_results
        print()
    
    # Summary
    print("📊 PERFORMANCE SUMMARY:")
    print("-" * 30)
    
    tier_averages = {}
    for tier_name in tier_configs.keys():
        times = []
        for query_results in results.values():
            if tier_name in query_results and query_results[tier_name]["success"]:
                times.append(query_results[tier_name]["time"])
        
        if times:
            avg_time = sum(times) / len(times)
            tier_averages[tier_name] = avg_time
            print(f"{tier_name}: {avg_time:.1f}ms average")
    
    # Find fastest tier
    if tier_averages:
        fastest_tier = min(tier_averages.items(), key=lambda x: x[1])
        print(f"\n🏆 Fastest tier: {fastest_tier[0]} ({fastest_tier[1]:.1f}ms)")
        
        # Calculate speedup
        complete_time = tier_averages.get("Complete", 0)
        if complete_time > 0:
            for tier_name, avg_time in tier_averages.items():
                if tier_name != "Complete" and avg_time > 0:
                    speedup = complete_time / avg_time
                    print(f"   {tier_name} vs Complete: {speedup:.1f}x faster")

def execute_current_tier_query(client, query: str):
    """Execute query on Current tier (performance-optimized)"""
    
    # Determine which Current tier to use based on query content
    query_lower = query.lower()
    
    if any(word in query_lower for word in ["ligningsloven", "lignings", "§ 1", "§ 16", "§ 33"]):
        tier_class = "LigningslovenCurrent"
    elif any(word in query_lower for word in ["statsskatteloven", "statskat", "skattepligt"]):
        tier_class = "StatsskattelovenCurrent"
    else:
        # Default to Ligningsloven (largest dataset)
        tier_class = "LigningslovenCurrent"
    
    try:
        result = client.query.get(
            tier_class,
            ["chunk_id", "text", "topic", "title", "paragraph", "stk"]
        ).with_near_text({
            "concepts": [query]
        }).with_limit(5).do()
        
        docs = result.get('data', {}).get('Get', {}).get(tier_class, [])
        
        return {
            "tier": "current",
            "tier_class": tier_class,
            "results": docs,
            "count": len(docs)
        }
        
    except Exception as e:
        print(f"Current tier query error: {e}")
        return {"tier": "current", "results": [], "count": 0, "error": str(e)}

def execute_complete_tier_query(client, query: str):
    """Execute query on Complete tier (full temporal support)"""
    
    try:
        result = client.query.get(
            "LegalDocument",
            ["chunk_id", "text", "topic", "title", "paragraph", "stk", "date"]
        ).with_near_text({
            "concepts": [query]
        }).with_limit(5).do()
        
        docs = result.get('data', {}).get('Get', {}).get("LegalDocument", [])
        
        return {
            "tier": "complete", 
            "tier_class": "LegalDocument",
            "results": docs,
            "count": len(docs)
        }
        
    except Exception as e:
        print(f"Complete tier query error: {e}")
        return {"tier": "complete", "results": [], "count": 0, "error": str(e)}

def execute_graph_tier_query(client, query: str):
    """Execute query on Graph tier (relationship-focused)"""
    
    # Determine which Graph tier to use
    query_lower = query.lower()
    
    if any(word in query_lower for word in ["ligningsloven", "lignings"]):
        tier_class = "LigningslovenGraphDocument"
    elif any(word in query_lower for word in ["kildeskatteloven", "kildeskat"]):
        tier_class = "KildeskattelovenGraphDocument"
    else:
        # Default to enhanced graph
        tier_class = "EnhancedGraphDocument"
    
    try:
        result = client.query.get(
            tier_class,
            ["chunk_id", "title", "topic", "text"]
        ).with_near_text({
            "concepts": [query]
        }).with_limit(5).do()
        
        docs = result.get('data', {}).get('Get', {}).get(tier_class, [])
        
        return {
            "tier": "graph",
            "tier_class": tier_class, 
            "results": docs,
            "count": len(docs)
        }
        
    except Exception as e:
        print(f"Graph tier query error: {e}")
        return {"tier": "graph", "results": [], "count": 0, "error": str(e)} 