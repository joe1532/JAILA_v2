#!/usr/bin/env python3
"""
AI-Enhanced Query Function for JAILA RAG main.py
PHASE 2: Full Auto Integration
"""

import time

def should_use_ai_enhanced(query: str) -> bool:
    """
    Detect if a query should use AI-Enhanced Graph Relations based on cross-law patterns
    
    AI-Enhanced is best for:
    - Cross-law relations (§ 33A ↔ kildeskatteloven)
    - International tax coordination
    - Complex legal coordination patterns
    """
    query_lower = query.lower()
    
    # Cross-law indicators (strong signal for AI-Enhanced)
    cross_law_patterns = [
        # Specific high-value cross-law terms
        'udlandslempelse', 'international', 'koordination', 'samspil',
        'grænsegænger', 'dobbeltbeskatning', 'treaty', 'overenskomst',
        
        # Specific paragraphs known to have cross-law relations
        '§ 33a', '§ 33 a', 'paragraf 33a', 'ligningslovens § 33',
        
        # Cross-law query patterns
        'mellem love', 'på tværs af love', 'koordineret med',
        'sammen med kildeskatteloven', 'kildeskattelov', 'kildeskat'
    ]
    
    # Check for cross-law patterns
    for pattern in cross_law_patterns:
        if pattern in query_lower:
            return True
    
    # Multiple law references (indicates cross-law query)
    law_names = ['ligningsloven', 'kildeskatteloven', 'statsskatteloven']
    law_count = sum(1 for law in law_names if law in query_lower)
    if law_count > 1:
        return True
    
    # Complex coordination terms + any law reference
    coordination_terms = ['koordination', 'samspil', 'forbindelse', 'relation']
    has_coordination = any(term in query_lower for term in coordination_terms)
    has_law_ref = any(law in query_lower for law in law_names)
    
    if has_coordination and has_law_ref:
        return True
    
    return False

def perform_ai_enhanced_query(query: str):
    """Perform query using AI-Enhanced Graph Relations system"""
    print(f"\n🤖 AI-ENHANCED QUERY: {query}")
    print("=" * 50)
    
    try:
        # Initialize AI-Enhanced system on-demand
        import weaviate
        from core.retrieval.ai_enhanced_graph_relations_retriever import AIEnhancedGraphRelationsRetriever
        
        start_time = time.time()
        
        # Connect and search
        client = weaviate.Client("http://localhost:8080")
        ai_retriever = AIEnhancedGraphRelationsRetriever(client, verbose=True)
        
        print(f"🔍 Searching with AI-Enhanced Graph Relations...")
        results, metadata = ai_retriever.search(query, limit=5)
        
        search_time = time.time() - start_time
        
        # Display metadata
        print(f"\n📊 AI-ENHANCED RESULTS:")
        print(f"   Architecture: {metadata.get('architecture', 'unknown')}")
        print(f"   Search time: {search_time:.3f}s")
        print(f"   Results: {len(results)}")
        print(f"   Static relations: {metadata.get('static_relations_found', 0)}")
        print(f"   AI relations: {metadata.get('ai_relations_found', 0)}")
        print(f"   AI confidence: {metadata.get('ai_confidence_score', 0.0):.2f}")
        
        # Show query enrichment
        original_query = metadata.get('original_query', query)
        enriched_query = metadata.get('enriched_query', query)
        
        if enriched_query != original_query:
            print(f"\n💡 QUERY ENRICHMENT:")
            print(f"   Original: {original_query}")
            print(f"   Enriched: {enriched_query}")
            
            enrichment_terms = metadata.get('combined_enrichment_terms', [])
            if enrichment_terms:
                print(f"   Terms added: {', '.join(enrichment_terms[:5])}")
        
        # Display AI patterns if any
        ai_patterns = metadata.get('ai_patterns', [])
        if ai_patterns:
            print(f"\n🔗 AI PATTERNS DETECTED:")
            for pattern in ai_patterns[:3]:
                print(f"   • {pattern}")
        
        # Display results with robust error handling
        if results:
            print(f"\n📚 CONTENT RESULTS:")
            for i, result in enumerate(results, 1):
                try:
                    # Safe score handling
                    score = getattr(result, 'score', 0.0)
                    print(f"\n📄 RESULT {i} (Score: {score:.3f}):")
                    
                    # Safe title handling
                    title = getattr(result, 'title', None) or 'No title'
                    print(f"   Title: {title}")
                    
                    # Robust content handling - try multiple possible attributes
                    content = None
                    for attr in ['text', 'content', 'chunk_text', 'text_content']:
                        content = getattr(result, attr, None)
                        if content:
                            break
                    
                    if not content:
                        print(f"   Content: No content available")
                    elif len(str(content)) > 200:
                        print(f"   Content: {str(content)[:200]}...")
                    else:
                        print(f"   Content: {content}")
                    
                    # Safe source handling
                    source = getattr(result, 'source', 'Unknown source')
                    print(f"   Source: {source}")
                    
                except Exception as display_error:
                    print(f"   ❌ Error displaying result {i}: {display_error}")
                    # Fallback: try to display raw result
                    print(f"   Raw result type: {type(result)}")
                    if hasattr(result, '__dict__'):
                        attrs = [k for k in result.__dict__.keys() if not k.startswith('_')]
                        print(f"   Available attributes: {attrs}")
        else:
            print(f"\n⚠️ No content results found")
            print(f"💡 Try a different query or check if the content exists in the database")
        
        # Show discovery stats
        discovery_stats = ai_retriever.get_ai_discovery_stats()
        print(f"\n🧠 AI DISCOVERY STATUS:")
        print(f"   Relation groups: {discovery_stats['ai_relation_groups']}")
        print(f"   Total AI relations: {discovery_stats['total_ai_relations']}")
        print(f"   Discovery triggers: {discovery_stats['usage_stats']['discovery_triggers']}")
        
    except Exception as e:
        print(f"❌ AI-Enhanced query failed: {e}")
        print(f"💡 Make sure Weaviate is running and the AI-Enhanced system is properly configured")
        import traceback
        traceback.print_exc() 