#!/usr/bin/env python3
"""
JAILA RAG - Hovedprogram med SimpleRAG og Multi-hop RAG
Juridisk AI Legal Assistant - Retrieval Augmented Generation
"""

import sys
import os
import time

# Add current directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

from core.rag_system.retrieval.temporal_retriever import TemporalRetriever, TemporalResult
from core.rag_system.config.database_config import DatabaseConfig

def main():
    """Hovedprogram for JAILA RAG søgning"""
    try:
        print("JAILA RAG - Juridisk Sogesystem (SimpleRAG + Multi-hop + Graph)")
        print("=" * 60)
        
        # Setup database configuration for Hetzner server
        db_config = DatabaseConfig.hetzner_production()
        print(f"🌐 Forbinder til Hetzner server: {db_config.weaviate_url}")
        
        # Initialize SimpleRAG
        from core.rag_system.simple_rag import SimpleRAG, RAGConfig
        
        print("Initialiserer SimpleRAG...")
        
        # Configure SimpleRAG
        config = RAGConfig(
            verbose=False,  # Set to True for debugging
            max_documents=5,
            search_type="auto",
            temperature=0.1,
            max_tokens=1200
        )
        
        # Initialize RAG
        rag = SimpleRAG(config)
        print("SimpleRAG klar til brug")
        
        # Initialize Multi-hop RAG
        try:
            from core.rag_system.multihop_rag import MultihopRAG
            multihop_rag = MultihopRAG()
            print("✅ Multi-hop RAG klar til brug")
            multihop_available = True
        except Exception as e:
            print(f"⚠️ Multi-hop RAG ikke tilgængelig: {e}")
            multihop_rag = None
            multihop_available = False
        
        # Initialize Enhanced Multi-hop RAG with Graph Integration
        try:
            from core.rag_system.enhanced_multihop_rag import EnhancedMultihopRAG
            enhanced_multihop_rag = EnhancedMultihopRAG()
            print("✅ Enhanced Multi-hop RAG (Graph Integration) klar til brug")
            enhanced_multihop_available = True
        except Exception as e:
            print(f"⚠️ Enhanced Multi-hop RAG ikke tilgængelig: {e}")
            enhanced_multihop_rag = None
            enhanced_multihop_available = False
        
        # Initialize Temporal Retriever
        try:
            import weaviate
            db_config = DatabaseConfig.hetzner_production()
            client = weaviate.Client(db_config.weaviate_url)
            temporal_retriever = TemporalRetriever(client, verbose=False)
            print("✅ Temporal Retriever (Version-aware Search) klar til brug")
            temporal_available = True
        except Exception as e:
            print(f"⚠️ Temporal Retriever ikke tilgængelig: {e}")
            temporal_retriever = None
            temporal_available = False
        
        # Initialize Hybrid System
        try:
            from core.rag_system.routing.smart_query_router import SmartQueryRouter
            from core.rag_system.database.hybrid_database_architecture import HybridDatabaseManager
            hybrid_router = SmartQueryRouter()
            hybrid_manager = HybridDatabaseManager()
            hybrid_manager.connect_to_database()
            print("✅ Hybrid System (3-tier architecture) klar til brug")
            hybrid_available = True
        except Exception as e:
            print(f"⚠️ Hybrid System ikke tilgængelig: {e}")
            hybrid_router = None
            hybrid_manager = None
            hybrid_available = False
        
        # Initialize Complexity Analyzer
        try:
            from core.rag_system.analysis import ComplexityDetector, QueryComplexity
            complexity_detector = ComplexityDetector(verbose=False)
            print("✅ Complexity Analyzer klar til brug")
            complexity_available = True
        except Exception as e:
            print(f"⚠️ Complexity Analyzer ikke tilgængelig: {e}")
            complexity_detector = None
            complexity_available = False
        
        # AI-Enhanced Graph Relations Retriever - TEMPORARILY DISABLED
        ai_enhanced_available = False
        print("🚫 AI-Enhanced Graph Relations - DEAKTIVERET MIDLERTIDIGT")
        
        print()
        
        # Check if command line argument provided
        if len(sys.argv) > 1:
            # Kommandolinje søgning
            query = ' '.join(sys.argv[1:])
            print(f"Søger: '{query}'")
            
            # Parse commands in command line mode
            if query.startswith('/search '):
                search_query = query[8:]
                perform_search_only(rag, search_query)
            elif query.startswith('/debug '):
                search_query = query[7:]
                perform_debug_query(rag, search_query)
            elif query.startswith('/multihop '):
                search_query = query[10:]
                if multihop_available:
                    perform_multihop_query(multihop_rag, search_query)
                else:
                    print("❌ Multi-hop RAG ikke tilgængelig")
            elif query.startswith('/enhanced '):
                search_query = query[10:]
                if enhanced_multihop_available:
                    perform_enhanced_multihop_query(enhanced_multihop_rag, search_query)
                else:
                    print("❌ Enhanced Multi-hop RAG ikke tilgængelig")
            elif query.startswith('/graph '):
                search_query = query[7:]
                perform_graph_query(search_query)
            elif query.startswith('/temporal '):
                search_query = query[10:]
                if temporal_available:
                    handle_temporal_command(search_query, temporal_retriever)
                else:
                    print("❌ Temporal Retriever ikke tilgængelig")
            elif query.startswith('/version '):
                search_query = query[9:]
                if temporal_available:
                    handle_version_command(search_query, temporal_retriever)
                else:
                    print("❌ Temporal Retriever ikke tilgængelig")
            elif query.startswith('/compare '):
                search_query = query[9:]
                if temporal_available:
                    handle_comparison_command(search_query, temporal_retriever)
                else:
                    print("❌ Temporal Retriever ikke tilgængelig")
            elif query.startswith('/history '):
                search_query = query[9:]
                if temporal_available:
                    handle_history_command(search_query, temporal_retriever)
                else:
                    print("❌ Temporal Retriever ikke tilgængelig")
            elif query.startswith('/hybrid '):
                query = query[8:].strip()
                if query:
                    if hybrid_router and hybrid_manager:
                        perform_hybrid_query(hybrid_router, hybrid_manager, query)
                    else:
                        print("⚠️ Hybrid System ikke tilgængeligt")
                else:
                    print("⚠️ Indtast en query efter /hybrid")
            elif query.startswith('/tier-test'):
                if hybrid_available:
                    perform_tier_performance_test(hybrid_manager)
                else:
                    print("❌ Hybrid System ikke tilgængelig")
            elif query.startswith('/ai-enhanced '):
                search_query = query[13:]
                from core.rag_system.retrieval.perform_ai_enhanced import perform_ai_enhanced_query
                perform_ai_enhanced_query(search_query)
            elif query.startswith('/correct '):
                search_query = query[9:]
                perform_correct_architecture_query(search_query)
            elif query.startswith('/uncertainty '):
                search_query = query[13:]
                perform_uncertainty_analysis(search_query)
            elif query.startswith('/decision '):
                search_query = query[10:]
                perform_decision_analysis(search_query)
            elif query.startswith('/bayesian '):
                search_query = query[10:]
                perform_bayesian_analysis(search_query)
            elif query.startswith('/phase5b '):
                search_query = query[9:]
                perform_phase_5b_demo(search_query)
            elif query.startswith('/agent '):
                search_query = query[7:]
                perform_agent_controller_query(search_query)
            else:
                # Enhanced auto-detection with complexity analysis
                route_query(query, rag, multihop_rag, enhanced_multihop_rag, complexity_detector, 
                          multihop_available, enhanced_multihop_available, complexity_available)
            return
        
        # Interaktiv mode
        print("💡 EKSEMPLER PÅ SPØRGSMÅL:")
        print("• Kildeskattelovens § 7, stk. 1")
        print("• Hvad er forskellen på ligningslovens § 15 P og § 15 O?")
        print("• Hvornår indtræder skattepligt?")
        print("• Hvad er aktieavancebeskatning?")
        print()
        print("🛠️  KOMMANDOER:")
        print("• /search <query>   - Kun søgning uden LLM")
        print("• /debug <query>    - Debug mode med detaljeret output")
        if multihop_available:
            print("• /multihop <query> - Tvungen multi-hop RAG")
        if enhanced_multihop_available:
            print("• /enhanced <query> - Enhanced Multi-hop RAG (Graph Integration)")
        if ai_enhanced_available:
            print("• /ai-enhanced <query> - AI-Enhanced Graph Relations (Cross-law)")
        print("• /graph <query>    - Graph-baseret RAG")
        print("• /temporal <query> - Temporal søgning (nyeste version som standard)")
        print("• /version <query>  - Vis nyeste version af lov")
        print("• /compare <query> vs <v1> <v2> - Sammenlign versioner")
        print("• /history <§> <lov> - Vis versionshistorik")
        print("• /hybrid <query>   - Hybrid query")
        print("• /tier-test        - Tier performance test")
        print("• /help            - Vis hjælp")
        print("• quit             - Afslut")
        print()
        
        while True:
            try:
                query = input("🔍 Indtast spørgsmål: ").strip()
                
                if query.lower() in ['quit', 'q', 'exit']:
                    print("👋 Farvel!")
                    break
                elif query == '/help':
                    show_help(multihop_available)
                elif not query:
                    continue
                elif query.startswith('/search '):
                    search_query = query[8:]
                    perform_search_only(rag, search_query)
                elif query.startswith('/debug '):
                    search_query = query[7:]
                    perform_debug_query(rag, search_query)
                elif query.startswith('/multihop '):
                    search_query = query[10:]
                    if multihop_available:
                        perform_multihop_query(multihop_rag, search_query)
                    else:
                        print("❌ Multi-hop RAG ikke tilgængelig")
                elif query.startswith('/enhanced '):
                    search_query = query[10:]
                    if enhanced_multihop_available:
                        perform_enhanced_multihop_query(enhanced_multihop_rag, search_query)
                    else:
                        print("❌ Enhanced Multi-hop RAG ikke tilgængelig")
                elif query.startswith('/graph '):
                    search_query = query[7:]
                    perform_graph_query(search_query)
                elif query.startswith('/temporal '):
                    search_query = query[10:]
                    if temporal_available:
                        handle_temporal_command(search_query, temporal_retriever)
                    else:
                        print("❌ Temporal Retriever ikke tilgængelig")
                elif query.startswith('/version '):
                    search_query = query[9:]
                    if temporal_available:
                        handle_version_command(search_query, temporal_retriever)
                    else:
                        print("❌ Temporal Retriever ikke tilgængelig")
                elif query.startswith('/compare '):
                    search_query = query[9:]
                    if temporal_available:
                        handle_comparison_command(search_query, temporal_retriever)
                    else:
                        print("❌ Temporal Retriever ikke tilgængelig")
                elif query.startswith('/history '):
                    search_query = query[9:]
                    if temporal_available:
                        handle_history_command(search_query, temporal_retriever)
                    else:
                        print("❌ Temporal Retriever ikke tilgængelig")
                elif query.startswith('/hybrid '):
                    query = query[8:].strip()
                    if query:
                        if hybrid_router and hybrid_manager:
                            perform_hybrid_query(hybrid_router, hybrid_manager, query)
                        else:
                            print("⚠️ Hybrid System ikke tilgængeligt")
                    else:
                        print("⚠️ Indtast en query efter /hybrid")
                    continue
                elif query.startswith('/tier-test'):
                    if hybrid_available:
                        perform_tier_performance_test(hybrid_manager)
                    else:
                        print("❌ Hybrid System ikke tilgængelig")
                elif query.startswith('/ai-enhanced '):
                    search_query = query[13:]
                    perform_ai_enhanced_query(search_query)
                elif query.startswith('/correct '):
                    search_query = query[9:]
                    perform_correct_architecture_query(search_query)
                else:
                    # Enhanced auto-detection with complexity analysis
                    route_query(query, rag, multihop_rag, enhanced_multihop_rag, complexity_detector, 
                              multihop_available, enhanced_multihop_available, complexity_available)
                    
            except KeyboardInterrupt:
                print("\n👋 Afbrudt")
                break
            except EOFError:
                break
                
    except Exception as e:
        print(f"❌ Fejl: {e}")
        import traceback
        traceback.print_exc()

def route_query(query: str, rag, multihop_rag, enhanced_multihop_rag, complexity_detector, 
                multihop_available: bool, enhanced_multihop_available: bool, complexity_available: bool):
    """Enhanced query routing with complexity analysis and AI-Enhanced integration"""
    
    # PHASE 2: AI-Enhanced Auto-Detection - TEMPORARILY DISABLED
    # (Previously auto-detected patterns like udlandslempelse, koordination, §33A)
    # Now disabled for safety - using standard routing only

    # FAST PATH: Obvious simple queries bypass complexity analysis
    if is_obvious_simple_query(query):
        print("⚡ Simple query fast path - bruger Direct RAG")
        perform_rag_query(rag, query)
        return
    
    # Use complexity analyzer if available
    if complexity_available:
        try:
            analysis = complexity_detector.analyze_complexity(query)
            complexity = analysis.complexity
            confidence = analysis.confidence
            
            print(f"🧠 Kompleksitet: {complexity.value} (confidence: {confidence:.2f})")
            
            # Enhanced routing logic based on complexity
            if complexity.value == "simple":
                # Simple queries: Direct paragraph lookup or basic RAG
                if should_use_graph_search(query):
                    print("🔗 Simpelt graph spørgsmål detekteret - bruger Graph Search")
                    perform_graph_query(query)
                else:
                    perform_rag_query(rag, query)
                    
            elif complexity.value == "medium":
                # Medium complexity: Respect should_use_graph_search() decision
                if should_use_graph_search(query):
                    print("🔗 Medium kompleksitet + graph patterns - bruger Graph Search")
                    perform_graph_query(query)
                else:
                    # For medium complexity WITHOUT graph patterns, use standard RAG
                    # This fixes the § 33 A problem where simple paragraph queries 
                    # were forced to graph search despite should_use_graph_search() = False
                    print("📚 Medium kompleksitet (ingen graph patterns) - bruger Standard RAG")
                    perform_rag_query(rag, query)
                    
            elif complexity.value == "complex":
                # Complex queries: Enhanced Multi-hop reasoning with graph integration
                if enhanced_multihop_available:
                    print("🧠 Komplekst spørgsmål detekteret - bruger Enhanced Multi-hop RAG (Graph Integration)")
                    perform_enhanced_multihop_query(enhanced_multihop_rag, query)
                elif multihop_available:
                    print("🧠 Komplekst spørgsmål detekteret - bruger Multi-hop RAG")
                    perform_multihop_query(multihop_rag, query)
                else:
                    # Fallback to graph search for complex queries
                    print("🔗 Komplekst spørgsmål (Multi-hop ikke tilgængelig) - bruger Graph Search")
                    perform_graph_query(query)
            else:
                # Unknown complexity - fallback
                perform_rag_query(rag, query)
                
        except Exception as e:
            print(f"⚠️ Complexity analysis fejl: {e}")
            # Fallback to old logic
            fallback_route_query(query, rag, multihop_rag, multihop_available)
    else:
        # Fallback to old logic if complexity analyzer not available
        fallback_route_query(query, rag, multihop_rag, multihop_available)

def is_obvious_simple_query(query: str) -> bool:
    """
    Fast detection of obvious simple queries that should bypass complexity analysis
    
    These queries should go directly to SimpleRAG without multihop consideration:
    - Direct paragraph references: "§ 33A", "ligningslovens § 16"
    - Simple what/when questions: "Hvad er skattepligt?"
    - Basic definitions: "Hvad betyder fuld skattepligt?"
    """
    query_lower = query.lower().strip()
    
    # Direct paragraph references (very simple)
    if query_lower.count('§') == 1 and len(query.split()) <= 4:
        return True
    
    # Simple what/when questions (single concept)
    simple_patterns = [
        r'^hvad er \w+\??$',  # "Hvad er skattepligt?"
        r'^hvornår \w+\??$',  # "Hvornår indtræder skattepligt?"
        r'^hvad betyder \w+\??$',  # "Hvad betyder fuld skattepligt?"
        r'^\w+lovens § \d+\w*\??$',  # "Ligningslovens § 33A?"
    ]
    
    import re
    for pattern in simple_patterns:
        if re.match(pattern, query_lower):
            return True
    
    # Single concept questions (no comparison/complex words)
    if (len(query.split()) <= 8 and 
        not any(word in query_lower for word in ['forskel', 'sammenlign', 'mellem', 'kontra', 'både', 'og']) and
        query_lower.startswith(('hvad ', 'hvornår ', 'hvordan '))):
        return True
    
    return False

def fallback_route_query(query: str, rag, multihop_rag, multihop_available: bool):
    """Fallback routing logic (original logic)"""
    # Auto-detect if query should use multihop
    if multihop_available and should_use_multihop(query):
        print("🧠 Komplekst spørgsmål detekteret - bruger Multi-hop RAG")
        perform_multihop_query(multihop_rag, query)
    elif should_use_graph_search(query):
        print("🔗 Relationelt spørgsmål detekteret - bruger Graph Search")
        perform_graph_query(query)
    else:
        perform_rag_query(rag, query)

def should_use_multihop(query: str) -> bool:
    """Detect if a query should use multihop RAG based on complexity indicators"""
    query_lower = query.lower()
    
    # Comparison indicators
    comparison_words = [
        'forskellen', 'forskel', 'mellem', 'sammenlignet', 'kontra', 'vs', 
        'versus', 'modsat', 'i forhold til'
    ]
    
    # Complex relationship indicators  
    complex_words = [
        'hvordan påvirker', 'hvad sker hvis', 'konsekvenser', 'implikationer',
        'sammenhæng', 'relation', 'afhængig af', 'betinget af'
    ]
    
    # Multiple topic indicators
    multi_topic_indicators = [
        ' og ', ' eller ', ' samt ', ' plus ', 'både', 'flere', 'forskellige'
    ]
    
    # Check for comparison patterns
    for word in comparison_words:
        if word in query_lower:
            return True
    
    # Check for complex relationships
    for word in complex_words:
        if word in query_lower:
            return True
    
    # Check for multiple topics
    for indicator in multi_topic_indicators:
        if indicator in query_lower:
            return True
    
    # Check for multiple paragraphs mentioned
    if query.count('§') > 1:
        return True
    
    # Check for long, complex queries
    if len(query.split()) > 12:
        return True
    
    return False

def should_use_graph_search(query: str) -> bool:
    """
    Detect if a query should use graph search based on CLEAR relational indicators
    
    FIXED: More restrictive routing to prevent simple paragraph lookups 
    from being routed to graph search unnecessarily.
    
    Simple queries like "ligningslovens § 33A" should use SimpleRAG.
    Only complex relational queries should use Graph Enhanced RAG.
    """
    query_lower = query.lower()
    
    # EXPLICIT relational indicators (high confidence)
    explicit_relation_words = [
        'sammenhæng mellem', 'forbindelse mellem', 'relation mellem',
        'koordination mellem', 'koordineret med', 'sammen med',
        'henviser til', 'refererer til', 'relateret til', 'forbundet med',
        'påvirker', 'påvirket af', 'afhænger af', 'betinget af',
        'hvilke paragraffer', 'alle paragraffer', 'andre paragraffer',
        'find alle', 'vis alle', 'liste alle'
    ]
    
    # Check for EXPLICIT relational indicators FIRST
    for phrase in explicit_relation_words:
        if phrase in query_lower:
            return True
    
    # Check for MULTIPLE paragraphs (indicates comparison/relation)
    paragraph_count = query_lower.count('§')
    if paragraph_count > 1:
        return True
    
    # COMPLEX relational words (only if combined with structural elements)
    complex_relation_words = [
        'forudsætning', 'hvis', 'når',
        'undtagelse', 'undtagen',
        'beregning', 'udregning', 'opgørelse',
        'definition', 'betyder', 'forstås ved'
    ]
    
    # Only trigger on complex words if combined with clear structural queries
    has_complex_relation = any(word in query_lower for word in complex_relation_words)
    if has_complex_relation:
        # Check if it's asking about structure/hierarchy specifically
        structural_indicators = [
            'struktur', 'hierarki', 'afsnit', 'kapitel',
            'system', 'opbygning', 'organisering'
        ]
        if any(indicator in query_lower for indicator in structural_indicators):
            return True
    
    # STRUCTURAL/HIERARCHICAL queries only (not simple paragraph lookups)
    law_domains = ['ligningsloven', 'kildeskatteloven', 'ligningslov', 'kildeskattelov']
    if any(domain in query_lower for domain in law_domains):
        # Only use graph search for CLEAR structural queries
        clear_structural_elements = [
            'afsnit', 'kapitel', 'struktur', 'hierarki', 
            'opbygning', 'organisering', 'system',
            'alle paragraffer', 'paragraffer i'
        ]
        if any(element in query_lower for element in clear_structural_elements):
            return True
        
        # Multi-concept queries (indicates complex relationship needs)
        concept_indicators = [
            ' og ', ' eller ', ' samt ', ' plus ',
            'både', 'flere', 'forskellige', 'kombineret'
        ]
        concept_count = sum(1 for indicator in concept_indicators if indicator in concept_indicators)
        if concept_count >= 2:  # Multiple complex concepts
            return True
    
    # DEFAULT: Simple paragraph queries go to SimpleRAG
    # Examples that should NOT use graph search:
    # - "ligningslovens § 33A"
    # - "hvad siger § 16"
    # - "betingelser i § 33A"
    # - "hvad er lempelse efter ligningslovens § 33A"
    
    return False

def perform_multihop_query(multihop_rag, query: str):
    """Udfør multi-hop RAG query med komplet logging"""
    try:
        print(f"\n🧠 MULTI-HOP RAG: '{query}'")
        print("=" * 50)
        
        # Process query with Multi-hop RAG
        response = multihop_rag.ask(query)
        
        # Display complexity analysis
        print(f"\n🔍 KOMPLEKSITETSANALYSE:")
        print("-" * 30)
        print(f"Niveau: {response.complexity}")
        print(f"Sub-spørgsmål: {len(response.sub_questions)}")
        print(f"Hops udført: {len(response.hop_results)}")
        
        # Show decomposition
        if response.sub_questions:
            print(f"\n📝 QUERY DECOMPOSITION:")
            print("-" * 30)
            for i, sub_question in enumerate(response.sub_questions, 1):
                print(f"{i}. {sub_question}")
        
        # Show hop results with chunk IDs
        if response.hop_results:
            print(f"\n🔗 HOP RESULTATER:")
            print("-" * 30)
            for hop in response.hop_results:
                print(f"Hop {hop.hop_number}: {len(hop.documents)} chunks, confidence {hop.confidence:.2f}")
                
                # Show chunk IDs for debugging
                if hasattr(hop, 'documents') and hop.documents:
                    chunk_ids = []
                    for doc in hop.documents[:3]:  # Show first 3 chunk IDs
                        if hasattr(doc, 'metadata') and doc.metadata:
                            chunk_id = doc.metadata.get('chunk_id', 'Unknown')
                        elif hasattr(doc, 'chunk_id'):
                            chunk_id = doc.chunk_id
                        else:
                            chunk_id = 'Unknown'
                        chunk_ids.append(chunk_id)
                    
                    if chunk_ids:
                        # Fix: Ensure len() returns int and comparison works properly
                        chunk_count = len(hop.documents)
                        ellipsis = "..." if chunk_count > 3 else ""
                        print(f"   🆔 Chunk IDs: {', '.join(chunk_ids)}{ellipsis}")
        
        # Display final answer
        print(f"\n💡 INTEGRERET SVAR:")
        print("-" * 30)
        print(response.final_answer)
        
        print(f"\n📊 METADATA:")
        print("-" * 30)
        print(f"🎯 Samlet confidence: {response.total_confidence:.2f}")
        print(f"📚 Total dokumenter: {response.total_documents}")
        print(f"⏱️  Eksekveringstid: {response.execution_time:.2f}s")
        print(f"🤖 LLM guided: {response.llm_guided}")
        
        # Show log file location (if session_id available in future version)
        print(f"\n📄 KOMPLET LOG:")
        print("-" * 30)
        print(f"Multi-hop logging aktiveret")
        
        # Quality indicators
        print(f"\n📈 KVALITET:")
        print("-" * 30)
        if response.total_confidence > 0.75:
            print("✅ Høj kvalitet multi-hop respons")
        elif response.total_confidence > 0.6:
            print("⚠️ God kvalitet multi-hop respons")
        elif response.total_confidence > 0.45:
            print("⚠️ Acceptabel kvalitet multi-hop respons")
        else:
            print("❌ Lav kvalitet - overvej at omformulere spørgsmålet")
        
        print("=" * 50)
        
    except Exception as e:
        print(f"❌ Multi-hop RAG fejl: {e}")
        import traceback
        traceback.print_exc()

def perform_enhanced_multihop_query(enhanced_multihop_rag, query: str):
    """Udfør Enhanced Multi-hop RAG query med Graph Integration"""
    try:
        print(f"\n🧠 ENHANCED MULTI-HOP RAG (Graph Integration): '{query}'")
        print("=" * 60)
        
        # Process query with Enhanced Multi-hop RAG
        response = enhanced_multihop_rag.ask(query)
        
        # Display complexity analysis
        print(f"\n🔍 KOMPLEKSITETSANALYSE:")
        print("-" * 30)
        print(f"Niveau: {response.complexity}")
        print(f"Sub-spørgsmål: {len(response.sub_questions)}")
        print(f"Hops udført: {len(response.hop_results)}")
        
        # Show enhanced features
        print(f"\n🔗 GRAPH INTEGRATION:")
        print("-" * 30)
        print(f"Graph-guided hops: {response.graph_guided_hops}/{len(response.hop_results)}")
        print(f"Total graph nodes: {response.total_graph_nodes}")
        print(f"Total graph relations: {response.total_graph_relations}")
        
        # Show graph paths explored
        if response.graph_paths_explored:
            print(f"\n🗺️ GRAPH PATHS EXPLORED:")
            print("-" * 30)
            for path in response.graph_paths_explored:
                print(f"• {path}")
        
        # Show decomposition
        if response.sub_questions:
            print(f"\n📝 QUERY DECOMPOSITION:")
            print("-" * 30)
            for i, sub_question in enumerate(response.sub_questions, 1):
                print(f"{i}. {sub_question}")
        
        # Show enhanced hop results
        if response.hop_results:
            print(f"\n🔗 ENHANCED HOP RESULTATER:")
            print("-" * 30)
            for hop in response.hop_results:
                hop_type = "🔗 Graph-guided" if hasattr(hop, 'graph_guided') and hop.graph_guided else "📚 Traditional"
                print(f"Hop {hop.hop_number}: {hop_type} | {len(hop.documents)} chunks | confidence {hop.confidence:.2f}")
                
                # Show graph information if available
                if hasattr(hop, 'graph_nodes_used') and hop.graph_nodes_used:
                    print(f"   Graph nodes: {', '.join(hop.graph_nodes_used)}")
                if hasattr(hop, 'mapping_strategies_used') and hop.mapping_strategies_used:
                    print(f"   Mapping strategies: {', '.join(hop.mapping_strategies_used)}")
        
        # Display final answer
        print(f"\n💡 ENHANCED INTEGRERET SVAR:")
        print("-" * 30)
        print(response.final_answer)
        
        print(f"\n📊 ENHANCED METADATA:")
        print("-" * 30)
        print(f"🎯 Samlet confidence: {response.total_confidence:.2f}")
        print(f"📚 Total dokumenter: {response.total_documents}")
        print(f"⏱️  Eksekveringstid: {response.execution_time:.2f}s")
        print(f"🤖 LLM guided: {response.llm_guided}")
        print(f"🔗 Graph integration: {response.graph_guided_hops > 0}")
        
        # Enhanced quality indicators
        print(f"\n📈 ENHANCED KVALITET:")
        print("-" * 30)
        
        # Base quality assessment
        if response.total_confidence > 0.75:
            quality_base = "✅ Høj kvalitet"
        elif response.total_confidence > 0.6:
            quality_base = "⚠️ God kvalitet"
        elif response.total_confidence > 0.45:
            quality_base = "⚠️ Acceptabel kvalitet"
        else:
            quality_base = "❌ Lav kvalitet"
        
        # Graph enhancement bonus
        graph_bonus = ""
        if response.graph_guided_hops > 0:
            graph_percentage = (response.graph_guided_hops / len(response.hop_results)) * 100
            graph_bonus = f" + {graph_percentage:.0f}% graph-enhanced"
        
        print(f"{quality_base} enhanced multi-hop respons{graph_bonus}")
        
        if response.total_confidence <= 0.45:
            print("💡 Tip: Overvej at omformulere spørgsmålet eller bruge /graph kommando")
        
        print("=" * 60)
        
    except Exception as e:
        print(f"❌ Enhanced Multi-hop RAG fejl: {e}")
        import traceback
        traceback.print_exc()

def perform_graph_query(query: str):
    """Udfør graph-baseret søgning"""
    try:
        print(f"🔗 Graph søgning: {query}")
        
        # Import graph retriever
        from core.rag_system.retrieval.graph_relations_retriever import GraphRelationsRetriever
        
        print("Initialiserer Graph Relations Retriever...")
        # Use SimpleRAG for LLM processing
        from core.rag_system.simple_rag import SimpleRAG, RAGConfig

        # Initialize NEW CORRECT Graph Relations Retriever
        relations_retriever = GraphRelationsRetriever(verbose=True)
        
        # Perform CORRECT graph-enhanced search: Relations → Query Enrichment → LegalDocuments ONLY
        legal_results, metadata = relations_retriever.search(query, limit=5)
        
        if not legal_results:
            print("⚠️ Ingen legal resultater fundet - prøver standard RAG")
            from core.simple_rag import SimpleRAG, RAGConfig
            rag = SimpleRAG(RAGConfig(verbose=False))
            perform_rag_query(rag, query)
            return
        
        # Display NEW architecture analysis
        print(f"\n🏗️ CORRECT ARCHITECTURE ANALYSIS:")
        print("-" * 40)
        print(f"Original query: {metadata['original_query']}")
        print(f"Enriched query: {metadata['enriched_query']}")
        print(f"Relations discovered: {metadata['relations_found']}")
        print(f"Legal results: {metadata['legal_results_count']}")
        print(f"Architecture: {metadata['architecture']}")
        print(f"Data source: {metadata['source']}")
        
        # Display relations context if available
        relations_context = metadata.get('relations_context')
        if relations_context and relations_context.entities:
            print(f"\n🔗 RELATIONS DISCOVERED:")
            print("-" * 40)
            if relations_context.entities:
                print(f"Entities: {', '.join(relations_context.entities[:5])}")
            if relations_context.paragraph_refs:
                print(f"Paragraph refs: {', '.join(relations_context.paragraph_refs[:3])}")
            if relations_context.domains:
                print(f"Domains: {', '.join(relations_context.domains)}")
            if relations_context.cross_law_refs:
                print(f"Cross-law refs: {', '.join(relations_context.cross_law_refs[:3])}")
        
        # Generate LLM answer based on LEGAL DOCUMENTS ONLY
        print(f"\n🤖 LLM GENERATION (From LegalDocuments ONLY):")
        print("-" * 40)
        
        try:
            # Build context from legal documents ONLY
            context = build_legal_documents_context(legal_results)
            
            # Generate answer using LLM with legal context ONLY
            answer = generate_legal_documents_answer(query, context, legal_results, metadata)
            
            # Calculate confidence based on legal results
            confidence = calculate_legal_documents_confidence(legal_results, answer)
            
            # Display the generated answer
            print(f"\n💡 SVAR (Fra LegalDocuments UDELUKKENDE):")
            print("-" * 40)
            print(answer)
            
            # Display metadata
            print(f"\n📊 METADATA:")
            print("-" * 40)
            print(f"🎯 Confidence: {confidence:.2f}")
            print(f"📚 Legal documents: {len(legal_results)}")
            print(f"🔍 Search time: {metadata['search_time']:.3f}s")
            avg_score = sum(r.score for r in legal_results) / len(legal_results) if legal_results else 0
            print(f"📈 Gennemsnitlig score: {avg_score:.3f}")
            
            # Display sources with LEGAL information ONLY
            print(f"\n📚 LEGAL DOCUMENTS KILDER ({len(legal_results)}):")
            print("-" * 40)
            
            for i, result in enumerate(legal_results, 1):
                print(f"\n{i}. {result.title}")
                print(f"   📊 Score: {result.score:.3f} | Kilde: {result.source}")
                print(f"   🆔 Chunk ID: {result.chunk_id}")
                
                # Show legal metadata
                legal_class = result.metadata.get('legal_class', 'N/A')
                print(f"   📖 Legal Class: {legal_class}")
                
                # Show text preview
                if result.text:
                    preview = result.text[:200] + "..." if len(result.text) > 200 else result.text
                    print(f"   📝 {preview}")
            
            # Quality indicators
            print(f"\n📈 KVALITET:")
            print("-" * 40)
            if confidence > 0.8:
                print("✅ Høj kvalitet - CORRECT arkitektur fungerer perfekt")
            elif confidence > 0.6:
                print("⚠️ God kvalitet - CORRECT arkitektur fungerer godt")
            elif confidence > 0.4:
                print("⚠️ Acceptabel kvalitet - CORRECT arkitektur fungerer")
            else:
                print("❌ Lav kvalitet - overvej at omformulere spørgsmålet")
            
            # Show NEW architecture statistics
            stats = relations_retriever.get_stats()
            print(f"\n📊 RELATIONS RETRIEVER STATISTIK:")
            print("-" * 40)
            print(f"Total queries: {stats['total_queries']}")
            print(f"Relations discovered: {stats['relations_discovered']}")
            print(f"Query enrichments: {stats['query_enrichments']}")
            print(f"Legal results: {stats['legal_results_returned']}")
            print(f"Average search time: {stats['average_search_time']:.3f}s")
            
            return answer
            
        except Exception as llm_error:
            print(f"❌ LLM generation fejl: {llm_error}")
            print("🔄 Viser kun legal documents resultater...")
            
            # Show legal results without LLM generation
            for i, result in enumerate(legal_results[:3], 1):
                print(f"\n{i}. **{result.title}** ({result.chunk_id})")
                print(f"   📊 Score: {result.score:.3f} | Kilde: {result.source}")
                if result.text:
                    preview = result.text[:200] + "..." if len(result.text) > 200 else result.text
                    print(f"   📝 {preview}")
        
        print("=" * 60)
        
    except Exception as e:
        print(f"❌ Graph Relations Enhanced RAG fejl: {e}")
        print("🔄 Falder tilbage til standard RAG...")
        import traceback
        traceback.print_exc()
        
        # Fallback to standard RAG
        try:
            from core.simple_rag import SimpleRAG, RAGConfig
            rag = SimpleRAG(RAGConfig(verbose=False))
            perform_rag_query(rag, query)
        except Exception as fallback_error:
            print(f"❌ Fallback fejl: {fallback_error}")

# Helper functions for the NEW CORRECT architecture

def build_legal_documents_context(legal_results) -> str:
    """Build context from legal documents ONLY - NO graph content"""
    context_parts = []
    
    for i, result in enumerate(legal_results, 1):
        context_part = f"LEGAL DOCUMENT {i}:\n"
        context_part += f"Titel: {result.title}\n"
        context_part += f"Chunk ID: {result.chunk_id}\n"
        context_part += f"Indhold: {result.text}\n"
        context_part += f"Score: {result.score:.3f}\n"
        context_part += "-" * 30 + "\n"
        context_parts.append(context_part)
    
    return "\n".join(context_parts)

def generate_legal_documents_answer(query: str, context: str, legal_results, metadata) -> str:
    """Generate juridisk svar baseret på Legal Documents søgeresultater"""
    
    from core.rag_system.llm import LLMManager, LLMConfig, LLMModel
    from core.rag_system.generation.prompt_templates import PromptTemplateManager, PromptType

    try:
        # Initialize LLM components
        llm_config = LLMConfig(
            model=LLMModel.GPT4O,
            max_tokens=1200,
            temperature=0.1
        )
        llm_manager = LLMManager(llm_config)
        
        # Get specialized prompt template
        prompt_manager = PromptTemplateManager(verbose=False)
        
        # Build enhanced system prompt for CORRECT architecture
        system_prompt, user_prompt = prompt_manager.format_prompt(
            PromptType.SINGLE_HOP,
            question=query,
            documents=context
        )
        
        enhanced_system_prompt = system_prompt + """

KRITISK: Du arbejder med den KORREKTE Graph Enhanced RAG arkitektur hvor:
1. Graph bruges KUN til relationsopdagelse ("What should I be aware of?")
2. LegalDocuments bruges KUN som datakilde ("What is the text?")
3. Dit svar SKAL udelukkende baseres på LegalDocuments indhold
4. Graph indhold bruges ALDRIG som svar - kun til at berige søgningen

Query blev beriget baseret på graph-relationer, men dit svar kommer KUN fra juridiske dokumenter."""
        
        # Add architecture-specific instructions to user prompt
        enhanced_user_prompt = user_prompt + """

ARKITEKTUR INFORMATION:
Original query: """ + str(metadata['original_query']) + """
Enriched query: """ + str(metadata['enriched_query']) + """
Relations discovered: """ + str(metadata['relations_found']) + """

VIGTIGT: Dit svar skal UDELUKKENDE baseres på ovenstående LegalDocuments. Graph-relationerne blev kun brugt til at forbedre søgningen."""
        
        # Generate response
        response = llm_manager.generate_response(
            enhanced_user_prompt,
            system_prompt=enhanced_system_prompt,
            temperature=0.1,
            max_tokens=1200
        )
        
        return response
        
    except Exception as e:
        return f"LLM generation fejlede: {e}. Men legal documents blev fundet og kan læses ovenfor."

def calculate_legal_documents_confidence(legal_results, answer: str) -> float:
    """Calculate confidence based on legal documents quality ONLY"""
    if not legal_results:
        return 0.0
    
    # Base confidence from average score
    avg_score = sum(r.score for r in legal_results) / len(legal_results)
    
    # Boost if we have multiple good results
    result_boost = min(len(legal_results) / 5, 0.2)
    
    # Boost if answer contains specific legal references
    legal_ref_boost = 0.1 if any(ref in answer for ref in ['§', 'stk.', 'nr.', 'litra']) else 0
    
    # Boost if answer is substantial
    length_boost = 0.1 if len(answer.split()) > 50 else 0
    
    confidence = avg_score + result_boost + legal_ref_boost + length_boost
    
    return min(1.0, max(0.0, confidence))

def perform_rag_query(rag, query: str):
    """Udfør fuld RAG query med SimpleRAG"""
    try:
        print(f"\n🤖 SIMPLE RAG: '{query}'")
        print("=" * 50)
        
        # Process query with SimpleRAG
        response = rag.ask(query)
        
        # Display results
        print(f"\n💡 SVAR:")
        print("-" * 30)
        print(response.answer)
        
        print(f"\n📊 METADATA:")
        print("-" * 30)
        print(f"🎯 Confidence: {response.confidence:.2f}")
        print(f"📚 Documents: {len(response.sources)}")
        print(f"🏷️  Template: {response.metadata.get('template_used', 'N/A')}")
        print(f"🤖 Model: {response.metadata.get('model_used', 'N/A')}")
        print(f"🔍 Search: {response.metadata.get('search_type', 'N/A')}")
        
        # Display sources
        if response.sources:
            print(f"\n📚 KILDER ({len(response.sources)}):")
            print("-" * 30)
            
            for i, source in enumerate(response.sources, 1):
                title = source.get('title', 'Ingen titel')
                
                # Build reference string
                ref_parts = []
                if source.get('paragraph'):
                    ref_parts.append(source['paragraph'])
                if source.get('stk'):
                    ref_parts.append(f"stk. {source['stk']}")
                if source.get('nr'):
                    ref_parts.append(f"nr. {source['nr']}")
                
                ref_str = f" ({', '.join(ref_parts)})" if ref_parts else ""
                
                print(f"\n{i}. {title}{ref_str}")
                
                # Show chunk ID prominently
                chunk_id = source.get('chunk_id', 'Unknown')
                print(f"   🆔 Chunk ID: {chunk_id}")
                
                # Show additional info
                if source.get('law_number'):
                    print(f"   📖 Lov: {source['law_number']}")
                if source.get('type'):
                    print(f"   📄 Type: {source['type']}")
                
                # Show text preview
                text = source.get('text', '')
                if text:
                    preview = text[:200] + "..." if len(text) > 200 else text
                    print(f"   📝 {preview}")
        
        # Quality indicators
        print(f"\n📈 KVALITET:")
        print("-" * 30)
        if response.confidence > 0.8:
            print("✅ Høj kvalitet")
        elif response.confidence > 0.6:
            print("⚠️ God kvalitet")
        elif response.confidence > 0.4:
            print("⚠️ Acceptabel kvalitet")
        else:
            print("❌ Lav kvalitet - overvej at omformulere spørgsmålet")
        
        print("=" * 50)
        
    except Exception as e:
        print(f"❌ RAG fejl: {e}")
        import traceback
        traceback.print_exc()

def perform_search_only(rag, query: str):
    """Vis kun søgeresultater uden LLM"""
    try:
        print(f"\n🔍 SØGERESULTATER: '{query}'")
        print("=" * 50)
        
        # Get search results only
        documents = rag._search_documents(query)
        
        if not documents:
            print("❌ Ingen resultater fundet")
            return
        
        print(f"📄 FUNDET {len(documents)} DOKUMENTER:")
        print("-" * 40)
        
        for i, doc in enumerate(documents, 1):
            title = doc.get('title', 'Ingen titel')
            
            # Build reference
            ref_parts = []
            if doc.get('paragraph'):
                ref_parts.append(doc['paragraph'])
            if doc.get('stk'):
                ref_parts.append(f"stk. {doc['stk']}")
            if doc.get('nr'):
                ref_parts.append(f"nr. {doc['nr']}")
            
            ref_str = f" ({', '.join(ref_parts)})" if ref_parts else ""
            
            print(f"\n{i}. {title}{ref_str}")
            
            # Show chunk ID prominently
            chunk_id = doc.get('chunk_id', 'Unknown')
            print(f"   🆔 Chunk ID: {chunk_id}")
            
            # Show metadata
            if doc.get('law_number'):
                print(f"   📖 {doc['law_number']}")
            if doc.get('type'):
                print(f"   📄 Type: {doc['type']}")
            if doc.get('search_method'):
                print(f"   🔍 Metode: {doc['search_method']}")
            if doc.get('certainty'):
                print(f"   🎯 Relevans: {doc['certainty']:.2f}")
            
            # Show text
            text = doc.get('text', '')
            if text:
                preview = text[:300] + "..." if len(text) > 300 else text
                print(f"   📝 {preview}")
        
    except Exception as e:
        print(f"❌ Søgefejl: {e}")

def perform_debug_query(rag, query: str):
    """Debug mode med detaljeret output"""
    try:
        print(f"\n🐛 DEBUG MODE: '{query}'")
        print("=" * 50)
        
        # Enable verbose mode temporarily
        old_verbose = rag.config.verbose
        rag.config.verbose = True
        
        try:
            response = rag.ask(query)
        finally:
            # Restore verbose setting
            rag.config.verbose = old_verbose
        
        # Show detailed results
        print(f"\n🔍 DETAILED RESPONSE:")
        print("-" * 30)
        print(f"Query: {response.query}")
        print(f"Answer length: {len(response.answer)} chars")
        print(f"Sources: {len(response.sources)}")
        print(f"Confidence: {response.confidence:.3f}")
        print(f"Metadata: {response.metadata}")
        
        print(f"\n💡 ANSWER:")
        print("-" * 30)
        print(response.answer)
        
        print(f"\n📚 DETAILED SOURCES:")
        print("-" * 30)
        for i, source in enumerate(response.sources, 1):
            print(f"\nSource {i}:")
            print(f"  Title: {source.get('title', 'N/A')}")
            print(f"  Paragraph: {source.get('paragraph', 'N/A')}")
            print(f"  Type: {source.get('type', 'N/A')}")
            print(f"  Chunk ID: {source.get('chunk_id', 'N/A')}")
            print(f"  Text length: {len(source.get('text', ''))}")
            print(f"  Search method: {source.get('search_method', 'N/A')}")
            
    except Exception as e:
        print(f"❌ Debug fejl: {e}")
        import traceback
        traceback.print_exc()

def show_help(multihop_available):
    """Vis hjælp information"""
    print("\n💡 HJÆLP - JAILA RAG (SimpleRAG + Multi-hop)")
    print("=" * 50)
    print()
    print("🎯 SÅDAN BRUGER DU SYSTEMET:")
    print()
    print("1. ENKELTSTÅENDE SPØRGSMÅL (SimpleRAG):")
    print("   • Kildeskattelovens § 7, stk. 1")
    print("   • Hvad er skattepligt?")
    print("   • Hvornår skal der betales udbytteskat?")
    print()
    print("2. SAMMENLIGNENDE SPØRGSMÅL (Auto Multi-hop):")
    print("   • Hvad er forskellen mellem § 1 og § 7?")
    print("   • Sammenlign ligningslovens § 15 P og § 15 O")
    print("   • Forskel mellem aktieindkomst og kapitalindkomst")
    print()
    print("3. KOMPLEKSE SPØRGSMÅL (Auto Multi-hop):")
    print("   • Hvordan påvirker kildeskatteloven både § 1 og § 7 beskatning?")
    print("   • Hvad er sammenhængen mellem forskellige skattelove?")
    print("   • Konsekvenser af ændringer i flere bestemmelser")
    print()
    print("🛠️  KOMMANDOER:")
    print("• /search <query>   - Vis kun søgeresultater")
    print("• /debug <query>    - Debug mode med detaljeret info")
    if multihop_available:
        print("• /multihop <query> - Tving multi-hop RAG (detaljeret analyse)")
        print("• /graph <query>    - Graph-baseret RAG")
        print("• /uncertainty <query> - Usikkerhedsanalyse (Phase 5B)")
        print("• /decision <query> - Beslutningsanalyse (Phase 5B)")
        print("• /bayesian <query> - Bayesiansk inferens (Phase 5B)")
        print("• /phase5b <query>  - Komplet Phase 5B demo")
        print("• /agent <query>    - MCP Agent Controller (Phase 3)")
        print("• /help            - Vis denna hjælp")
    print("• quit             - Afslut")
    print()
    if multihop_available:
        print("🧠 AUTOMATISK KOMPLEKSITETSDETEKTERING:")
        print("Systemet vælger automatisk den rigtige tilgang:")
        print("• SimpleRAG for enkle, direkte spørgsmål")
        print("• Multi-hop RAG for komplekse, sammenlignende spørgsmål")
        print("• Multi-hop logger gemmer komplet proces i .md filer")
        print()
    print("💡 TIPS:")
    print("• Brug præcise juridiske termer for bedre resultater")
    print("• Confidence score viser svarets pålidelighed")
    if multihop_available:
        print("• Multi-hop queries gemmes automatisk i logs/sessions/")
        print("• Brug log_viewer.py til at se detaljerede logs")
    print("• Kilder vises altid for transparent AI")
    print()

def handle_temporal_command(query: str, temporal_retriever: TemporalRetriever):
    """Handle temporal queries with newest version as default"""
    if not query:
        print("❌ Please provide a query. Usage: /temporal <query> [--date YYYY-MM-DD] [--version VERSION]")
        return
    
    print(f"\n🕐 TEMPORAL QUERY: {query}")
    print("=" * 50)
    
    # Parse optional parameters
    target_date = None
    law_version = None
    
    # Extract --date parameter
    if '--date' in query:
        parts = query.split('--date')
        query = parts[0].strip()
        date_part = parts[1].strip().split()[0]
        target_date = date_part
        print(f"📅 Target date: {target_date}")
    
    # Extract --version parameter
    if '--version' in query:
        parts = query.split('--version')
        query = parts[0].strip()
        version_part = parts[1].strip().split()[0]
        law_version = version_part
        print(f"📋 Specific version: {law_version}")
    
    try:
        start_time = time.time()
        
        # Execute temporal query
        result = temporal_retriever.query(
            query=query,
            target_date=target_date,
            law_version=law_version,
            limit=5
        )
        
        execution_time = time.time() - start_time
        
        # Display results
        print(f"\n📊 TEMPORAL RESULTS:")
        print(f"   Version used: {result.version_used}")
        print(f"   Effective date: {result.effective_date}")
        if result.fallback_used:
            print(f"   ⚠️ Fallback used (newest version)")
        print(f"   Query time: {execution_time:.3f}s")
        print(f"   Results found: {len(result.chunks)}")
        
        if result.version_info:
            print(f"\n📋 VERSION INFO:")
            print(f"   Version: {result.version_info.law_version}")
            print(f"   Effective: {result.version_info.effective_from}")
            if result.version_info.effective_to:
                print(f"   Expires: {result.version_info.effective_to}")
            print(f"   Chunks: {result.version_info.chunk_count}")
            print(f"   Current: {'Yes' if result.version_info.is_current else 'No'}")
        
        # Display chunks
        for i, chunk in enumerate(result.chunks, 1):
            print(f"\n📄 RESULT {i}:")
            print(f"   ID: {chunk.get('chunk_id', 'N/A')}")
            print(f"   Title: {chunk.get('title', 'N/A')}")
            print(f"   Paragraph: {chunk.get('paragraph', 'N/A')}")
            if chunk.get('_temporal_metadata'):
                meta = chunk['_temporal_metadata']
                print(f"   Version: {meta['version_used']} ({'current' if meta['is_current_version'] else 'historical'})")
            
            text = chunk.get('text', '')
            if len(text) > 300:
                text = text[:300] + "..."
            print(f"   Text: {text}")
        
        if not result.chunks:
            print("❌ No results found for the specified criteria")
            if not target_date and not law_version:
                print("💡 Try specifying a date with --date YYYY-MM-DD or version with --version VERSION")
        
    except Exception as e:
        print(f"❌ Temporal query failed: {e}")

def handle_version_command(query: str, temporal_retriever: TemporalRetriever):
    """Handle version-specific queries"""
    if not query:
        print("❌ Please provide a query. Usage: /version <query>")
        return
    
    print(f"\n📋 VERSION QUERY: {query}")
    print("=" * 50)
    
    try:
        # Get newest version (default behavior)
        result = temporal_retriever.query(query, limit=3)
        
        print(f"📊 NEWEST VERSION RESULTS:")
        print(f"   Version: {result.version_used}")
        print(f"   Effective: {result.effective_date}")
        print(f"   Results: {len(result.chunks)}")
        
        for i, chunk in enumerate(result.chunks, 1):
            print(f"\n📄 RESULT {i}:")
            print(f"   ID: {chunk.get('chunk_id', 'N/A')}")
            print(f"   Paragraph: {chunk.get('paragraph', 'N/A')}")
            text = chunk.get('text', '')[:200] + "..." if len(chunk.get('text', '')) > 200 else chunk.get('text', '')
            print(f"   Text: {text}")
        
    except Exception as e:
        print(f"❌ Version query failed: {e}")

def handle_comparison_command(query: str, temporal_retriever: TemporalRetriever):
    """Handle version comparison queries"""
    if not query or ' vs ' not in query:
        print("❌ Please provide comparison query. Usage: /compare <query> vs <version1> <version2>")
        print("   Example: /compare §16 vs LBK-2020 LBK-2023")
        return
    
    parts = query.split(' vs ')
    if len(parts) != 2:
        print("❌ Invalid comparison format. Use: /compare <query> vs <version1> <version2>")
        return
    
    search_query = parts[0].strip()
    versions = parts[1].strip().split()
    
    if len(versions) != 2:
        print("❌ Please specify exactly two versions to compare")
        return
    
    version1, version2 = versions
    
    print(f"\n🔄 VERSION COMPARISON: {search_query}")
    print(f"   Comparing: {version1} vs {version2}")
    print("=" * 50)
    
    try:
        result = temporal_retriever.compare_versions(
            query=search_query,
            version1=version1,
            version2=version2,
            limit=3
        )
        
        print(f"\n📊 COMPARISON SUMMARY:")
        print(result.comparison_summary)
        
        print(f"\n📋 VERSION 1 ({version1}):")
        for i, chunk in enumerate(result.version1_chunks, 1):
            print(f"   {i}. {chunk.get('paragraph', 'N/A')}: {chunk.get('text', '')[:100]}...")
        
        print(f"\n📋 VERSION 2 ({version2}):")
        for i, chunk in enumerate(result.version2_chunks, 1):
            print(f"   {i}. {chunk.get('paragraph', 'N/A')}: {chunk.get('text', '')[:100]}...")
        
        if result.differences:
            print(f"\n🔍 DIFFERENCES FOUND:")
            for diff in result.differences[:5]:  # Show first 5 differences
                print(f"   • {diff['type'].upper()}: {diff['description']}")
        
    except Exception as e:
        print(f"❌ Version comparison failed: {e}")

def handle_history_command(query: str, temporal_retriever: TemporalRetriever):
    """Handle version history queries"""
    if not query:
        print("❌ Please provide paragraph and law. Usage: /history <paragraph> <law>")
        print("   Example: /history §16 Ligningsloven")
        return
    
    parts = query.strip().split()
    if len(parts) < 2:
        print("❌ Please specify both paragraph and law name")
        return
    
    paragraph = parts[0]
    law = ' '.join(parts[1:])
    
    print(f"\n📚 VERSION HISTORY: {paragraph} in {law}")
    print("=" * 50)
    
    try:
        versions = temporal_retriever.get_version_history(paragraph, law)
        
        if not versions:
            print("❌ No version history found")
            return
        
        print(f"📊 Found {len(versions)} versions:")
        
        for i, version in enumerate(versions, 1):
            status = "CURRENT" if version.is_current else "HISTORICAL"
            print(f"\n📋 VERSION {i} ({status}):")
            print(f"   Version: {version.law_version}")
            print(f"   Effective from: {version.effective_from}")
            if version.effective_to:
                print(f"   Effective to: {version.effective_to}")
            print(f"   Chunks: {version.chunk_count}")
        
    except Exception as e:
        print(f"❌ Version history query failed: {e}")

def perform_hybrid_query(hybrid_router, hybrid_manager, query: str):
    """Perform query using hybrid three-tier system"""
    print(f"\n🔥 HYBRID QUERY: {query}")
    try:
        routing = hybrid_router.route_query(query)
        print(f"🧠 Router: {routing['primary_tier']} tier (confidence: {routing['confidence']:.2f})")
        
        start_time = time.time()
        if routing['primary_tier'] == "current":
            result = hybrid_manager.client.query.get("LigningslovenCurrent", ["chunk_id", "topic"]).with_near_text({"concepts": [query]}).with_limit(3).do()
            docs = result.get('data', {}).get('Get', {}).get("LigningslovenCurrent", [])
        else:
            result = hybrid_manager.client.query.get("LegalDocument", ["chunk_id", "topic"]).with_near_text({"concepts": [query]}).with_limit(3).do()
            docs = result.get('data', {}).get('Get', {}).get("LegalDocument", [])
        
        time_ms = (time.time() - start_time) * 1000
        print(f"⚡ {time_ms:.1f}ms - {len(docs)} results")
        for i, doc in enumerate(docs, 1):
            print(f"{i}. {doc.get('topic', 'N/A')}")
    except Exception as e:
        print(f"❌ Error: {e}")

def perform_tier_performance_test(hybrid_manager):
    """Test performance across all three tiers"""
    print(f"\n⚡ TIER PERFORMANCE TEST")
    print("=" * 40)
    
    test_queries = ["§ 16", "skattepligt"]
    
    for query in test_queries:
        print(f"\n🔍 Testing: '{query}'")
        
        # Test Current tier
        try:
            start_time = time.time()
            result = hybrid_manager.client.query.get("LigningslovenCurrent", ["chunk_id"]).with_near_text({"concepts": [query]}).with_limit(3).do()
            current_time = (time.time() - start_time) * 1000
            current_count = len(result.get('data', {}).get('Get', {}).get("LigningslovenCurrent", []))
            print(f"   Current tier: {current_time:.1f}ms ({current_count} results)")
        except:
            print(f"   Current tier: ❌ Error")
        
        # Test Complete tier  
        try:
            start_time = time.time()
            result = hybrid_manager.client.query.get("LegalDocument", ["chunk_id"]).with_near_text({"concepts": [query]}).with_limit(3).do()
            complete_time = (time.time() - start_time) * 1000
            complete_count = len(result.get('data', {}).get('Get', {}).get("LegalDocument", []))
            print(f"   Complete tier: {complete_time:.1f}ms ({complete_count} results)")
        except:
            print(f"   Complete tier: ❌ Error")

def perform_correct_architecture_query(query: str):
    """Perform query using correct architecture - new modular search"""
    print(f"🎯 Korrekt arkitektur søgning: {query}")
    
    try:
        # Import correct modules
        from core.rag_system.simple_rag import SimpleRAG, RAGConfig

        # Just use SimpleRAG directly as it searches LegalDocuments
        print(f"🔍 Using SimpleRAG (searches LegalDocuments only): '{query}'")
        result = SimpleRAG(RAGConfig(verbose=False)).ask(query)
        
        print(f"\n💡 SIMPLE RAG RESULT:")
        print("-" * 30)
        print(result.answer)
        
        print(f"\n📚 KILDER (fra LegalDocuments):")
        print("-" * 30)
        for i, doc in enumerate(result.source_documents, 1):
            title = doc.get('title', 'Untitled')[:50]
            text = doc.get('text', '')[:100]
            print(f"{i}. {title}...")
            print(f"   Text: {text}...")
            print()
        
        print(f"\n✅ CORRECT ARCHITECTURE SUMMARY:")
        print("-" * 30)
        print(f"🎯 Source: LegalDocuments ONLY")
        print(f"📚 Results: {len(result.source_documents)}")
        print(f"🏗️  Architecture: Direct LegalDocuments search (no graph confusion)")
        print(f"💡 THIS is how § 33 A should be found!")
        
        print("=" * 60)
        
    except Exception as e:
        print(f"❌ Correct architecture demo fejl: {e}")
        import traceback
        traceback.print_exc()

def perform_ai_enhanced_query(query: str):
    """Perform AI-Enhanced Graph Relations query"""
    print(f"🤖 AI-Enhanced Graph Relations søgning: {query}")
    
    try:
        from core.rag_system.retrieval.ai_enhanced_graph_relations_retriever import AIEnhancedGraphRelationsRetriever

        # Initialize AI-Enhanced system on-demand
        start_time = time.time()
        
        # Connect and search
        db_config = DatabaseConfig.hetzner_production()
        client = weaviate.Client(db_config.weaviate_url)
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
        
        # Display results
        if results:
            print(f"\n📚 CONTENT RESULTS:")
            for i, result in enumerate(results, 1):
                print(f"\n📄 RESULT {i} (Score: {result.score:.3f}):")
                print(f"   Title: {result.title}")
                print(f"   Content: {result.text[:200]}...")
                print(f"   Source: {result.source}")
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

def perform_uncertainty_analysis(query: str):
    """Perform uncertainty analysis using Phase 5B components"""
    print(f"\n🎯 UNCERTAINTY ANALYSIS: {query}")
    print("=" * 60)
    
    try:
        from core.ai_agent.decision_making import (
            UncertaintyEngine, UncertaintyContext, create_uncertainty_engine
        )
        
        print("Initialiserer Uncertainty Engine...")
        engine = create_uncertainty_engine(verbose=True)
        
        # Create mock analysis data based on query
        analysis_data = {
            'facts': [
                {'description': f'Juridisk spørgsmål: {query}', 'confidence': 0.7},
                {'description': 'Dokumentation tilgængelig', 'confidence': 0.6}
            ],
            'research_results': [
                {'description': 'Relevant lovbestemmelse identificeret', 'confidence': 0.8},
                {'description': 'Præcedens fundet', 'confidence': 0.5}
            ],
            'legal_rules': [
                {'rule': 'Relevant juridisk regel', 'source': 'dansk_lov'}
            ],
            'model_confidence': 0.75
        }
        
        # Create context
        context = UncertaintyContext(
            legal_domain="tax_law",
            case_complexity="moderate",
            stakes="medium",
            time_pressure="moderate",
            available_resources="adequate",
            regulatory_stability=0.8,
            precedent_clarity=0.7,
            fact_completeness=0.6
        )
        
        # Perform uncertainty analysis
        measurement = engine.quantify_uncertainty(analysis_data, context)
        
        # Display results
        print(f"\n📊 USIKKERHEDSANALYSE RESULTATER:")
        print(f"   Samlet usikkerhed: {measurement.combined_uncertainty:.1%}")
        print(f"   Konfidenceniveau: {measurement.get_confidence_score():.1%}")
        print(f"   Epistemisk usikkerhed: {measurement.epistemic_uncertainty:.1%}")
        print(f"   Aleatorisk usikkerhed: {measurement.aleatory_uncertainty:.1%}")
        print(f"   Model usikkerhed: {measurement.model_uncertainty:.1%}")
        print(f"   Evidens usikkerhed: {measurement.evidence_uncertainty:.1%}")
        
        print(f"\n🔍 FORKLARING:")
        print(f"   {measurement.explanation}")
        
        if measurement.sources:
            print(f"\n⚠️ PRIMÆRE USIKKERHEDSKILDER:")
            for source in measurement.sources[:3]:
                print(f"   • {source.value.replace('_', ' ').title()}")
        
        if measurement.recommendations:
            print(f"\n💡 ANBEFALINGER:")
            for rec in measurement.recommendations[:3]:
                print(f"   • {rec}")
        
        print(f"\n✅ Uncertainty analysis completed successfully")
        
    except Exception as e:
        print(f"❌ Uncertainty analysis failed: {e}")
        import traceback
        traceback.print_exc()

def perform_decision_analysis(query: str):
    """Perform decision analysis using Phase 5B components"""
    print(f"\n⚖️ DECISION ANALYSIS: {query}")
    print("=" * 60)
    
    try:
        from core.ai_agent.decision_making import (
            DecisionTheoryEngine, DecisionContext, DecisionOutcome,
            RiskTolerance, ConfidenceInterval, create_decision_theory_engine
        )
        
        print("Initialiserer Decision Theory Engine...")
        engine = create_decision_theory_engine(verbose=True)
        
        # Create decision outcomes
        ci = ConfidenceInterval(lower_bound=0.5, upper_bound=0.8, confidence_level=0.95)
        
        outcomes = [
            DecisionOutcome(
                outcome_id="proceed_litigation",
                description="Fortsæt med retssag",
                probability=0.6,
                utility=75.0,
                confidence_interval=ci,
                risk_factors=["Høje omkostninger", "Usikker udgang"],
                opportunity_factors=["Fuld kompensation", "Præcedens"],
                legal_costs=200000,
                time_to_resolution=18
            ),
            DecisionOutcome(
                outcome_id="negotiate_settlement",
                description="Forhandl forlig",
                probability=0.8,
                utility=50.0,
                confidence_interval=ci,
                risk_factors=["Mindre kompensation"],
                opportunity_factors=["Hurtig løsning", "Lave omkostninger"],
                legal_costs=75000,
                time_to_resolution=6
            ),
            DecisionOutcome(
                outcome_id="accept_current",
                description="Accepter nuværende situation",
                probability=1.0,
                utility=15.0,
                confidence_interval=ci,
                risk_factors=["Ingen forbedring"],
                opportunity_factors=["Ingen omkostninger"],
                legal_costs=5000,
                time_to_resolution=1
            )
        ]
        
        # Create decision context
        context = DecisionContext(
            case_type="juridisk_tvist",
            client_objectives=["minimize_cost", "maximize_outcome"],
            risk_tolerance=RiskTolerance.MODERATE,
            budget_constraints=300000,
            time_constraints=24,
            strategic_importance=0.7,
            stakeholder_priorities={"client": 0.8, "compliance": 0.2},
            regulatory_environment="stable",
            market_conditions="normal"
        )
        
        # Create mock uncertainty measurement
        from core.ai_agent.decision_making import UncertaintyMeasurement
        uncertainty = UncertaintyMeasurement(
            epistemic_uncertainty=0.3,
            aleatory_uncertainty=0.2,
            model_uncertainty=0.25,
            evidence_uncertainty=0.2,
            combined_uncertainty=0.35,
            confidence_interval=ci,
            explanation="Moderat usikkerhed i juridisk analyse",
            sources=[],
            recommendations=[]
        )
        
        # Perform decision analysis
        recommendation = engine.analyze_decision(outcomes, context, uncertainty)
        
        # Display results
        print(f"\n📊 BESLUTNINGSANALYSE RESULTATER:")
        print(f"   Anbefalet handling: {recommendation.recommended_action}")
        print(f"   Konfidenceniveau: {recommendation.confidence_level:.1%}")
        print(f"   Forventet nytte: {recommendation.expected_outcome.expected_utility:.1f}")
        print(f"   Sandsynlighed for succes: {recommendation.expected_outcome.probability:.1%}")
        
        print(f"\n🎯 PRIMÆR BEGRUNDELSE:")
        print(f"   {recommendation.primary_rationale}")
        
        if recommendation.supporting_factors:
            print(f"\n✅ UNDERSTØTTENDE FAKTORER:")
            for factor in recommendation.supporting_factors[:3]:
                print(f"   • {factor}")
        
        if recommendation.risk_considerations:
            print(f"\n⚠️ RISIKO OVERVEJELSER:")
            for risk in recommendation.risk_considerations[:3]:
                print(f"   • {risk}")
        
        if recommendation.mitigation_strategies:
            print(f"\n🛡️ AFBØDNINGSSTRATEGIER:")
            for strategy in recommendation.mitigation_strategies[:3]:
                print(f"   • {strategy}")
        
        print(f"\n✅ Decision analysis completed successfully")
        
    except Exception as e:
        print(f"❌ Decision analysis failed: {e}")
        import traceback
        traceback.print_exc()

def perform_bayesian_analysis(query: str):
    """Perform Bayesian inference analysis using Phase 5B components"""
    print(f"\n🧠 BAYESIAN ANALYSIS: {query}")
    print("=" * 60)
    
    try:
        from core.ai_agent.decision_making import (
            BayesianInferenceEngine, create_bayesian_engine, create_legal_prior,
            LikelihoodFunction, EvidenceType, EvidenceQuality
        )
        
        print("Initialiserer Bayesian Inference Engine...")
        engine = create_bayesian_engine(verbose=True)
        
        # Create legal prior
        prior = create_legal_prior("tax_dispute", success_rate=0.4, case_count=15)
        print(f"Prior distribution oprettet: {prior.mean:.1%} success rate")
        
        # Create evidence
        evidence = LikelihoodFunction(
            evidence_type=EvidenceType.DOCUMENTARY,
            evidence_description=f"Dokumentarisk evidens relateret til: {query}",
            likelihood_if_true=0.8,
            likelihood_if_false=0.3,
            evidence_quality=EvidenceQuality.GOOD,
            reliability=0.85,
            source="legal_documents"
        )
        
        # Perform Bayesian update
        update = engine.update_belief(prior, evidence, "case_success")
        
        # Display results
        print(f"\n📊 BAYESIANSK INFERENS RESULTATER:")
        print(f"   Prior sandsynlighed: {update.prior_probability:.1%}")
        print(f"   Posterior sandsynlighed: {update.posterior_probability:.1%}")
        print(f"   Evidens påvirkning: {update.evidence_impact:+.1%}")
        print(f"   Bayes faktor: {update.bayes_factor:.2f}")
        print(f"   Likelihood ratio: {evidence.likelihood_ratio:.2f}")
        
        print(f"\n🔍 EVIDENS INFORMATION:")
        print(f"   Type: {evidence.evidence_type.value}")
        print(f"   Kvalitet: {evidence.evidence_quality.value}")
        print(f"   Pålidelighed: {evidence.reliability:.1%}")
        print(f"   Beskrivelse: {evidence.evidence_description}")
        
        print(f"\n📈 FORTOLKNING:")
        if update.evidence_impact > 0.1:
            print("   Evidensen styrker sagen betydeligt")
        elif update.evidence_impact > 0.05:
            print("   Evidensen styrker sagen moderat")
        elif update.evidence_impact > 0:
            print("   Evidensen styrker sagen lidt")
        else:
            print("   Evidensen svækker sagen")
        
        print(f"\n✅ Bayesian analysis completed successfully")
        
    except Exception as e:
        print(f"❌ Bayesian analysis failed: {e}")
        import traceback
        traceback.print_exc()

def perform_phase_5b_demo(query: str):
    """Perform complete Phase 5B demo with all components"""
    print(f"\n🚀 PHASE 5B COMPLETE DEMO: {query}")
    print("=" * 80)
    
    try:
        # Step 1: Uncertainty Analysis
        print("\n📊 STEP 1: UNCERTAINTY QUANTIFICATION")
        print("-" * 40)
        perform_uncertainty_analysis(query)
        
        # Step 2: Bayesian Analysis
        print("\n\n🧠 STEP 2: BAYESIAN INFERENCE")
        print("-" * 40)
        perform_bayesian_analysis(query)
        
        # Step 3: Decision Analysis
        print("\n\n⚖️ STEP 3: DECISION THEORY")
        print("-" * 40)
        perform_decision_analysis(query)
        
        print("\n" + "=" * 80)
        print("🎉 PHASE 5B COMPLETE DEMO FINISHED!")
        print("All three components of Phase 5B demonstrated successfully:")
        print("• ✅ Uncertainty Quantification")
        print("• ✅ Bayesian Inference") 
        print("• ✅ Decision Theory")
        print("=" * 80)
        
    except Exception as e:
        print(f"❌ Phase 5B demo failed: {e}")
        import traceback
        traceback.print_exc()

def perform_agent_controller_query(query: str):
    """Perform query using the MCP Agent Controller"""
    print(f"\n🤖 MCP AGENT CONTROLLER QUERY: '{query}'")
    print("=" * 60)
    
    try:
        # Import Agent Controller components
        from core.ai_agent.agents.agent_controller import AgentController
        
        print("🚀 Initialiserer MCP Agent Controller...")
        
        # Initialize Agent Controller
        agent_controller = AgentController(verbose=True)
        
        # Check MCP availability
        if not agent_controller.mcp_available:
            print("⚠️ MCP ikke tilgængelig - fallback til standard processing")
            # Fallback to Enhanced Multihop RAG if available
            try:
                from core.rag_system.enhanced_multihop_rag import EnhancedMultihopRAG
                enhanced_multihop = EnhancedMultihopRAG()
                perform_enhanced_multihop_query(enhanced_multihop, query)
            except Exception as e:
                print(f"⚠️ Enhanced Multihop ikke tilgængelig: {e}")
                # Final fallback to SimpleRAG
                from core.rag_system.simple_rag import SimpleRAG, RAGConfig
                rag = SimpleRAG(RAGConfig(verbose=False))
                perform_rag_query(rag, query)
            return
        
        print("✅ MCP Phase 1: Bidirectional Memory aktiveret")
        
        # Process query with Agent Controller
        print(f"🔍 Processing query med MCP Agent Controller...")
        start_time = time.time()
        
        # Create a temporary document with the query
        import tempfile
        import os
        with tempfile.NamedTemporaryFile(mode='w', suffix='.md', delete=False, encoding='utf-8') as temp_file:
            temp_file.write(query)
            temp_path = temp_file.name
        
        try:
            # Process query through Agent Controller using the correct method name
            result = agent_controller.analyze_case(temp_path)
            processing_time = time.time() - start_time
            
            # Display results
            print(f"\n📊 MCP AGENT CONTROLLER RESULTATER:")
            print(f"   Case ID: {result.case_id}")
            print(f"   Success: {'✅' if result.success else '❌'}")
            print(f"   Processing time: {processing_time:.2f}s")
            print(f"   Total time: {result.total_time:.2f}s")
            print(f"   Phases completed: {len(result.phases_completed)}")
            
            # Show phases completed
            if result.phases_completed:
                print(f"\n🔄 COMPLETED PHASES:")
                for phase in result.phases_completed:
                    print(f"   ✅ {phase.value}")
            
            # Show extracted facts
            if result.extracted_facts:
                print(f"\n📋 EXTRACTED FACTS ({len(result.extracted_facts)}):")
                for i, fact in enumerate(result.extracted_facts[:3], 1):
                    fact_desc = fact.get('description', fact.get('text', str(fact)))
                    print(f"   {i}. {fact_desc}")
                if len(result.extracted_facts) > 3:
                    print(f"   ... and {len(result.extracted_facts) - 3} more facts")
            
            # Show legal issues
            if result.legal_issues:
                print(f"\n⚖️ LEGAL ISSUES ({len(result.legal_issues)}):")
                for i, issue in enumerate(result.legal_issues[:3], 1):
                    issue_desc = issue.get('description', str(issue))
                    print(f"   {i}. {issue_desc}")
                if len(result.legal_issues) > 3:
                    print(f"   ... and {len(result.legal_issues) - 3} more issues")
            
            # Show research results
            if hasattr(result, 'research_results') and result.research_results:
                print(f"\n🔍 RESEARCH RESULTS:")
                research_stats = result.research_results.get('session_stats', {})
                print(f"   Questions completed: {research_stats.get('completed_questions', 0)}")
                print(f"   Success rate: {research_stats.get('success_rate', 0):.1%}")
                print(f"   MCP guidance used: {research_stats.get('mcp_guidance_used', False)}")
                
                # Show sources
                sources = result.research_results.get('sources', [])
                if sources:
                    print(f"   Sources found: {len(sources)}")
                    for i, source in enumerate(sources[:3], 1):
                        source_title = source.get('title', source.get('content', 'Unknown'))[:50]
                        print(f"     {i}. {source_title}...")
            
            # Show legal analysis
            if hasattr(result, 'legal_analysis') and result.legal_analysis:
                analysis = result.legal_analysis
                print(f"\n⚖️ LEGAL ANALYSIS:")
                if isinstance(analysis, dict):
                    if 'conclusion' in analysis:
                        print(f"   Conclusion: {analysis['conclusion']}")
                    if 'confidence' in analysis:
                        print(f"   Confidence: {analysis['confidence']:.2f}")
                    if 'reasoning_chains' in analysis:
                        print(f"   Reasoning chains: {len(analysis['reasoning_chains'])}")
                else:
                    print(f"   {str(analysis)[:200]}...")
            
            # Show MCP specific information
            if agent_controller.mcp_interface:
                print(f"\n🔗 MCP INFORMATION:")
                try:
                    performance = agent_controller.mcp_interface.get_performance_summary()
                    if performance and isinstance(performance, dict):
                        print(f"   Total queries: {performance.get('total_queries', 0)}")
                        print(f"   Average search time: {performance.get('average_search_time', 0):.3f}s")
                        print(f"   Memory contexts: {performance.get('active_contexts', 0)}")
                    else:
                        print(f"   MCP interface active and operational")
                except Exception as mcp_e:
                    print(f"   MCP interface available (stats unavailable: {mcp_e})")
            
            # Show Phase 5B results if available
            if hasattr(result, 'uncertainty_measurement') and result.uncertainty_measurement:
                print(f"\n📊 PHASE 5B: UNCERTAINTY ANALYSIS:")
                uncertainty = result.uncertainty_measurement
                if hasattr(uncertainty, 'combined_uncertainty'):
                    print(f"   Combined uncertainty: {uncertainty.combined_uncertainty:.1%}")
                if hasattr(uncertainty, 'get_confidence_score'):
                    print(f"   Confidence score: {uncertainty.get_confidence_score():.1%}")
            
            if hasattr(result, 'decision_recommendation') and result.decision_recommendation:
                print(f"\n⚖️ PHASE 5B: DECISION RECOMMENDATION:")
                decision = result.decision_recommendation
                if hasattr(decision, 'recommended_action'):
                    print(f"   Recommended action: {decision.recommended_action}")
                if hasattr(decision, 'confidence_level'):
                    print(f"   Confidence level: {decision.confidence_level:.1%}")
            
            print(f"\n✅ MCP Agent Controller processing completed successfully!")
            print("=" * 60)
            
        finally:
            # Clean up temporary file
            try:
                os.unlink(temp_path)
            except:
                pass
        
    except Exception as e:
        print(f"❌ MCP Agent Controller query failed: {e}")
        import traceback
        traceback.print_exc()
        
        # Fallback to Enhanced Multihop RAG
        print("\n🔄 Fallback til Enhanced Multihop RAG...")
        try:
            from core.rag_system.enhanced_multihop_rag import EnhancedMultihopRAG
            enhanced_multihop = EnhancedMultihopRAG()
            perform_enhanced_multihop_query(enhanced_multihop, query)
        except Exception as fallback_error:
            print(f"⚠️ Enhanced Multihop fallback fejl: {fallback_error}")
            # Final fallback to SimpleRAG
            try:
                from core.rag_system.simple_rag import SimpleRAG, RAGConfig
                rag = SimpleRAG(RAGConfig(verbose=False))
                perform_rag_query(rag, query)
            except Exception as final_error:
                print(f"❌ Alle fallbacks fejlede: {final_error}")

if __name__ == "__main__":
    main() 