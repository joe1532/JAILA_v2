#!/usr/bin/env python3
"""
RAG Orchestrator - Complete Pipeline Coordinator
Implements the missing multihop reasoning and LLM answer generation
Based on TODO_CORE_RAG_FUNCTIONALITY.md requirements
"""

from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
import time
import json
import logging
import numpy as np

# Add import for Enhanced Graph Retriever v2  
from ..retrieval.enhanced_graph_retriever_v2 import EnhancedGraphRetrieverV2, GraphSearchResult

# Import DocumentRetriever - use try/except for graceful degradation
try:
    from ..retrieval.document_retriever import DocumentRetriever
except ImportError:
    # Fallback if DocumentRetriever not available
    class DocumentRetriever:
        def __init__(self, search_engine=None):
            self.search_engine = search_engine

logger = logging.getLogger(__name__)

@dataclass
class RAGConfig:
    """Configuration for RAG orchestrator"""
    max_hops: int = 3
    max_documents_per_hop: int = 5
    max_total_documents: int = 15
    answer_length_target: int = 500
    confidence_threshold: float = 0.7
    enable_multihop: bool = True
    enable_query_decomposition: bool = True
    llm_model: str = "gpt-4o-2024-08-06"
    verbose: bool = False

@dataclass 
class RAGResponse:
    """Complete RAG response structure"""
    answer: str
    sources: List[Dict[str, Any]]
    confidence: float
    reasoning_path: List[str]
    multihop_used: bool
    document_count: int
    response_time: float
    query_complexity: str
    decomposition_used: bool
    metadata: Dict[str, Any]

class RAGOrchestrator:
    """
    Complete RAG orchestrator implementing:
    1. Query Analysis & Decomposition
    2. Multihop Document Retrieval  
    3. Document Ranking & Selection
    4. LLM Answer Generation
    5. Response Packaging
    """
    
    def __init__(self, search_engine, config: RAGConfig = None):
        self.search_engine = search_engine
        self.config = config or RAGConfig()
        
        # Initialize components (lazy loading for graceful degradation)
        self._query_analyzer = None
        self._decomposition_strategy = None
        self._llm_manager = None
        
        # Enhanced Graph Retriever v2 - HIGHEST PRIORITY
        self.enhanced_graph_retriever = EnhancedGraphRetrieverV2()
        self.graph_retriever_ready = False
        
        # Initialize DocumentRetriever if available
        try:
            self.document_retriever = DocumentRetriever(self.search_engine)
        except Exception as e:
            if self.config.verbose:
                print(f"⚠️ DocumentRetriever not available: {e}")
            self.document_retriever = None
        
        # Initialize all retrievers
        self._initialize_retrievers()
    
    def _initialize_retrievers(self):
        """Initialize all retrievers including Enhanced Graph Retriever v2"""
        logger.info("🔧 Initializing retrievers...")
        
        # Initialize Enhanced Graph Retriever v2 first (highest priority)
        try:
            if self.enhanced_graph_retriever.connect_to_database():
                self.graph_retriever_ready = True
                logger.info("✅ Enhanced Graph Retriever v2 ready - 80x performance boost active")
            else:
                logger.warning("⚠️ Enhanced Graph Retriever v2 not available - using fallback")
        except Exception as e:
            logger.warning(f"⚠️ Enhanced Graph Retriever v2 initialization failed: {e}")
    
    def _get_llm_manager(self):
        """Get or create LLM manager for advanced processing"""
        if self._llm_manager is None:
            try:
                from ..llm import LLMManager, LLMConfig
                llm_config = LLMConfig()  # Use default config
                self._llm_manager = LLMManager(config=llm_config, verbose=self.config.verbose)
            except ImportError:
                if self.config.verbose:
                    print("⚠️ LLMManager not available - using rule-based fallbacks")
                return None
            except Exception as e:
                if self.config.verbose:
                    print(f"⚠️ LLMManager initialization failed: {e}")
                return None
        
        return self._llm_manager
        
    def process_query(self, query: str) -> RAGResponse:
        """
        Main RAG processing pipeline
        Implementation of complete functionality from TODO_CORE_RAG_FUNCTIONALITY.md
        """
        start_time = time.time()
        
        if self.config.verbose:
            print(f"🎯 RAG Orchestrator: Processing '{query}'")
        
        try:
            # Step 1: Query Analysis
            analysis = self._analyze_query(query)
            
            # Step 2: Query Decomposition (if needed)
            decomposition_plan = self._decompose_query(query, analysis)
            
            # Step 3: Multihop Document Retrieval
            documents = self._multihop_reasoning(query, analysis, decomposition_plan)
            
            # Step 4: Document Ranking & Selection
            selected_docs, explanation = self._rank_and_select_documents(documents, analysis)
            
            # Step 5: LLM Answer Generation
            answer, confidence = self._generate_answer(query, selected_docs, analysis)
            
            # Step 6: Response Packaging
            response = self._package_response(
                query, answer, selected_docs, confidence, 
                analysis, decomposition_plan, start_time, explanation
            )
            
            return response
            
        except Exception as e:
            if self.config.verbose:
                print(f"❌ RAG error: {e}")
            
            # Fallback to simple search
            return self._fallback_response(query, str(e), start_time)
    
    def _analyze_query(self, query: str) -> Dict[str, Any]:
        """Step 1: Advanced query analysis with rule-based logic from juridisk_rag_langchain.py"""
        try:
            # 🎯 ENHANCED QUERY ANALYSIS: Use proven rule-based logic from juridisk_rag_langchain.py
            if self.config.verbose:
                print("🧠 Using enhanced rule-based query analysis (stable version)")
            
            query_lower = query.lower()
            
            # Detect complexity based on question patterns (from juridisk_rag_langchain.py)
            complexity = "SIMPLE"
            if any(word in query_lower for word in ['sammenhæng', 'konsekvens', 'påvirker', 'forskellen', 'hvordan påvirker', 'forskel', 'sammenlign']):
                complexity = "COMPLEX"
            elif any(word in query_lower for word in ['hvordan', 'hvilke', 'definition', 'regler', 'hvornår']):
                complexity = "MEDIUM"
                
            # Detect laws mentioned (enhanced detection)
            laws = []
            if 'ligningsloven' in query_lower or 'll' in query_lower:
                laws.append("Ligningsloven")
            if 'personskatteloven' in query_lower or 'psl' in query_lower:
                laws.append("Personskatteloven")
            if 'kildeskatteloven' in query_lower or 'ksl' in query_lower:
                laws.append("Kildeskatteloven")
            if 'afskrivningsloven' in query_lower or 'abl' in query_lower:
                laws.append("Afskrivningsloven")
            if 'selskabsskatteloven' in query_lower or 'sel' in query_lower:
                laws.append("Selskabsskatteloven")
                
            # Enhanced concept extraction
            concepts = []
            concept_mapping = {
                'bundfradrag': 'bundfradrag',
                'udlejning': 'udlejning',
                'helårsbolig': 'helårsbolig',
                'lejeindtægt': 'lejeindtægter',
                'maskeret udbytte': 'maskeret udbytte',
                'personalegoder': 'personalegoder',
                'skattefritagelse': 'skattefritagelse',
                'skattepligt': 'skattepligt',
                'fradrag': 'fradrag',
                'afskrivning': 'afskrivning'
            }
            
            for term, concept in concept_mapping.items():
                if term in query_lower:
                    concepts.append(concept)
                    
            # Detect comparison queries (critical for Enhanced Graph Retriever)
            is_comparison = any(word in query_lower for word in ['forskel', 'forskellen', 'mellem', 'kontra', 'vs', 'sammenlign'])
            
            # Determine multihop needs
            needs_multihop = complexity in ["MEDIUM", "COMPLEX"] or is_comparison
            hop_count = 3 if complexity == "COMPLEX" or is_comparison else (2 if complexity == "MEDIUM" else 1)
            
            # Generate search queries (enhanced strategy)
            search_queries = [query]
            if complexity == "COMPLEX" or is_comparison:
                # Add specific searches for complex questions
                if concepts:
                    search_queries.extend([
                        f"{' '.join(concepts[:2])} definition",
                        f"{' '.join(laws[:1])} {' '.join(concepts[:1])}" if laws and concepts else query,
                        f"{' '.join(concepts[:1])} betingelser" if concepts else query
                    ])
                else:
                    search_queries.extend([f"{query} details", f"{query} examples"])
            elif complexity == "MEDIUM":
                if concepts and laws:
                    search_queries.append(f"{' '.join(concepts[:2])} {' '.join(laws[:1])}")
                else:
                    search_queries.append(f"{query} definition")
            
            # Enhanced question type detection
            question_type = "general"
            if is_comparison:
                question_type = "comparison"
            elif any(word in query_lower for word in ['hvad er', 'definer']):
                question_type = "definition"
            elif any(word in query_lower for word in ['hvordan', 'procedure']):
                question_type = "procedure"
            elif any(word in query_lower for word in ['hvornår', 'betingelser']):
                question_type = "conditions"
            
            # Create query object for compatibility with law detection
            class QueryObject:
                def __init__(self, query_text):
                    self.query = query_text

            result = {
                "complexity": complexity,
                "confidence": 0.8,  # High confidence in rule-based analysis
                "laws": laws,
                "paragraphs": [],  # Will be extracted during search
                "concepts": concepts,
                "requires_multihop": needs_multihop,
                "hop_count": hop_count,
                "reasoning": f"Enhanced rule-based analysis: {complexity}",
                "search_queries": search_queries[:4],  # Limit to 4 queries
                "question_type": question_type,
                "is_comparison": is_comparison,
                "requires_definition": question_type == "definition",
                "requires_procedure": question_type == "procedure",
                "legal_entities": concepts + laws,  # Combined for compatibility
                "recommended_strategy": "enhanced_graph" if is_comparison else "multihop",
                "analysis_object": QueryObject(query)  # Add missing analysis_object
            }
            
            # Log enhanced analysis if verbose
            if self.config.verbose:
                print(f"🧠 ENHANCED QUERY ANALYSIS:")
                print(f"   Complexity: {result['complexity']}")
                print(f"   Question Type: {result['question_type']}")
                print(f"   Is Comparison: {result['is_comparison']}")
                print(f"   Laws: {', '.join(result['laws'][:3])}{'...' if len(result['laws']) > 3 else ''}")
                print(f"   Concepts: {', '.join(result['concepts'][:3])}{'...' if len(result['concepts']) > 3 else ''}")
                print(f"   Multihop: {result['requires_multihop']} (hops: {result['hop_count']})")
                print(f"   Search queries: {len(result['search_queries'])}")
                print(f"   Recommended strategy: {result['recommended_strategy']}")
            
            return result
            
        except Exception as e:
            if self.config.verbose:
                print(f"⚠️ Enhanced query analysis failed: {e}")
            return self._simple_query_analysis(query)
    
    def _simple_query_analysis(self, query: str) -> Dict[str, Any]:
        """Fallback simple query analysis"""
        words = query.lower().split()
        
        # Simple complexity detection
        complexity = "SIMPLE"
        if len(words) > 10 or any(word in words for word in ['forskel', 'sammenlign', 'hvordan', 'hvornår']):
            complexity = "COMPLEX"
        elif len(words) > 5:
            complexity = "MEDIUM"
        
        # Create a simple query object to avoid None reference errors
        class SimpleQueryObject:
            def __init__(self, query_text):
                self.query = query_text
        
        return {
            "complexity": complexity,
            "confidence": 0.6,
            "legal_entities": [],
            "requires_multihop": complexity in ["MEDIUM", "COMPLEX"],
            "recommended_strategy": "semantic",
            "question_type": "general",
            "requires_definition": "hvad er" in query.lower(),
            "requires_procedure": any(word in query.lower() for word in ['hvordan', 'hvornår']),
            "analysis_object": SimpleQueryObject(query)
        }
    
    def _decompose_query(self, query: str, analysis: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Step 2: Query decomposition for complex queries"""
        if not self.config.enable_query_decomposition:
            return None
            
        if analysis["complexity"] == "SIMPLE":
            return None
            
        try:
            if self._decomposition_strategy is None:
                from ..analysis.query_decomposition import QueryDecompositionStrategy, DecompositionConfig
                config = DecompositionConfig(
                    verbose=self.config.verbose,
                    use_llm_for_medium_complexity=True
                )
                # CRITICAL FIX: Pass LLM manager for intelligent decomposition
                self._decomposition_strategy = QueryDecompositionStrategy(
                    llm_manager=self._get_llm_manager(),
                    config=config,
                    verbose=self.config.verbose
                )
            
            decomposition_plan = self._decomposition_strategy.process_query(query)
            
            if decomposition_plan.needs_decomposition():
                return {
                    "needs_decomposition": True,
                    "strategy": decomposition_plan.strategy.value,
                    "subqueries": [
                        sq.query if hasattr(sq, 'query') else str(sq) 
                        for sq in decomposition_plan.get_subqueries()
                    ],
                    "plan": decomposition_plan
                }
            
            return {"needs_decomposition": False}
            
        except ImportError:
            if self.config.verbose:
                print("⚠️ Query decomposition not available")
            return None
        except Exception as e:
            if self.config.verbose:
                print(f"⚠️ Query decomposition failed: {e}")
            return None
    
    def _multihop_reasoning(self, query: str, analysis: Dict[str, Any], 
                           decomposition_plan: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Step 3: Enhanced multihop document retrieval with structured pipeline from juridisk_rag_langchain.py
        CRITICAL FIX: Actually use the expensive GPT-4o decomposition plan instead of ignoring it!
        """
        reasoning_path = []
        all_documents = {"hop1": [], "hop2": [], "hop3": []}
        
        # CRITICAL FIX: Use decomposition plan subqueries if available, otherwise fallback to analysis
        if decomposition_plan and decomposition_plan.get("needs_decomposition") and decomposition_plan.get("subqueries"):
            # Use the expensive LLM-generated decomposition plan!
            search_queries = decomposition_plan["subqueries"]
            planned_hops = min(len(search_queries), self.config.max_hops)
            decomposition_used = True
            
            if self.config.verbose:
                print(f"💰 USING EXPENSIVE GPT-4o DECOMPOSITION PLAN!")
                print(f"   💸 Cost: $0.0042 (input) + output tokens")
                print(f"   🧠 Strategy: {decomposition_plan.get('strategy', 'unknown')}")
                print(f"   📋 {len(search_queries)} intelligent subqueries generated")
        else:
            # Fallback to rule-based analysis queries
            planned_hops = min(analysis.get("hop_count", 1), self.config.max_hops)
            search_queries = analysis.get("search_queries", [query])
            decomposition_used = False
            
            if self.config.verbose:
                print(f"🔧 Using rule-based analysis queries (no decomposition)")
        
        if self.config.verbose:
            print(f"🔍 MULTIHOP REASONING PIPELINE:")
            print(f"   📋 Planned {planned_hops} hops with {len(search_queries)} search queries")
            print(f"   🎯 Complexity: {analysis.get('complexity', 'unknown')}")
            print(f"   🔍 Is comparison: {analysis.get('is_comparison', False)}")
            print(f"   💰 Using decomposition: {decomposition_used}")
            if decomposition_used:
                for i, sq in enumerate(search_queries, 1):
                    print(f"      Hop {i}: {sq[:80]}...")
        
        # STEP 2: Initial Search (HOP 1) - Use first search query
        if self.config.verbose:
            print("🔍 STEP 2: Initial Search (HOP 1)")
        
        first_query = search_queries[0] if search_queries else query
        hop1_start = time.time()
        initial_docs = self._perform_search_hop(first_query, hop_number=1, analysis=analysis)
        all_documents["hop1"] = initial_docs
        hop1_time = time.time() - hop1_start
        
        reasoning_path.append({
            "step": "hop1_search",
            "query": first_query,
            "documents_found": len(initial_docs),
            "timestamp": hop1_time
        })
        
        if not initial_docs:
            if self.config.verbose:
                print("❌ No documents found in HOP 1")
            return []
        
        # STEP 3: Analyze Initial Results (simplified for performance)
        doc_analysis = {"needs_more_search": False, "next_queries": []}
        if planned_hops >= 2 and len(initial_docs) < 3:
            doc_analysis = {
                "needs_more_search": True,
                "next_queries": [f"{query} details", f"{query} examples"],
                "reasoning": "Few documents found, searching for more details"
            }
        
        reasoning_path.append({
            "step": "hop1_analysis",
            "analysis": doc_analysis,
            "documents_found": len(initial_docs)
        })
        
        # STEP 4: Additional hops based on planned strategy
        current_hop = 2
        
        # HOP 2 - Use second search query if available from decomposition or analysis
        if planned_hops >= 2 and current_hop <= self.config.max_hops:
            if self.config.verbose:
                print("🔍 STEP 4: Follow-up Search (HOP 2)")
            
            # FIXED: Prefer decomposition subqueries over doc analysis suggestions
            hop2_queries = []
            if len(search_queries) > 1:
                hop2_queries.append(search_queries[1])
                if self.config.verbose and decomposition_used:
                    print(f"   🧠 Using decomposition subquery 2: {search_queries[1][:60]}...")
            
            # Add queries from document analysis only if no decomposition
            if not decomposition_used and doc_analysis.get("needs_more_search"):
                hop2_queries.extend(doc_analysis.get("next_queries", [])[:2])
            
            # Remove duplicates while preserving order
            seen = set()
            unique_queries = []
            for q in hop2_queries:
                if q not in seen:
                    seen.add(q)
                    unique_queries.append(q)
            
            for next_query in unique_queries[:2]:  # Max 2 follow-up queries
                hop2_start = time.time()
                hop2_docs = self._perform_search_hop(next_query, hop_number=2, analysis=analysis)
                all_documents["hop2"].extend(hop2_docs)
                hop2_time = time.time() - hop2_start
                
                reasoning_path.append({
                    "step": "hop2_search",
                    "query": next_query,
                    "documents_found": len(hop2_docs),
                    "timestamp": hop2_time
                })
            
            if all_documents["hop2"]:
                # Simplified HOP 2 analysis for performance
                hop2_analysis = {"needs_more_search": False, "next_queries": []}
                if planned_hops >= 3 and len(all_documents["hop2"]) < 2:
                    hop2_analysis = {
                        "needs_more_search": True,
                        "next_queries": [f"{query} deep analysis"],
                        "reasoning": "Need deeper search"
                    }
                
                reasoning_path.append({
                    "step": "hop2_analysis", 
                    "analysis": hop2_analysis,
                    "documents_found": len(all_documents["hop2"])
                })
                current_hop = 3
                
                # HOP 3 - Use third search query from decomposition or deep analysis
                if planned_hops >= 3 and current_hop <= self.config.max_hops:
                    if self.config.verbose:
                        print("🔍 STEP 5: Deep Search (HOP 3)")
                    
                    hop3_queries = []
                    if len(search_queries) > 2:
                        hop3_queries.append(search_queries[2])
                        if self.config.verbose and decomposition_used:
                            print(f"   🧠 Using decomposition subquery 3: {search_queries[2][:60]}...")
                    
                    # Add deep analysis only if no decomposition
                    if not decomposition_used and hop2_analysis.get("needs_more_search"):
                        hop3_queries.extend(hop2_analysis.get("next_queries", [])[:1])
                    
                    # Remove duplicates
                    seen = set()
                    unique_queries = []
                    for q in hop3_queries:
                        if q not in seen:
                            seen.add(q)
                            unique_queries.append(q)
                    
                    for next_query in unique_queries[:1]:  # Max 1 deep query
                        hop3_start = time.time()
                        hop3_docs = self._perform_search_hop(next_query, hop_number=3, analysis=analysis)
                        all_documents["hop3"].extend(hop3_docs)
                        hop3_time = time.time() - hop3_start
                        
                        reasoning_path.append({
                            "step": "hop3_search",
                            "query": next_query,
                            "documents_found": len(hop3_docs),
                            "timestamp": hop3_time
                        })
        
        # STEP 5: Flatten and return all documents with metadata
        final_documents = []
        for hop_name, docs in all_documents.items():
            for doc in docs:
                # Add hop metadata
                doc["reasoning_path"] = reasoning_path
                doc["multihop_used"] = True
                doc["decomposition_used"] = decomposition_used
                doc["total_hops"] = len([step for step in reasoning_path if "search" in step["step"]])
                final_documents.append(doc)
        
        if self.config.verbose:
            total_docs = len(final_documents)
            print(f"🤖 MULTIHOP COMPLETE: {total_docs} documents from {len(reasoning_path)} steps")
            if decomposition_used:
                print(f"   💰 GPT-4o decomposition plan was ACTUALLY USED!")
            else:
                print(f"   🔧 Used rule-based analysis (no expensive decomposition)")
        
        return final_documents
    
    def _perform_search_hop(self, query: str, hop_number: int, analysis: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Perform search for a specific hop with Enhanced Graph Retriever v2 priority"""
        if self.config.verbose:
            print(f"   🔎 Searching (HOP {hop_number}): {query}")
        
        documents = []
        
        # STRATEGY 1: Enhanced Graph Retriever v2 (HIGHEST PRIORITY)
        if self.graph_retriever_ready:
            try:
                from ..search.search_strategies import SearchContext
                context = SearchContext(
                    original_query=query,
                    complexity=analysis.get("complexity", "MEDIUM"),
                    legal_entities=analysis.get("legal_entities", []),
                    requires_multihop=analysis.get("requires_multihop", False)
                )
                
                graph_results = self.enhanced_graph_retriever.enhanced_graph_search(query, context)
                
                # CRITICAL FIX: Add None checks and robust error handling
                if graph_results and isinstance(graph_results, list):
                    # Convert GraphSearchResult to standard document format
                    for graph_result in graph_results:
                        # CRITICAL: Check if graph_result is not None and has required attributes
                        if graph_result is None:
                            if self.config.verbose:
                                print(f"   ⚠️ Skipping None graph result")
                            continue
                            
                        try:
                            # Safely extract content with fallbacks
                            content = getattr(graph_result, 'content', '') or ''
                            chunk_id = getattr(graph_result, 'chunk_id', '') or f'graph_{hop_number}_{len(documents)}'
                            entity_id = getattr(graph_result, 'entity_id', '') or chunk_id
                            
                            # Build document with safe attribute access
                            doc = {
                                'text': content,
                                'chunk_id': chunk_id,
                                'paragraph_id': entity_id,
                                'granularity_level': getattr(graph_result, 'granularity_level', 'unknown'),
                                'parent_elements': getattr(graph_result, 'parent_elements', []),
                                'legal_context': getattr(graph_result, 'legal_context', ''),
                                'rule_complexity': getattr(graph_result, 'complexity', 'MEDIUM'),
                                'relation_types': getattr(graph_result, 'relation_types', []),
                                'centrality_score': getattr(graph_result, 'centrality_score', 0.0),
                                'relevance_score': getattr(graph_result, 'relevance_score', 0.0),
                                'search_strategy': 'enhanced_graph_v2',
                                'graph_enhanced': True,
                                'multihop_paths': getattr(graph_result, 'multihop_paths', []),
                                'gateway_entities': getattr(graph_result, 'gateway_entities', []),
                                'hop_number': hop_number,
                                'hop_query': query,
                                'hop_type': f"enhanced_hop_{hop_number}"
                            }
                            
                            # Only add if we have meaningful content
                            if doc['text'] and doc['chunk_id']:
                                documents.append(doc)
                            elif self.config.verbose:
                                print(f"   ⚠️ Skipping empty graph result: {chunk_id}")
                                
                        except Exception as attr_error:
                            if self.config.verbose:
                                print(f"   ⚠️ Error processing graph result: {attr_error}")
                            continue

                    if documents:
                        if self.config.verbose:
                            print(f"   ✅ Enhanced Graph found {len(documents)} valid results")
                        return documents[:self.config.max_documents_per_hop]
                else:
                    if self.config.verbose:
                        print(f"   ℹ️ Enhanced Graph returned no results or invalid format")

            except Exception as e:
                if self.config.verbose:
                    print(f"   ⚠️ Enhanced Graph search failed: {e}")
                # Continue to traditional search fallback

        # STRATEGY 2: Traditional search fallback
        try:
            results = self.search_engine.search(
                query, 
                limit=self.config.max_documents_per_hop,
                search_type="auto"
            )

            # CRITICAL FIX: Add None checks for traditional search results
            if results and isinstance(results, list):
                valid_results = []
                for result in results:
                    if result and isinstance(result, dict):
                        # Add hop metadata
                        result["hop_number"] = hop_number
                        result["hop_query"] = query
                        result["hop_type"] = f"traditional_hop_{hop_number}"
                        result["search_strategy"] = "traditional_search"
                        result["graph_enhanced"] = False
                        
                        # Only add if we have meaningful content
                        if result.get('text') and result.get('chunk_id'):
                            valid_results.append(result)
                
                documents.extend(valid_results)

                if self.config.verbose:
                    print(f"   📄 Traditional search found {len(valid_results)} valid documents")
            else:
                if self.config.verbose:
                    print(f"   ⚠️ Traditional search returned no valid results")

        except Exception as e:
            if self.config.verbose:
                print(f"   ⚠️ Traditional search failed: {e}")

        # STRATEGY 3: For comparison queries, try individual paragraph searches
        if analysis.get("is_comparison", False) and hop_number == 1:
            if self.config.verbose:
                print("🔍 Comparison query - ensuring comprehensive coverage")

            import re
            paragraphs = re.findall(r'§\s*(\d+[A-ZÅ]*)', query)

            for para in paragraphs:
                try:
                    if self.graph_retriever_ready:
                        para_results = self.enhanced_graph_retriever.enhanced_graph_search(f"§{para}")

                        # CRITICAL FIX: Add None checks for paragraph search results
                        if para_results and isinstance(para_results, list):
                            for graph_result in para_results:
                                if graph_result is None:
                                    continue
                                    
                                try:
                                    chunk_id = getattr(graph_result, 'chunk_id', f'para_{para}_{len(documents)}')
                                    
                                    # Avoid duplicates
                                    if not any(doc.get('chunk_id') == chunk_id for doc in documents):
                                        content = getattr(graph_result, 'content', '') or ''
                                        
                                        if content and chunk_id:  # Only add if we have content
                                            doc = {
                                                'text': content,
                                                'chunk_id': chunk_id,
                                                'paragraph_id': getattr(graph_result, 'entity_id', '') or chunk_id,
                                                'granularity_level': getattr(graph_result, 'granularity_level', 'paragraph'),
                                                'parent_elements': getattr(graph_result, 'parent_elements', []),
                                                'legal_context': getattr(graph_result, 'legal_context', ''),
                                                'rule_complexity': getattr(graph_result, 'complexity', 'MEDIUM'),
                                                'relation_types': getattr(graph_result, 'relation_types', []),
                                                'centrality_score': getattr(graph_result, 'centrality_score', 0.0),
                                                'relevance_score': getattr(graph_result, 'relevance_score', 0.0),
                                                'search_strategy': 'enhanced_graph_v2_individual',
                                                'graph_enhanced': True,
                                                'multihop_paths': getattr(graph_result, 'multihop_paths', []),
                                                'gateway_entities': getattr(graph_result, 'gateway_entities', []),
                                                'hop_number': hop_number,
                                                'hop_query': f"§{para}",
                                                'hop_type': "enhanced_individual"
                                            }
                                            documents.append(doc)
                                except Exception as para_attr_error:
                                    if self.config.verbose:
                                        print(f"   ⚠️ Error processing paragraph result for §{para}: {para_attr_error}")
                                    continue

                            if self.config.verbose:
                                print(f"   📄 Added valid results for §{para}")

                except Exception as e:
                    if self.config.verbose:
                        print(f"   ⚠️ Individual paragraph search failed for §{para}: {e}")

        # FINAL FALLBACK: Ensure we always return something meaningful
        if not documents:
            if self.config.verbose:
                print(f"   🔄 No results found - attempting emergency search")
            
            try:
                # Try a very basic search with the original search engine
                emergency_results = self.search_engine.search(query, limit=3, search_type="keyword")
                
                if emergency_results and isinstance(emergency_results, list):
                    for result in emergency_results:
                        if result and isinstance(result, dict) and result.get('text') and result.get('chunk_id'):
                            result["hop_number"] = hop_number
                            result["hop_query"] = query
                            result["hop_type"] = "emergency_fallback"
                            result["search_strategy"] = "emergency_search"
                            result["graph_enhanced"] = False
                            documents.append(result)
                    
                    if self.config.verbose:
                        print(f"   🚑 Emergency search found {len(documents)} results")
            except Exception as emergency_error:
                if self.config.verbose:
                    print(f"   ❌ Emergency search also failed: {emergency_error}")

        return documents[:self.config.max_documents_per_hop]
    
    def _traditional_multihop(self, query: str, analysis: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Traditional 3-hop multihop reasoning"""
        all_documents = []
        
        # Hop 1: Direct search for core concepts
        if self.config.verbose:
            print("🔍 Hop 1: Core concept search")
        
        hop1_results = self.search_engine.search(
            query, 
            limit=self.config.max_documents_per_hop,
            search_type=analysis["recommended_strategy"]
        )
        
        for result in hop1_results:
            result["hop_number"] = 1
            result["hop_query"] = query
            result["hop_type"] = "core_concept"
        
        all_documents.extend(hop1_results)
        
        # Hop 2: Related concepts based on hop 1 results
        if self.config.verbose:
            print("🔍 Hop 2: Related concept expansion")
        
        related_queries = self._generate_related_queries(query, hop1_results, analysis)
        
        for related_query in related_queries[:2]:  # Max 2 related queries
            hop2_results = self.search_engine.search(
                related_query,
                limit=self.config.max_documents_per_hop // 2,
                search_type="semantic"
            )
            
            for result in hop2_results:
                result["hop_number"] = 2
                result["hop_query"] = related_query
                result["hop_type"] = "related_concept"
            
            all_documents.extend(hop2_results)
        
        # Hop 3: Specific details and edge cases
        if analysis["requires_definition"] or analysis["requires_procedure"]:
            if self.config.verbose:
                print("🔍 Hop 3: Specific details")
            
            detail_queries = self._generate_detail_queries(query, analysis)
            
            for detail_query in detail_queries[:1]:  # Max 1 detail query
                hop3_results = self.search_engine.search(
                    detail_query,
                    limit=self.config.max_documents_per_hop // 2,
                    search_type="semantic"
                )
                
                for result in hop3_results:
                    result["hop_number"] = 3
                    result["hop_query"] = detail_query
                    result["hop_type"] = "specific_detail"
                
                all_documents.extend(hop3_results)
        
        return all_documents
    
    def _generate_related_queries(self, original_query: str, documents: List[Dict], 
                                 analysis: Dict[str, Any]) -> List[str]:
        """Generate related queries for hop 2"""
        related_queries = []
        
        # Extract legal entities from documents
        legal_terms = set()
        for doc in documents[:3]:  # Use top 3 documents
            text = doc.get("text", "").lower()
            # Simple term extraction
            if "§" in text:
                legal_terms.add("juridiske bestemmelser")
            if "skat" in text or "beskat" in text:
                legal_terms.add("skattemæssige regler")
            if "fradrag" in text:
                legal_terms.add("fradragsmuligheder")
        
        # Generate related queries
        if analysis["question_type"] == "comparative":
            related_queries.append(f"sammenligning af {original_query.split()[-1]}")
        
        if legal_terms:
            for term in list(legal_terms)[:2]:
                related_queries.append(f"{term} relateret til {original_query.split()[-1]}")
        
        # Fallback
        if not related_queries:
            related_queries.append(f"regler for {original_query.split()[-1]}")
        
        return related_queries
    
    def _generate_detail_queries(self, query: str, analysis: Dict[str, Any]) -> List[str]:
        """Generate detail queries for hop 3"""
        detail_queries = []
        
        if analysis["requires_definition"]:
            # Extract key term for definition
            words = query.split()
            if len(words) > 2:
                key_term = words[-1]
                detail_queries.append(f"definition af {key_term}")
        
        if analysis["requires_procedure"]:
            detail_queries.append(f"procedure for {query.split()[-1]}")
        
        # Add specific query for exceptions and edge cases
        detail_queries.append(f"undtagelser og særregler for {query.split()[-1]}")
        
        return detail_queries
    
    def _rank_and_select_documents(self, documents: List[Dict[str, Any]], 
                                  analysis: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], str]:
        """Enhanced ranking with Graph Retriever v2 priority"""
        
        if not documents:
            return [], "No documents found"
        
        logger.info(f"🔍 Ranking {len(documents)} documents with Enhanced Graph priority...")
        
        # Detect query law for enhanced law-aware filtering
        target_law = self._detect_query_law(analysis["analysis_object"].query)
        
        # Enhanced scoring with graph features
        for doc in documents:
            base_score = float(doc.get('relevance_score', 0.5))
            
            # Graph-specific bonuses
            graph_bonus = 0.0
            if doc.get('search_strategy') == 'enhanced_graph_v2':
                graph_bonus += 0.15  # Base graph bonus
                
                # Centrality bonus
                if doc.get('centrality_score', 0) > 15:
                    graph_bonus += 0.1
                
                # Relation type bonus  
                relation_types = doc.get('relation_types', [])
                high_value_relations = {'BEREGNING', 'BETINGELSE', 'UNDTAGELSE'}
                if any(rt in high_value_relations for rt in relation_types):
                    graph_bonus += 0.05
                
                # Multihop bonus
                if doc.get('multihop_paths') and len(doc.get('multihop_paths', [])) > 0:
                    graph_bonus += 0.05
            
            # Law-aware filtering (existing code)
            law_bonus = 0.0
            if target_law:
                doc_law = self._extract_law_from_document(doc)
                if doc_law == target_law:
                    law_bonus = 0.4
                    logger.debug(f"✅ Law match: {doc_law}")
                elif doc_law != target_law and doc_law != "Unknown":
                    law_bonus = -0.2
                    logger.debug(f"⚠️ Wrong law: {doc_law} (wanted {target_law})")
            
            # Final enhanced score
            final_score = min(base_score + graph_bonus + law_bonus, 1.0)
            doc['final_relevance_score'] = final_score
            doc['graph_bonus'] = graph_bonus
            doc['law_bonus'] = law_bonus
        
        # Sort by enhanced score
        documents.sort(key=lambda x: x.get('final_relevance_score', 0), reverse=True)
        
        # Enhanced selection with graph priority
        selected_documents = []
        graph_count = 0
        other_count = 0
        max_graph = 8  # Prioritize graph results
        max_other = 4  # Limit non-graph results
        
        for doc in documents:
            if doc.get('search_strategy') == 'enhanced_graph_v2' and graph_count < max_graph:
                selected_documents.append(doc)
                graph_count += 1
            elif doc.get('search_strategy') != 'enhanced_graph_v2' and other_count < max_other:
                # Only include high-scoring non-graph results
                if doc.get('final_relevance_score', 0) > 0.6:
                    selected_documents.append(doc)
                    other_count += 1
            
            if len(selected_documents) >= 10:  # Total limit
                break
        
        # Ranking explanation with graph emphasis
        if graph_count > 0:
            explanation = f"Enhanced Graph Retriever v2: {graph_count} high-priority results"
            if other_count > 0:
                explanation += f" + {other_count} supplementary results"
        else:
            explanation = f"Fallback strategies: {len(selected_documents)} results (Graph Retriever unavailable)"
        
        logger.info(f"📊 Enhanced selection: {len(selected_documents)} documents ({graph_count} graph + {other_count} fallback)")
        
        return selected_documents, explanation
    
    def _detect_query_law(self, query: str) -> Optional[str]:
        """Detect which law is being referenced in the query"""
        query_lower = query.lower()
        
        # Law detection mapping (order matters - longer patterns first!)
        law_patterns = {
            'aktieavancebeskatningsloven': ['aktieavancebeskatningslovens', 'aktieavancebeskatningsloven', 'aktieavancebeskatningslov', 'abl'],
            'selskabsskatteloven': ['selskabsskatteloven', 'selskabsskattelov', 'ssl'],
            'kildeskatteloven': ['kildeskattelovens', 'kildeskatteloven', 'kildeskattelov', 'ksl'],
            'ligningsloven': ['ligningslovens', 'ligningsloven', 'ligningslov', 'll'],
            'momsloven': ['momslovens', 'momsloven', 'momslov', 'ml'],
            'statsskatteloven': ['statsskattelovens', 'statsskatteloven', 'statsskattelov', 'stl']
        }
        
        for law_name, patterns in law_patterns.items():
            if any(pattern in query_lower for pattern in patterns):
                return law_name.capitalize()
        
        return None
    
    def _extract_law_from_document(self, doc: Dict[str, Any]) -> str:
        """Extract law identifier from document"""
        # Check title first
        title = doc.get("title", "").lower()
        
        # Check for common law patterns
        if "arbejdsmarkedsbidragsloven" in title or "abl" in title:
            return "ABL"
        elif "ligningsloven" in title or "ll" in title:
            return "LL"
        elif "kildeskatteloven" in title or "ksl" in title:
            return "KSL"
        elif "personskatteloven" in title or "psl" in title:
            return "PSL"
        elif "selskabsskatteloven" in title or "sel" in title:
            return "SEL"
        
        # Check chunk_id or paragraph_id for law indicators
        chunk_id = doc.get("chunk_id", "")
        paragraph_id = doc.get("paragraph_id", "")
        
        for identifier in [chunk_id, paragraph_id]:
            if "abl" in identifier.lower():
                return "ABL"
            elif "ll" in identifier.lower():
                return "LL"
            elif "ksl" in identifier.lower():
                return "KSL"
            elif "psl" in identifier.lower():
                return "PSL"
            elif "sel" in identifier.lower():
                return "SEL"
        
        # Check text content for law references
        text = doc.get("text", "").lower()
        if "arbejdsmarkedsbidragsloven" in text:
            return "ABL"
        elif "ligningsloven" in text:
            return "LL"
        elif "kildeskatteloven" in text:
            return "KSL"
        elif "personskatteloven" in text:
            return "PSL"
        elif "selskabsskatteloven" in text:
            return "SEL"
        
        return "Unknown"
    
    def _generate_answer(self, query: str, documents: List[Dict[str, Any]], 
                        analysis: Dict[str, Any]) -> Tuple[str, float]:
        """Step 5: LLM-based answer generation"""
        
        if not documents:
            return "Ingen relevante dokumenter fundet for at besvare spørgsmålet.", 0.1
        
        try:
            # 🎯 ENHANCED ANSWER GENERATION with advanced juridical prompt from juridisk_rag_langchain.py
            
            # Organize documents by hop for structured analysis
            hop1_docs = [doc for doc in documents if doc.get('hop_number', 1) == 1]
            hop2_docs = [doc for doc in documents if doc.get('hop_number', 1) == 2]
            hop3_docs = [doc for doc in documents if doc.get('hop_number', 1) == 3]
            
            # Format documents for each hop
            def format_hop_documents(docs, hop_name):
                if not docs:
                    return f"Ingen dokumenter fundet i {hop_name}."
                
                formatted = []
                for i, doc in enumerate(docs[:5], 1):  # Max 5 docs per hop
                    # Build reference from metadata
                    title = doc.get('title', f'Dokument {i}')
                    paragraph = doc.get('paragraph', '')
                    reference = f"{title}, {paragraph}" if paragraph else title
                    
                    # Handle both Legal (uses 'text') and JURV (uses 'content') documents
                    content = doc.get('text', '') or doc.get('content', '')
                    chunk_id = doc.get('chunk_id', 'N/A')
                    doc_type = doc.get('type', 'N/A')
                    
                    formatted.append(f"""
KILDE [{reference}]:
Chunk ID: {chunk_id[:8]}...
Type: {doc_type}
Titel: {title}

INDHOLD:
{content[:1000]}{'...' if len(content) > 1000 else ''}
""")
                
                return "\n".join(formatted)
            
            hop1_text = format_hop_documents(hop1_docs, "HOP 1")
            hop2_text = format_hop_documents(hop2_docs, "HOP 2") 
            hop3_text = format_hop_documents(hop3_docs, "HOP 3")
            
            # Build reasoning path from document metadata
            reasoning_path = []
            for doc in documents:
                if 'reasoning_path' in doc:
                    reasoning_path = doc['reasoning_path']
                    break
            
            reasoning_text = "\n".join([
                f"STEP {i+1}: {step.get('step', 'unknown')} -> {step.get('analysis', {}).get('reasoning', 'N/A')}"
                for i, step in enumerate(reasoning_path)
            ]) if reasoning_path else "Direct search performed"
            
            # Try AnswerGenerator with advanced prompt first
            try:
                from ..generation.answer_generator import AnswerGenerator, GenerationConfig
                
                # Create generation config
                gen_config = GenerationConfig(
                    max_response_length=1200,  # Increased for detailed juridical analysis
                    include_citations=True,
                    include_reasoning=True,
                    enable_quality_validation=True
                )
                
                # Initialize answer generator
                answer_generator = AnswerGenerator(
                    llm_manager=self._get_llm_manager(),
                    config=gen_config,
                    verbose=self.config.verbose
                )
                
                # Advanced juridical prompt from juridisk_rag_langchain.py
                advanced_prompt = f"""
[ROLLE]
Du er en GPT-4o-baseret juridisk specialist med specialisering i dansk skatteret. Du skal skrive et fokuseret og autoritativt svar baseret på indsamlet dokumentation.

[PRINCIPPER FOR ANALYSE]
1. Vurdér spørgsmålet ud fra gældende dansk lovgivning, praksis og administrative retningslinjer – kombiner disse i din vurdering.
2. Undersøg altid, om den juridiske virkning afhænger af særlige betingelser, undtagelser eller forskydninger i tid. Antag aldrig, at en virkning automatisk gælder alene ud fra hovedreglen.
3. Brug kun regler, begreber og afgørelser, som fremgår af den tilgængelige dokumentation. Undlad at trække på viden udenfor, medmindre du får eksplicit tilladelse.
4. Brug klare og professionelle formuleringer som "Reglerne fastslår…", "Efter gældende praksis…" osv. Undgå talesprog.
5. Hvis nødvendige oplysninger mangler, begynd svaret med:  
   **"JEG HAR BRUG FOR FLERE OPLYSNINGER:"** og angiv klart hvilke oplysninger, du mangler for at kunne konkludere.

[KONKLUSION OG FORM]
6. Din konklusion skal være entydig: "Ja", "Nej", eller "Det afhænger af…" – og begrundes kort og præcist.
7. Brug aldrig ord som "måske", "sandsynligvis" eller lignende, medmindre der faktisk foreligger anerkendt usikkerhed.
8. Opsummer med en take-home-message, der formidler hovedkonklusionen i én til to sætninger.

[INPUT]
SPØRGSMÅL: {query}  
HOP1_DOKUMENTER: {hop1_text}  
HOP2_DOKUMENTER: {hop2_text}  
HOP3_DOKUMENTER: {hop3_text}  
REASONING_PATH: {reasoning_text}

[OPGAVE]
- Saml alle relevante facts fra hvert hop i kronologisk rækkefølge (Hop 1 → Hop 2 → Hop 3).
- Inddrag og citer præcise lovhenvisninger (f.eks. "Ifølge Ligningsloven § 16 A, stk. 3…").
- Forklar eventuelle modstridende informationer eller praksis mellem kilder.
- Marker tydeligt, hvis noget mangler i dokumentationen ("(ukendt)").
- Strukturér svaret i afsnit med overskrifter som:
  - **"1. Juridisk grundlag"**
  - **"2. Analyse af modstridende kilder"** (kun hvis relevant)
  - **"3. Konklusion og take-home-message"**

SVAR MED FAKTISKE KILDEHENVISNINGER:
"""
                
                # Convert documents to LangChain format
                langchain_docs = []
                for doc in documents:
                    content = doc.get("text", "")
                    metadata = {
                        "chunk_id": doc.get("chunk_id", ""),
                        "paragraph": doc.get("paragraph", ""),
                        "title": doc.get("title", ""),
                        "relevance_score": doc.get("relevance_score", 0.0)
                    }
                    
                    # Create Document object (compatible with LangChain)
                    class SimpleDocument:
                        def __init__(self, page_content, metadata):
                            self.page_content = page_content
                            self.metadata = metadata
                    
                    langchain_docs.append(SimpleDocument(content, metadata))
                
                # Generate answer using advanced prompt
                result = answer_generator.generate_answer_with_custom_prompt(
                    question=query,
                    documents=langchain_docs,
                    custom_prompt=advanced_prompt
                )
                
                return result.answer.content, 0.9  # High confidence for advanced LLM-generated answers
                
            except Exception as e:
                if self.config.verbose:
                    print(f"⚠️ Advanced answer generation failed: {e}, falling back to simple generation")
                
                # Fallback to simple answer generation
                from ..generation.answer_generator import AnswerGenerator, GenerationConfig
                
                gen_config = GenerationConfig(
                    max_response_length=800,
                    include_citations=True,
                    include_reasoning=True,
                    enable_quality_validation=True
                )
                
                answer_generator = AnswerGenerator(
                    llm_manager=self._get_llm_manager(),
                    config=gen_config,
                    verbose=self.config.verbose
                )
                
                # Convert documents to LangChain format
                langchain_docs = []
                for doc in documents:
                    content = doc.get("text", "")
                    metadata = {
                        "chunk_id": doc.get("chunk_id", ""),
                        "paragraph": doc.get("paragraph", ""),
                        "title": doc.get("title", ""),
                        "relevance_score": doc.get("relevance_score", 0.0)
                    }
                    
                    class SimpleDocument:
                        def __init__(self, page_content, metadata):
                            self.page_content = page_content
                            self.metadata = metadata
                    
                    langchain_docs.append(SimpleDocument(content, metadata))
                
                # Generate answer using single-hop method
                result = answer_generator.generate_single_hop_answer(
                    question=query,
                    documents=langchain_docs
                )
                
                return result.answer.content, 0.8  # High confidence for LLM-generated answers
            
        except Exception as e:
            logger.warning(f"⚠️ LLM answer generation failed: {e}")
            
            # Fallback to structured summary
            context_parts = []
            sources = []
            
            for i, doc in enumerate(documents[:5], 1):  # Use top 5 documents
                title = doc.get("title", f"Dokument {i}")
                text = doc.get("text", "")[:300]  # First 300 chars
                
                # Add legal reference if available
                ref_parts = []
                if doc.get("paragraph"):
                    ref_parts.append(doc["paragraph"])
                if doc.get("stk"):
                    ref_parts.append(f"stk. {doc['stk']}")
                if doc.get("nr"):
                    ref_parts.append(f"nr. {doc['nr']}")
                
                ref_str = f" ({', '.join(ref_parts)})" if ref_parts else ""
                
                context_parts.append(f"{i}. {title}{ref_str}: {text}")
                sources.append(title + ref_str)
            
            # Enhanced structured answer for comparison queries
            if any(word in query.lower() for word in ['forskel', 'mellem', 'kontra', 'vs', 'sammenlign']):
                # Extract paragraphs mentioned
                import re
                paragraphs = re.findall(r'§\s*(\d+[A-ZÅ]*)', query)
                
                answer_parts = [
                    f"**Sammenligning af {' og '.join([f'§ {p}' for p in paragraphs])}:**",
                    "",
                    f"Baseret på {len(documents)} juridiske dokumenter:",
                    ""
                ]
                
                # Group documents by paragraph
                para_docs = {}
                for doc in documents:
                    para = doc.get("paragraph", "").replace("§", "").strip()
                    if para in paragraphs:
                        if para not in para_docs:
                            para_docs[para] = []
                        para_docs[para].append(doc)
                
                # Describe each paragraph
                for para in paragraphs:
                    if para in para_docs:
                        docs = para_docs[para]
                        answer_parts.append(f"**§ {para}:**")
                        for doc in docs[:2]:  # Max 2 docs per paragraph
                            text = doc.get("text", "")[:200]
                            answer_parts.append(f"- {text}...")
                        answer_parts.append("")
                
                answer_parts.extend([
                    f"**Juridisk rådgivning:**",
                    f"For præcis sammenligning og juridisk rådgivning anbefales konsultation med kvalificeret jurist.",
                    "",
                    f"**Note:** Automatiseret sammenfatning baseret på {len(documents)} dokumenter."
                ])
            else:
                # Standard structured answer
                answer_parts = [
                    f"Baseret på juridiske dokumenter kan spørgsmålet '{query}' besvares således:",
                    "",
                    f"**Juridisk grundlag:**",
                    f"Analysen er baseret på {len(documents)} relevante juridiske dokumenter med kompleksitetsniveau: {analysis['complexity']}.",
                    "",
                    f"**Centrale dokumenter:**"
                ]
                
                for source in sources[:3]:
                    answer_parts.append(f"• {source}")
                
                answer_parts.extend([
                    "",
                    f"**Anbefaling:**",
                    f"For et præcist juridisk svar anbefales det at gennemgå de ovenstående dokumenter, da juridisk rådgivning kræver detaljeret analyse af de specifikke omstændigheder.",
                    "",
                    f"**Note:** Dette er en automatiseret sammenfatning. For bindende juridisk rådgivning, kontakt en kvalificeret jurist."
                ])
            
            answer = "\n".join(answer_parts)
            
            # Calculate confidence based on document quality and coverage
            confidence = 0.5  # Base confidence
            
            if len(documents) >= 3:
                confidence += 0.2
            
            if any(doc.get("paragraph") for doc in documents):
                confidence += 0.2
            
            if analysis["complexity"] == "SIMPLE":
                confidence += 0.1
            
            return answer, min(confidence, 0.9)  # Max 90% confidence
    
    def _calculate_answer_confidence(self, documents: List[Dict[str, Any]], analysis: Dict[str, Any]) -> float:
        """Calculate confidence score based on document quality and analysis from juridisk_rag_langchain.py"""
        base_score = 0.5
        
        # Boost for more documents
        total_docs = len(documents)
        if total_docs >= 5:
            base_score += 0.2
        elif total_docs >= 3:
            base_score += 0.1
        
        # Boost for Enhanced Graph Retriever v2 results
        graph_docs = sum(1 for doc in documents if doc.get('search_strategy') == 'enhanced_graph_v2')
        if graph_docs > 0:
            base_score += 0.15  # Graph retriever bonus
            
            # Additional bonus for high centrality scores
            high_centrality = sum(1 for doc in documents if doc.get('centrality_score', 0) > 15)
            if high_centrality > 0:
                base_score += 0.1
        
        # Boost for paragraph documents (legal precision)
        paragraph_docs = sum(1 for doc in documents if doc.get('type') == 'paragraf' or doc.get('paragraph'))
        if paragraph_docs > 0:
            base_score += 0.1
        
        # Boost for multihop reasoning
        hop_counts = set(doc.get('hop_number', 1) for doc in documents)
        if len(hop_counts) > 1:
            base_score += 0.1  # Multihop bonus
        
        # Boost for comparison queries with comprehensive coverage
        if analysis.get("is_comparison", False):
            # Check if we have documents covering different paragraphs
            paragraphs_covered = set()
            for doc in documents:
                para = doc.get('paragraph', '')
                if para:
                    paragraphs_covered.add(para)
            
            if len(paragraphs_covered) >= 2:
                base_score += 0.15  # Good comparison coverage
        
        # Penalty for low complexity queries with complex analysis
        if analysis.get("complexity") == "SIMPLE" and total_docs > 8:
            base_score -= 0.05  # Might be over-analyzing
        
        return min(base_score, 1.0)
    
    def _package_response(self, query: str, answer: str, documents: List[Dict[str, Any]], 
                         confidence: float, analysis: Dict[str, Any], 
                         decomposition_plan: Optional[Dict[str, Any]], start_time: float, explanation: str) -> RAGResponse:
        """Step 6: Package complete RAG response"""
        
        reasoning_path = []
        
        if decomposition_plan and decomposition_plan.get("needs_decomposition"):
            reasoning_path.append(f"Query decomposed into {len(decomposition_plan['subqueries'])} subqueries")
            for i, subquery in enumerate(decomposition_plan["subqueries"], 1):
                reasoning_path.append(f"Hop {i}: {subquery}")
        else:
            reasoning_path.append("Direct search without decomposition")
            
            # Add multihop info if used
            hop_counts = {}
            for doc in documents:
                hop = doc.get("hop_number", 1)
                hop_counts[hop] = hop_counts.get(hop, 0) + 1
            
            for hop, count in sorted(hop_counts.items()):
                reasoning_path.append(f"Hop {hop}: {count} documents found")
        
        return RAGResponse(
            answer=answer,
            sources=documents,
            confidence=confidence,
            reasoning_path=reasoning_path,
            multihop_used=len(set(doc.get("hop_number", 1) for doc in documents)) > 1,
            document_count=len(documents),
            response_time=time.time() - start_time,
            query_complexity=analysis["complexity"],
            decomposition_used=decomposition_plan is not None and decomposition_plan.get("needs_decomposition", False),
            metadata={
                "analysis": analysis,
                "decomposition_plan": decomposition_plan,
                "search_engine_used": type(self.search_engine).__name__,
                "explanation": explanation
            }
        )
    
    def _fallback_response(self, query: str, error: str, start_time: float) -> RAGResponse:
        """Fallback response when RAG processing fails"""
        
        # Try simple search as fallback
        try:
            results = self.search_engine.search(query, limit=3, search_type="auto")
            
            if results:
                answer = f"RAG processing fejlede, men fandt {len(results)} dokumenter via simpel søgning. Se dokumentlisten for relevante resultater."
                confidence = 0.3
            else:
                answer = "RAG processing fejlede og ingen dokumenter blev fundet."
                confidence = 0.1
                
        except Exception:
            results = []
            answer = f"Både RAG processing og fallback søgning fejlede. Fejl: {error}"
            confidence = 0.0
        
        return RAGResponse(
            answer=answer,
            sources=results,
            confidence=confidence,
            reasoning_path=[f"RAG processing failed: {error}", "Fallback to simple search"],
            multihop_used=False,
            document_count=len(results),
            response_time=time.time() - start_time,
            query_complexity="UNKNOWN",
            decomposition_used=False,
            metadata={"error": error, "fallback_used": True}
        ) 