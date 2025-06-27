#!/usr/bin/env python3
"""
Graph Relations Retriever - CORRECT ARCHITECTURE IMPLEMENTATION
==============================================================

DESIGN PRINCIPLE:
1. Graph = Relations discovery tool ONLY ("What should I be aware of?")
2. LegalDocuments = Content source ONLY ("What is the text?") 
3. Flow: Query → Graph Relations Discovery → Query Enrichment → LegalDocuments Search ONLY → Answer

Graph is NEVER used as data source, only for relationship discovery!
"""

import logging
import time
import re
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass

from .unified_graph_retriever import UnifiedGraphRetriever
from ..config.database_config import DatabaseConfig

logger = logging.getLogger(__name__)

@dataclass
class RelationsContext:
    """Context of relations discovered from graph"""
    relations: List[Dict[str, Any]]
    entities: List[str]
    domains: List[str]
    cross_law_refs: List[str]
    paragraph_refs: List[str]
    related_concepts: List[str]
    query_enrichment_terms: List[str]

@dataclass  
class LegalSearchResult:
    """Result from LegalDocuments search ONLY"""
    chunk_id: str
    title: str
    text: str
    score: float
    metadata: Dict[str, Any]
    source: str = "legal_documents_only"

class GraphRelationsRetriever:
    """
    CORRECT Graph Enhanced Search Architecture:
    1. Discover relations via graph (NO chunk mapping)
    2. Enrich query with relation context
    3. Search ONLY in LegalDocuments with enriched query
    4. Return LegalDocuments chunks ONLY + relation metadata
    
    Graph is NEVER used as data source!
    """
    
    def __init__(self, database_config: Optional[DatabaseConfig] = None, verbose: bool = False):
        self.config = database_config or DatabaseConfig.hetzner_production()
        self.verbose = verbose
        
        # Graph retriever for relations discovery ONLY
        self.graph_retriever = UnifiedGraphRetriever(database_config, verbose)
        
        # Statistics
        self.stats = {
            "total_queries": 0,
            "relations_discovered": 0,
            "query_enrichments": 0,
            "legal_results_returned": 0,
            "average_search_time": 0.0
        }
        
        logger.info("✅ Graph Relations Retriever initialized - CORRECT ARCHITECTURE")
    
    def search(self, query: str, limit: int = 10) -> Tuple[List[LegalSearchResult], Dict[str, Any]]:
        """
        CORRECT Graph Enhanced Search:
        1. Discover relations via graph (NO chunks)
        2. Enrich query with relation context
        3. Search ONLY in LegalDocuments
        4. Return LegalDocuments results + metadata
        """
        start_time = time.time()
        self.stats["total_queries"] += 1
        
        if self.verbose:
            logger.info(f"🔍 Graph Relations Enhanced Search: '{query}'")
        
        # Step 1: Discover Relations via Graph (NO CHUNKS)
        if self.verbose:
            logger.info("📊 Step 1: Graph Relations Discovery (NO chunk content)")
        relations_context = self._discover_relations(query)
        
        # Step 2: Enrich Query with Relations Context
        if self.verbose:
            logger.info("🧠 Step 2: Query Enrichment with Relations")
        enriched_query = self._enrich_query_with_relations(query, relations_context)
        
        # Step 3: Search ONLY in LegalDocuments
        if self.verbose:
            logger.info("📚 Step 3: Search ONLY in LegalDocuments")
        legal_results = self._search_legal_documents_only(enriched_query, limit)
        
        # Step 4: Prepare metadata with relations context
        search_time = time.time() - start_time
        metadata = {
            'original_query': query,
            'enriched_query': enriched_query,
            'relations_found': len(relations_context.relations),
            'relations_context': relations_context,
            'search_time': search_time,
            'source': 'graph_relations_enriched_legal_only',
            'legal_results_count': len(legal_results),
            'architecture': 'CORRECT_GRAPH_RELATIONS_ONLY'
        }
        
        # Update statistics
        self.stats["relations_discovered"] += len(relations_context.relations)
        self.stats["legal_results_returned"] += len(legal_results)
        self.stats["average_search_time"] = (
            (self.stats["average_search_time"] * (self.stats["total_queries"] - 1) + search_time) 
            / self.stats["total_queries"]
        )
        
        if self.verbose:
            logger.info(f"✅ Graph Relations Enhanced Search completed: {len(legal_results)} LegalDocuments results in {search_time:.3f}s")
        
        return legal_results, metadata
    
    def _discover_relations(self, query: str) -> RelationsContext:
        """
        Discover relations via graph - NO chunk mapping, ONLY relations
        """
        try:
            # Connect to graph database
            if not self.graph_retriever.connect_to_database():
                logger.warning("⚠️ Could not connect to graph database - using query as-is")
                return RelationsContext([], [], [], [], [], [], [])
            
            # Search graph for relations discovery ONLY
            graph_results = self.graph_retriever.search(query, limit=10, max_hops=2)
            
            relations_context = RelationsContext(
                relations=[],
                entities=[],
                domains=[],
                cross_law_refs=[],
                paragraph_refs=[],
                related_concepts=[],
                query_enrichment_terms=[]
            )
            
            if not graph_results:
                if self.verbose:
                    logger.info("ℹ️ No graph relations found - will use original query")
                return relations_context
            
            # Extract relation information (NOT chunk content!)
            for result in graph_results:
                # Extract entity and domain information
                entity_id = getattr(result, 'chunk_id', '') or getattr(result, 'id', '')
                domain = getattr(result, 'domain', '') or getattr(result, 'law_context', '')
                entity_type = getattr(result, 'entity_type', '')
                
                if entity_id:
                    relations_context.entities.append(entity_id)
                
                if domain and domain not in relations_context.domains:
                    relations_context.domains.append(domain)
                
                # Extract paragraph references for enrichment
                if '§' in entity_id:
                    if entity_id not in relations_context.paragraph_refs:
                        relations_context.paragraph_refs.append(entity_id)
                
                # Extract cross-law references
                if any(law in entity_id.lower() for law in ['kildeskatteloven', 'statsskatteloven', 'ejendomsavancebeskatning']):
                    if entity_id not in relations_context.cross_law_refs:
                        relations_context.cross_law_refs.append(entity_id)
                
                # Extract related concepts from entity types
                if entity_type and entity_type not in relations_context.related_concepts:
                    relations_context.related_concepts.append(entity_type)
                
                # Extract relation information if available
                if hasattr(result, 'relations') and result.relations:
                    for relation in result.relations:
                        if relation not in relations_context.relations:
                            relations_context.relations.append(relation)
            
            if self.verbose:
                logger.info(f"✅ Discovered relations: {len(relations_context.relations)} relations, "
                           f"{len(relations_context.entities)} entities, "
                           f"{len(relations_context.paragraph_refs)} paragraph refs")
            
            return relations_context
            
        except Exception as e:
            logger.warning(f"⚠️ Graph relations discovery failed: {e}")
            return RelationsContext([], [], [], [], [], [], [])
    
    def _enrich_query_with_relations(self, original_query: str, relations_context: RelationsContext) -> str:
        """
        Enrich query with relations context for better LegalDocuments search
        """
        # If no relations found, return original query
        if not any([
            relations_context.relations,
            relations_context.cross_law_refs,
            relations_context.paragraph_refs,
            relations_context.related_concepts
        ]):
            if self.verbose:
                logger.info("🔄 No relations found - using original query unchanged")
            return original_query
        
        enrichment_terms = []
        
        # Add related paragraph references (max 3 to avoid query bloat)
        if relations_context.paragraph_refs:
            for ref in relations_context.paragraph_refs[:3]:
                if ref not in original_query and ref not in enrichment_terms:
                    enrichment_terms.append(ref)
        
        # Add domain-specific terms based on detected domains
        domain_enrichment = {
            'ligningsloven': ['ligning', 'indkomst'],
            'kildeskatteloven': ['kildeskatte', 'indeholdelse'], 
            'international': ['udlandslempelse', 'dobbeltbeskatning'],
            'arbejde': ['løn', 'ansættelse'],
            'erhverv': ['virksomhed', 'drift']
        }
        
        for domain in relations_context.domains:
            domain_lower = domain.lower()
            if domain_lower in domain_enrichment:
                for term in domain_enrichment[domain_lower][:2]:
                    if term not in original_query.lower() and term not in enrichment_terms:
                        enrichment_terms.append(term)
        
        # Create enriched query
        if enrichment_terms:
            # Limit enrichment terms to avoid query explosion
            selected_terms = enrichment_terms[:5]
            enriched_query = f"{original_query} {' '.join(selected_terms)}"
            
            if self.verbose:
                logger.info(f"✅ Query enriched: '{original_query}' → '{enriched_query}'")
            
            self.stats["query_enrichments"] += 1
            return enriched_query
        else:
            return original_query
    
    def _search_legal_documents_only(self, enriched_query: str, limit: int) -> List[LegalSearchResult]:
        """
        Search ONLY in LegalDocuments database classes
        
        This is the ONLY source of actual content in the correct architecture.
        Graph is never used as a data source.
        """
        try:
            # Use the existing search system to search LegalDocuments
            from ..simple_rag import SimpleRAG, RAGConfig
            
            # Create a simple RAG instance for legal documents search
            rag_config = RAGConfig(verbose=self.verbose, search_type="auto")
            simple_rag = SimpleRAG(rag_config)
            
            # Perform search in LegalDocuments
            search_results = simple_rag.search_engine.search(
                enriched_query, 
                limit=limit,
                search_type="auto"
            )
            
            # Convert to LegalSearchResult format
            legal_results = []
            for result in search_results:
                legal_result = LegalSearchResult(
                    chunk_id=result.get('chunk_id', ''),
                    title=result.get('title', ''),
                    text=result.get('text', ''),
                    score=result.get('score', 0.0),
                    metadata={
                        **result,
                        'search_query': enriched_query,
                        'data_source': 'legal_documents_only'
                    }
                )
                legal_results.append(legal_result)
            
            if self.verbose:
                logger.info(f"✅ LegalDocuments search found {len(legal_results)} results")
                for i, result in enumerate(legal_results[:3], 1):
                    logger.info(f"   {i}. {result.chunk_id}: {result.title[:50]}... (score: {result.score:.3f})")
            
            return legal_results
            
        except Exception as e:
            logger.error(f"❌ LegalDocuments search failed: {e}")
            return []
    
    def get_stats(self) -> Dict[str, Any]:
        """Get retrieval statistics"""
        return self.stats.copy()
    
    def reset_stats(self):
        """Reset statistics"""
        self.stats = {
            "total_queries": 0,
            "relations_discovered": 0,
            "query_enrichments": 0,
            "legal_results_returned": 0,
            "average_search_time": 0.0
        } 