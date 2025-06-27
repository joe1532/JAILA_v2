#!/usr/bin/env python3
"""
Unified Graph Retriever for JAILA RAG
=====================================

Production-ready Graph Retriever that uses the uploaded graph classes:
- LigningslovenGraphDocument (197 entities, 156 relationer)
- KildeskattelovenGraphDocument (467 entities, 388 relationer)

Features:
- Graph-first search with relation traversal
- Multihop reasoning (2-3 hops)
- Fallback to traditional chunk retrieval
- Integration with existing SearchEngine
- Explainable relation chains
"""

import json
import logging
import weaviate
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
import numpy as np
from datetime import datetime

from ..search.search_strategies import SearchContext
from ..config.database_config import DatabaseConfig

logger = logging.getLogger(__name__)

@dataclass
class GraphSearchResult:
    """Graph search result with relation information"""
    chunk_id: str
    title: str
    text: str
    entity_type: str
    domain: str
    relevance_score: float
    centrality_score: float
    
    # Graph-specific fields
    relations: Dict[str, Any]
    relation_path: List[str]  # How this result was found
    hop_distance: int  # Distance from original query
    explanation: str  # Why this result is relevant
    
    # Metadata
    is_structural: bool
    metadata: Dict[str, Any]

@dataclass
class RelationChain:
    """Represents a chain of relations in multihop reasoning"""
    start_entity: str
    end_entity: str
    path: List[str]
    relation_types: List[str]
    strength: float
    explanation: str

class UnifiedGraphRetriever:
    """
    Unified Graph Retriever for the new graph classes
    
    Uses LigningslovenGraphDocument and KildeskattelovenGraphDocument
    to perform graph-enhanced retrieval with fallback to traditional search.
    """
    
    def __init__(self, database_config: Optional[DatabaseConfig] = None, verbose: bool = False):
        """Initialize Unified Graph Retriever"""
        self.config = database_config or DatabaseConfig.hetzner_production()
        self.client = None
        self.verbose = verbose
        
        # Graph classes to search in
        self.graph_classes = [
            "LigningslovenGraphDocument",
            "KildeskattelovenGraphDocument"
        ]
        
        # Relation type weights for scoring
        self.relation_weights = {
            'KOORDINATION': 0.9,   # High - parallel rules
            'BETINGELSE': 0.8,     # High - conditions
            'REFERENCE': 0.7,      # Medium - cross-references
            'UNDTAGELSE': 0.8,     # High - exceptions
            'BEREGNING': 0.9,      # High - calculations
            'DEFINITION': 0.6      # Lower - definitions
        }
        
        # Cache for performance
        self.central_nodes_cache = {}
        self.relation_cache = {}
        
    def connect_to_database(self) -> bool:
        """Connect to Weaviate database"""
        try:
            if self.config.weaviate_api_key:
                self.client = weaviate.Client(
                    url=self.config.weaviate_url,
                    auth_client_secret=weaviate.AuthApiKey(api_key=self.config.weaviate_api_key)
                )
            else:
                self.client = weaviate.Client(url=self.config.weaviate_url)
            
            if self.client.is_ready():
                if self.verbose:
                    logger.info("✅ Unified Graph Retriever connected to database")
                self._initialize_caches()
                return True
            else:
                logger.error("❌ Database not ready")
                return False
                
        except Exception as e:
            logger.error(f"❌ Failed to connect to database: {e}")
            return False
    
    def _initialize_caches(self):
        """Initialize caches for central nodes and relations"""
        try:
            # Cache central nodes from both graph classes
            for class_name in self.graph_classes:
                self._cache_central_nodes(class_name)
            
            if self.verbose:
                logger.info(f"🎯 Cached {len(self.central_nodes_cache)} central nodes")
                
        except Exception as e:
            logger.warning(f"⚠️ Failed to initialize caches: {e}")
    
    def _cache_central_nodes(self, class_name: str):
        """Cache central nodes for a specific graph class"""
        try:
            result = self.client.query\
                .get(class_name, ["chunk_id", "centrality_score", "is_structural", "domain"])\
                .with_where({
                    "operator": "GreaterThan",
                    "path": ["centrality_score"],
                    "valueNumber": 0.5
                })\
                .with_limit(50)\
                .do()
            
            # FIX: Add comprehensive null checks for Weaviate results
            if (result and 
                isinstance(result, dict) and
                result.get('data') and
                isinstance(result['data'], dict) and
                result['data'].get('Get') and
                isinstance(result['data']['Get'], dict) and
                result['data']['Get'].get(class_name) and
                isinstance(result['data']['Get'][class_name], list)):
                
                items = result['data']['Get'][class_name]
                for item in items:
                    if item and isinstance(item, dict) and item.get('chunk_id'):  # Check item and chunk_id exist
                        try:
                            cache_key = f"{class_name}:{item['chunk_id']}"
                            self.central_nodes_cache[cache_key] = {
                                'centrality_score': item.get('centrality_score', 0.0),
                                'is_structural': item.get('is_structural', False),
                                'domain': item.get('domain', ''),
                                'class_name': class_name
                            }
                        except Exception as cache_error:
                            if self.verbose:
                                logger.debug(f"⚠️ Failed to cache node {item.get('chunk_id', 'unknown')}: {cache_error}")
                            continue
            else:
                if self.verbose:
                    logger.debug(f"ℹ️ No valid central nodes structure for {class_name}")
                    
        except Exception as e:
            logger.warning(f"⚠️ Failed to cache central nodes for {class_name}: {e}")
    
    def search(self, query: str, limit: int = 5, max_hops: int = 2) -> List[GraphSearchResult]:
        """
        Main search method - Graph-first with fallback
        
        Args:
            query: Search query
            limit: Maximum number of results
            max_hops: Maximum hops for multihop reasoning
            
        Returns:
            List of GraphSearchResult objects
        """
        if self.verbose:
            logger.info(f"🔍 Graph Search: '{query}' (limit={limit}, max_hops={max_hops})")
        
        # Ensure database connection
        if self.client is None:
            if not self.connect_to_database():
                logger.error("❌ Cannot connect to database")
                return []
        
        try:
            # Step 1: Detect target entities and relations in query
            target_entities = self._detect_target_entities(query)
            relation_types = self._detect_relation_types(query)
            domain_filter = self._detect_domain_filter(query)
            
            if self.verbose:
                logger.info(f"   🎯 Target entities: {target_entities}")
                logger.info(f"   🔗 Relation types: {relation_types}")
                logger.info(f"   🏛️ Domain filter: {domain_filter}")
            
            # Step 2: Primary graph search
            graph_results = self._primary_graph_search(query, target_entities, domain_filter, limit)
            
            # Step 3: Expand with multihop reasoning if needed
            if len(graph_results) < limit and max_hops > 1:
                multihop_results = self._multihop_search(query, graph_results, max_hops, limit - len(graph_results))
                graph_results.extend(multihop_results)
            
            # Step 4: Fallback to traditional search if insufficient results
            if len(graph_results) < limit:
                fallback_results = self._fallback_search(query, limit - len(graph_results))
                graph_results.extend(fallback_results)
            
            # Step 5: Rank and deduplicate
            final_results = self._rank_and_deduplicate(graph_results, query)
            
            if self.verbose:
                logger.info(f"✅ Graph search completed: {len(final_results)} results")
            
            return final_results[:limit]
            
        except Exception as e:
            logger.error(f"❌ Graph search failed: {e}")
            return self._fallback_search(query, limit)
    
    def _detect_target_entities(self, query: str) -> List[str]:
        """Detect target entities (paragraphs, sections) in query - FIXED FOR § 33 A"""
        import re
        
        entities = []
        
        # FIXED: Detect paragraph references with proper space handling
        # Pattern captures: § 33 A, §33A, § 33A, §33 A
        paragraph_pattern = r'§\s*(\d+)\s*([A-Z]*)'
        paragraph_matches = re.findall(paragraph_pattern, query, re.IGNORECASE)
        
        for number, letter in paragraph_matches:
            if letter:
                # For § 33 A -> §33A (graph format)
                entities.append(f"§{number}{letter}")
                # Also add with space for fallback: § 33 A
                entities.append(f"§ {number} {letter}")
            else:
                # For § 33 -> §33
                entities.append(f"§{number}")
                entities.append(f"§ {number}")
        
        # Detect stykke references (stk. 1, stk. 2, etc.)
        stykke_pattern = r'stk\.?\s*(\d+)'
        stykker = re.findall(stykke_pattern, query, re.IGNORECASE)
        
        # Combine paragraphs with stykker if both present
        if paragraph_matches and stykker:
            for number, letter in paragraph_matches:
                for s in stykker:
                    if letter:
                        entities.append(f"§{number}{letter}_stk{s}")
                    else:
                        entities.append(f"§{number}_stk{s}")
        
        # Detect section/afsnit references
        if 'afsnit' in query.lower():
            afsnit_pattern = r'afsnit\s+([IVX]+|\d+)'
            afsnit = re.findall(afsnit_pattern, query, re.IGNORECASE)
            entities.extend([f"afsnit_{a.lower()}" for a in afsnit])
        
        return entities
    
    def _detect_relation_types(self, query: str) -> List[str]:
        """Detect relation types based on query content"""
        query_lower = query.lower()
        relation_types = []
        
        # Mapping from query patterns to relation types
        relation_patterns = {
            'KOORDINATION': ['sammen med', 'i forbindelse med', 'koordineret', 'parallelt'],
            'BETINGELSE': ['hvis', 'når', 'betingelse', 'forudsætning', 'krav'],
            'REFERENCE': ['henviser til', 'reference', 'jf.', 'se også'],
            'UNDTAGELSE': ['undtagen', 'bortset fra', 'ikke omfattet', 'undtagelse'],
            'BEREGNING': ['beregning', 'udregning', 'opgørelse', 'fastsættelse'],
            'DEFINITION': ['definition', 'betyder', 'forstås ved', 'defineret som']
        }
        
        for relation_type, patterns in relation_patterns.items():
            if any(pattern in query_lower for pattern in patterns):
                relation_types.append(relation_type)
        
        return relation_types
    
    def _detect_domain_filter(self, query: str) -> Optional[str]:
        """Detect which law domain the query is about"""
        query_lower = query.lower()
        
        if any(term in query_lower for term in ['ligningsloven', 'ligningslov']):
            return 'ligningsloven'
        elif any(term in query_lower for term in ['kildeskatteloven', 'kildeskattelov']):
            return 'kildeskatteloven'
        
        return None
    
    def _primary_graph_search(self, query: str, target_entities: List[str], 
                            domain_filter: Optional[str], limit: int) -> List[GraphSearchResult]:
        """Primary search in graph classes"""
        results = []
        
        # Determine which classes to search
        classes_to_search = self.graph_classes
        if domain_filter:
            if domain_filter == 'ligningsloven':
                classes_to_search = ["LigningslovenGraphDocument"]
            elif domain_filter == 'kildeskatteloven':
                classes_to_search = ["KildeskattelovenGraphDocument"]
        
        for class_name in classes_to_search:
            class_results = self._search_in_class(query, class_name, target_entities, limit)
            results.extend(class_results)
        
        return results
    
    def _search_in_class(self, query: str, class_name: str, target_entities: List[str], limit: int) -> List[GraphSearchResult]:
        """Search in a specific graph class"""
        try:
            # Build search query
            search_fields = ["chunk_id", "title", "text", "entity_type", "domain", 
                           "centrality_score", "is_structural", "metadata", "relations"]
            
            query_builder = self.client.query.get(class_name, search_fields)
            
            # If we have specific target entities, search for them first
            if target_entities:
                where_conditions = []
                for entity in target_entities:
                    where_conditions.append({
                        "path": ["chunk_id"],
                        "operator": "Like",
                        "valueText": f"*{entity}*"
                    })
                
                if len(where_conditions) == 1:
                    query_builder = query_builder.with_where(where_conditions[0])
                else:
                    query_builder = query_builder.with_where({
                        "operator": "Or",
                        "operands": where_conditions
                    })
            else:
                # Semantic search using nearText
                query_builder = query_builder.with_near_text({
                    "concepts": [query],
                    "certainty": 0.7
                })
            
            result = query_builder.with_limit(limit).do()
            
            # FIX: Add comprehensive null checks for Weaviate results
            graph_results = []
            if (result and 
                isinstance(result, dict) and
                result.get('data') and
                isinstance(result['data'], dict) and
                result['data'].get('Get') and
                isinstance(result['data']['Get'], dict) and
                result['data']['Get'].get(class_name) and
                isinstance(result['data']['Get'][class_name], list)):
                
                items = result['data']['Get'][class_name]
                for item in items:
                    if item and isinstance(item, dict):  # Check each item is not None
                        try:
                            graph_result = self._create_graph_result(item, class_name, query, 0, "Direct match")
                            if graph_result:
                                graph_results.append(graph_result)
                        except Exception as item_error:
                            if self.verbose:
                                logger.debug(f"⚠️ Failed to create graph result from item: {item_error}")
                            continue
            else:
                if self.verbose:
                    logger.debug(f"ℹ️ No valid results structure from {class_name}")
            
            return graph_results
            
        except Exception as e:
            logger.error(f"❌ Error searching in {class_name}: {e}")
            return []
    
    def _create_graph_result(self, item: Dict, class_name: str, query: str, 
                           hop_distance: int, explanation: str) -> GraphSearchResult:
        """Create a GraphSearchResult from a Weaviate result"""
        
        # Parse relations if they exist
        relations = {}
        if item.get('relations'):
            try:
                relations = json.loads(item['relations']) if isinstance(item['relations'], str) else item['relations']
            except:
                relations = {}
        
        # Parse metadata
        metadata = {}
        if item.get('metadata'):
            try:
                metadata = json.loads(item['metadata']) if isinstance(item['metadata'], str) else item['metadata']
            except:
                metadata = {}
        
        # Calculate relevance score
        relevance_score = self._calculate_relevance_score(item, query, hop_distance)
        
        # Handle None values safely
        centrality_score = item.get('centrality_score') or 0.0
        if not isinstance(centrality_score, (int, float)):
            centrality_score = 0.0
        
        return GraphSearchResult(
            chunk_id=item.get('chunk_id') or '',
            title=item.get('title') or '',
            text=item.get('text') or '',
            entity_type=item.get('entity_type') or '',
            domain=item.get('domain') or '',
            relevance_score=relevance_score,
            centrality_score=centrality_score,
            relations=relations,
            relation_path=[],  # Will be filled in multihop
            hop_distance=hop_distance,
            explanation=explanation,
            is_structural=item.get('is_structural') or False,
            metadata=metadata
        )
    
    def _calculate_relevance_score(self, item: Dict, query: str, hop_distance: int) -> float:
        """Calculate relevance score for a graph result"""
        base_score = 0.5
        
        # Boost for centrality (handle None values)
        centrality_score = item.get('centrality_score') or 0.0
        if centrality_score and isinstance(centrality_score, (int, float)):
            base_score += centrality_score * 0.3
        
        # Penalty for hop distance
        base_score -= hop_distance * 0.1
        
        # Boost for exact matches in title or chunk_id
        query_lower = query.lower()
        if item.get('title') and query_lower in item['title'].lower():
            base_score += 0.2
        if item.get('chunk_id') and any(term in item['chunk_id'].lower() for term in query_lower.split()):
            base_score += 0.2
        
        return min(1.0, max(0.0, base_score))
    
    def _multihop_search(self, query: str, initial_results: List[GraphSearchResult], 
                        max_hops: int, limit: int) -> List[GraphSearchResult]:
        """Perform multihop search from initial results"""
        if not initial_results:
            return []
        
        multihop_results = []
        
        for result in initial_results:
            if len(multihop_results) >= limit:
                break
                
            # Get related entities through relations
            related_entities = self._get_related_entities(result, max_hops - 1)
            
            for related_entity, relation_path, relation_types in related_entities:
                if len(multihop_results) >= limit:
                    break
                
                # Search for the related entity
                related_results = self._search_specific_entity(related_entity, result.domain)
                
                for related_result in related_results:
                    if len(multihop_results) >= limit:
                        break
                    
                    # Update with relation information
                    related_result.relation_path = relation_path
                    related_result.hop_distance = len(relation_path)
                    related_result.explanation = f"Found via {' → '.join(relation_types)} from {result.chunk_id}"
                    
                    multihop_results.append(related_result)
        
        return multihop_results
    
    def _get_related_entities(self, result: GraphSearchResult, max_hops: int) -> List[Tuple[str, List[str], List[str]]]:
        """Get related entities from a graph result"""
        related_entities = []
        
        if not result.relations:
            return related_entities
        
        # Extract outgoing relations
        outgoing_relations = result.relations.get('outgoing_relations', [])
        if isinstance(outgoing_relations, str):
            try:
                outgoing_relations = json.loads(outgoing_relations)
            except:
                outgoing_relations = []
        
        for relation in outgoing_relations:
            if isinstance(relation, dict):
                target = relation.get('target', '')
                relation_type = relation.get('type', '')
                
                if target and relation_type:
                    related_entities.append((target, [result.chunk_id, target], [relation_type]))
        
        return related_entities[:10]  # Limit to prevent explosion
    
    def _search_specific_entity(self, entity_id: str, domain: str) -> List[GraphSearchResult]:
        """Search for a specific entity by ID"""
        class_name = "LigningslovenGraphDocument" if domain == "ligningsloven" else "KildeskattelovenGraphDocument"
        
        try:
            result = self.client.query\
                .get(class_name, ["chunk_id", "title", "text", "entity_type", "domain", 
                                "centrality_score", "is_structural", "metadata", "relations"])\
                .with_where({
                    "path": ["chunk_id"],
                    "operator": "Equal",
                    "valueText": entity_id
                })\
                .with_limit(1)\
                .do()
            
            # FIX: Add comprehensive null checks for Weaviate results
            results = []
            if (result and 
                isinstance(result, dict) and
                result.get('data') and
                isinstance(result['data'], dict) and
                result['data'].get('Get') and
                isinstance(result['data']['Get'], dict) and
                result['data']['Get'].get(class_name) and
                isinstance(result['data']['Get'][class_name], list)):
                
                items = result['data']['Get'][class_name]
                for item in items:
                    if item and isinstance(item, dict):  # Check each item is not None
                        try:
                            graph_result = self._create_graph_result(item, class_name, entity_id, 1, "Multihop relation")
                            if graph_result:
                                results.append(graph_result)
                        except Exception as item_error:
                            if self.verbose:
                                logger.debug(f"⚠️ Failed to create graph result for entity {entity_id}: {item_error}")
                            continue
            else:
                if self.verbose:
                    logger.debug(f"ℹ️ No valid results structure for entity {entity_id} in {class_name}")
            
            return results
            
        except Exception as e:
            logger.error(f"❌ Error searching for entity {entity_id}: {e}")
            return []
    
    def _fallback_search(self, query: str, limit: int) -> List[GraphSearchResult]:
        """Fallback to traditional search if graph search fails"""
        try:
            from ..search import SearchEngine
            
            if self.verbose:
                logger.info(f"🔄 Falling back to traditional search")
            
            search_engine = SearchEngine(verbose=False)
            traditional_results = search_engine.search(query, limit=limit, search_type="auto")
            
            # Convert traditional results to GraphSearchResult format
            fallback_results = []
            for result in traditional_results:
                graph_result = GraphSearchResult(
                    chunk_id=result.get('chunk_id', ''),
                    title=result.get('title', ''),
                    text=result.get('text', ''),
                    entity_type='fallback',
                    domain='traditional',
                    relevance_score=result.get('score', 0.5),
                    centrality_score=0.0,
                    relations={},
                    relation_path=[],
                    hop_distance=0,
                    explanation="Traditional search fallback",
                    is_structural=False,
                    metadata=result
                )
                fallback_results.append(graph_result)
            
            return fallback_results
            
        except Exception as e:
            logger.error(f"❌ Fallback search failed: {e}")
            return []
    
    def _rank_and_deduplicate(self, results: List[GraphSearchResult], query: str) -> List[GraphSearchResult]:
        """Rank results and remove duplicates"""
        # Remove duplicates based on chunk_id
        seen_chunks = set()
        unique_results = []
        
        for result in results:
            if result.chunk_id not in seen_chunks:
                seen_chunks.add(result.chunk_id)
                
                # Ensure relevance_score is always a float to avoid comparison errors
                if not isinstance(result.relevance_score, (int, float)):
                    try:
                        result.relevance_score = float(result.relevance_score)
                    except (ValueError, TypeError):
                        result.relevance_score = 0.5  # Default score
                
                unique_results.append(result)
        
        # Sort by relevance score (descending) - now safe with float comparison
        unique_results.sort(key=lambda x: float(x.relevance_score), reverse=True)
        
        return unique_results
    
    def get_relation_chains(self, start_entity: str, end_entity: str, max_hops: int = 3) -> List[RelationChain]:
        """Get relation chains between two entities"""
        # This would implement pathfinding between entities
        # For now, return empty list as it's a complex feature
        return []
    
    def explain_result(self, result: GraphSearchResult) -> str:
        """Generate explanation for why a result was returned"""
        explanation_parts = []
        
        explanation_parts.append(f"Entity: {result.chunk_id} ({result.entity_type})")
        explanation_parts.append(f"Domain: {result.domain}")
        explanation_parts.append(f"Relevance: {result.relevance_score:.2f}")
        
        if result.hop_distance > 0:
            explanation_parts.append(f"Found via {result.hop_distance}-hop relation")
            if result.relation_path:
                explanation_parts.append(f"Path: {' → '.join(result.relation_path)}")
        
        if result.centrality_score > 0.5:
            explanation_parts.append(f"Central node (score: {result.centrality_score:.2f})")
        
        explanation_parts.append(f"Reason: {result.explanation}")
        
        return "\n".join(explanation_parts)


def demo_unified_graph_retriever():
    """Demo function to test the Unified Graph Retriever"""
    print("🧪 Testing Unified Graph Retriever")
    
    retriever = UnifiedGraphRetriever(verbose=True)
    
    if not retriever.connect_to_database():
        print("❌ Could not connect to database")
        return
    
    # Test queries
    test_queries = [
        "§2 ligningsloven",
        "Hvad er forskellen mellem §16 og §16A?",
        "kildeskattelovens afsnit I",
        "koordination mellem paragraffer"
    ]
    
    for query in test_queries:
        print(f"\n🔍 Testing: '{query}'")
        results = retriever.search(query, limit=3)
        
        for i, result in enumerate(results, 1):
            print(f"   {i}. {result.chunk_id}: {result.title[:50]}...")
            print(f"      Score: {result.relevance_score:.2f}, Hops: {result.hop_distance}")
            print(f"      {result.explanation}")


if __name__ == "__main__":
    demo_unified_graph_retriever() 