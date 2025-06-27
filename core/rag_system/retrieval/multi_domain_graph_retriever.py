#!/usr/bin/env python3
"""
Multi-Domain Graph Retriever - Phase 8 Implementation
Enables cross-law reasoning between Ligningsloven and Kildeskatteloven
"""

from typing import List, Dict, Any, Optional, Set, Tuple
from dataclasses import dataclass
from enum import Enum
import json
import logging
import time

# Import existing components
from core.rag_system.retrieval.unified_graph_retriever import UnifiedGraphRetriever, GraphSearchResult
from core.rag_system.retrieval.enhanced_graph_retriever_v2 import EnhancedGraphRetrieverV2

# Import configuration loader
try:
    from core.rag_system.config.cross_law_config_loader import CrossLawConfigLoader
except ImportError:
    CrossLawConfigLoader = None

logger = logging.getLogger(__name__)

class CrossLawRelationType(Enum):
    """Types of relations between different laws"""
    COORDINATION = "COORDINATION"  # Laws work together (e.g., LGL §33A + KSL §1)
    REFERENCE = "REFERENCE"        # One law references another
    DEPENDENCY = "DEPENDENCY"      # One law depends on another's definitions
    CONFLICT = "CONFLICT"          # Potential conflicts between laws
    COMPLEMENT = "COMPLEMENT"      # Laws complement each other

@dataclass
class CrossLawRelation:
    """Represents a relation between entities in different laws"""
    source_law: str
    target_law: str
    source_entity: str
    target_entity: str
    relation_type: CrossLawRelationType
    strength: float
    explanation: str
    legal_basis: str

@dataclass
class MultiDomainSearchResult:
    """Enhanced search result with multi-domain information"""
    primary_result: GraphSearchResult
    cross_law_relations: List[CrossLawRelation]
    related_domains: List[str]
    reasoning_path: List[str]
    confidence_score: float
    explanation: str

class MultiDomainGraphRetriever:
    """
    Phase 8: Multi-Domain Graph Retriever
    
    Enables sophisticated reasoning across multiple legal domains:
    - Cross-law relation detection and traversal
    - Multi-domain query decomposition
    - Advanced path finding between laws
    - Conflict detection and resolution
    """
    
    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self.unified_retriever = UnifiedGraphRetriever(verbose=verbose)
        self.enhanced_retriever = EnhancedGraphRetrieverV2()
        
        # Cross-law relation mappings (to be populated)
        self.cross_law_relations: Dict[str, List[CrossLawRelation]] = {}
        self.domain_mappings: Dict[str, Set[str]] = {
            "ligningsloven": {"LigningslovenGraphDocument"},
            "kildeskatteloven": {"KildeskattelovenGraphDocument"}
        }
        
        # Initialize cross-law relations from persistent configuration
        self._load_cross_law_relations_from_config()
        
        if self.verbose:
            logger.info("🌐 Multi-Domain Graph Retriever initialized")
    
    def _load_cross_law_relations_from_config(self):
        """Load cross-law relations from persistent YAML configuration"""
        try:
            if CrossLawConfigLoader is None:
                if self.verbose:
                    logger.warning("⚠️ CrossLawConfigLoader not available, falling back to hardcoded relations")
                self._initialize_cross_law_relations()
                return
            
            # Load from configuration
            config_loader = CrossLawConfigLoader()
            relations = config_loader.get_cross_law_relations()
            
            if not relations:
                if self.verbose:
                    logger.warning("⚠️ No relations loaded from config, falling back to hardcoded relations")
                self._initialize_cross_law_relations()
                return
            
            # Organize by source entity for quick lookup
            self.cross_law_relations = {}
            for relation in relations:
                key = f"{relation.source_law}:{relation.source_entity}"
                if key not in self.cross_law_relations:
                    self.cross_law_relations[key] = []
                self.cross_law_relations[key].append(relation)
            
            if self.verbose:
                logger.info(f"✅ Loaded {len(relations)} cross-law relations from persistent configuration")
                
        except Exception as e:
            if self.verbose:
                logger.error(f"❌ Error loading from config: {e}, falling back to hardcoded relations")
            self._initialize_cross_law_relations()
    
    def _initialize_cross_law_relations(self):
        """Initialize known cross-law relations (fallback method)"""
        # Key cross-law relations based on legal analysis
        known_relations = [
            # Skattepligt + Udlandslempelse
            CrossLawRelation(
                source_law="kildeskatteloven",
                target_law="ligningsloven", 
                source_entity="§1",
                target_entity="§33A",
                relation_type=CrossLawRelationType.COORDINATION,
                strength=0.95,
                explanation="KSL §1 skattepligt koordinerer med LGL §33A udlandslempelse",
                legal_basis="Fuld skattepligt er forudsætning for udlandslempelse"
            ),
            
            # Udbytte + Kildeskat
            CrossLawRelation(
                source_law="ligningsloven",
                target_law="kildeskatteloven",
                source_entity="§16A", 
                target_entity="§65",
                relation_type=CrossLawRelationType.COORDINATION,
                strength=0.90,
                explanation="LGL §16A udbytte koordinerer med KSL §65 kildeskat",
                legal_basis="Udbyttebeskatning og kildeskat er koordinerede systemer"
            ),
            
            # Transfer Pricing koordination
            CrossLawRelation(
                source_law="ligningsloven",
                target_law="kildeskatteloven",
                source_entity="§2",
                target_entity="§2",
                relation_type=CrossLawRelationType.COORDINATION,
                strength=0.85,
                explanation="Transfer pricing regler koordinerer på tværs af love",
                legal_basis="Ensartet transfer pricing regulering"
            ),
            
            # Grænsegængere + Udlandslempelse
            CrossLawRelation(
                source_law="kildeskatteloven",
                target_law="ligningsloven",
                source_entity="§5A",
                target_entity="§33A",
                relation_type=CrossLawRelationType.COORDINATION,
                strength=0.92,
                explanation="KSL §5A grænsegængere kan anvende LGL §33A udlandslempelse",
                legal_basis="Grænsegængere med udenlandsk indkomst har ret til udlandslempelse"
            ),
            
            # Omvendt grænsegænger-relation
            CrossLawRelation(
                source_law="ligningsloven",
                target_law="kildeskatteloven",
                source_entity="§33A",
                target_entity="§5A",
                relation_type=CrossLawRelationType.COMPLEMENT,
                strength=0.92,
                explanation="LGL §33A udlandslempelse anvendes af KSL §5A grænsegængere",
                legal_basis="Udlandslempelse forhindrer dobbeltbeskatning for grænsegængere"
            ),
            
            # Udvidelse til alle grænsegænger-paragraffer
            CrossLawRelation(
                source_law="kildeskatteloven",
                target_law="ligningsloven",
                source_entity="§5B",
                target_entity="§33A",
                relation_type=CrossLawRelationType.COORDINATION,
                strength=0.90,
                explanation="KSL §5B grænsegængere kan anvende LGL §33A udlandslempelse",
                legal_basis="Grænsegængere med udenlandsk indkomst har ret til udlandslempelse"
            ),
            
            CrossLawRelation(
                source_law="kildeskatteloven",
                target_law="ligningsloven",
                source_entity="§5C",
                target_entity="§33A",
                relation_type=CrossLawRelationType.COORDINATION,
                strength=0.90,
                explanation="KSL §5C grænsegængere kan anvende LGL §33A udlandslempelse",
                legal_basis="Grænsegængere med udenlandsk indkomst har ret til udlandslempelse"
            ),
            
            CrossLawRelation(
                source_law="kildeskatteloven",
                target_law="ligningsloven",
                source_entity="§5D",
                target_entity="§33A",
                relation_type=CrossLawRelationType.COORDINATION,
                strength=0.90,
                explanation="KSL §5D grænsegængere kan anvende LGL §33A udlandslempelse",
                legal_basis="Grænsegængere med udenlandsk indkomst har ret til udlandslempelse"
            )
        ]
        
        # Organize by source entity for quick lookup
        for relation in known_relations:
            key = f"{relation.source_law}:{relation.source_entity}"
            if key not in self.cross_law_relations:
                self.cross_law_relations[key] = []
            self.cross_law_relations[key].append(relation)
        
        if self.verbose:
            logger.info(f"📋 Initialized {len(known_relations)} cross-law relations (fallback)")
    
    def multi_domain_search(self, query: str, max_results: int = 5, 
                           enable_cross_law: bool = True) -> List[MultiDomainSearchResult]:
        """
        Main multi-domain search method
        
        Args:
            query: Search query
            max_results: Maximum number of results
            enable_cross_law: Whether to include cross-law reasoning
            
        Returns:
            List of MultiDomainSearchResult objects
        """
        if self.verbose:
            logger.info(f"🌐 Multi-Domain Search: '{query}' (cross_law={enable_cross_law})")
        
        start_time = time.time()
        
        try:
            # Step 1: Primary search in both domains
            primary_results = self._primary_multi_domain_search(query, max_results)
            
            # Step 2: Cross-law enhancement (if enabled)
            if enable_cross_law and primary_results:
                enhanced_results = self._enhance_with_cross_law_relations(primary_results, query)
            else:
                enhanced_results = self._convert_to_multi_domain_results(primary_results)
            
            # Step 3: Multi-domain reasoning and path analysis
            final_results = self._apply_multi_domain_reasoning(enhanced_results, query)
            
            # Step 4: Ranking and deduplication
            ranked_results = self._rank_multi_domain_results(final_results, query)
            
            execution_time = time.time() - start_time
            
            if self.verbose:
                logger.info(f"✅ Multi-Domain Search completed: {len(ranked_results)} results in {execution_time:.2f}s")
            
            return ranked_results[:max_results]
            
        except Exception as e:
            logger.error(f"❌ Multi-domain search failed: {e}")
            return []
    
    def _primary_multi_domain_search(self, query: str, limit: int) -> List[GraphSearchResult]:
        """Step 1: Search in both Ligningsloven and Kildeskatteloven"""
        all_results = []
        
        # Search in unified retriever (covers both domains)
        unified_results = self.unified_retriever.search(query, limit=limit, max_hops=2)
        all_results.extend(unified_results)
        
        if self.verbose:
            logger.info(f"   📊 Primary search found {len(all_results)} results")
        
        return all_results
    
    def _enhance_with_cross_law_relations(self, primary_results: List[GraphSearchResult], 
                                        query: str) -> List[MultiDomainSearchResult]:
        """Step 2: Enhance results with cross-law relations"""
        enhanced_results = []
        
        for result in primary_results:
            # Find cross-law relations for this result
            cross_relations = self._find_cross_law_relations(result)
            
            # Create enhanced result
            enhanced_result = MultiDomainSearchResult(
                primary_result=result,
                cross_law_relations=cross_relations,
                related_domains=self._get_related_domains(result, cross_relations),
                reasoning_path=[result.chunk_id],
                confidence_score=result.relevance_score,
                explanation=f"Primary result from {getattr(result, 'domain', 'unknown')} domain"
            )
            
            enhanced_results.append(enhanced_result)
        
        if self.verbose:
            total_cross_relations = sum(len(r.cross_law_relations) for r in enhanced_results)
            logger.info(f"   🔗 Found {total_cross_relations} cross-law relations")
        
        return enhanced_results
    
    def _find_cross_law_relations(self, result: GraphSearchResult) -> List[CrossLawRelation]:
        """Find cross-law relations for a specific result"""
        relations = []
        
        # Get domain and entity info
        domain = getattr(result, 'domain', '')
        entity_id = result.chunk_id
        
        # Look up in cross-law relations
        lookup_key = f"{domain}:{entity_id}"
        if lookup_key in self.cross_law_relations:
            relations.extend(self.cross_law_relations[lookup_key])
        
        # Also check for partial matches (e.g., §33A matches §33A_stk1)
        for key, cross_relations in self.cross_law_relations.items():
            if entity_id in key or any(entity_id in cr.source_entity for cr in cross_relations):
                relations.extend(cross_relations)
        
        # Remove duplicates
        unique_relations = []
        seen = set()
        for relation in relations:
            relation_key = f"{relation.source_entity}->{relation.target_entity}"
            if relation_key not in seen:
                seen.add(relation_key)
                unique_relations.append(relation)
        
        return unique_relations
    
    def _get_related_domains(self, result: GraphSearchResult, 
                           cross_relations: List[CrossLawRelation]) -> List[str]:
        """Get all domains related to this result"""
        domains = set()
        
        # Add primary domain
        primary_domain = getattr(result, 'domain', '')
        if primary_domain:
            domains.add(primary_domain)
        
        # Add domains from cross-law relations
        for relation in cross_relations:
            domains.add(relation.source_law)
            domains.add(relation.target_law)
        
        return list(domains)
    
    def _convert_to_multi_domain_results(self, primary_results: List[GraphSearchResult]) -> List[MultiDomainSearchResult]:
        """Convert primary results to multi-domain format (when cross-law is disabled)"""
        return [
            MultiDomainSearchResult(
                primary_result=result,
                cross_law_relations=[],
                related_domains=[getattr(result, 'domain', 'unknown')],
                reasoning_path=[result.chunk_id],
                confidence_score=result.relevance_score,
                explanation=f"Single-domain result from {getattr(result, 'domain', 'unknown')}"
            )
            for result in primary_results
        ]
    
    def _apply_multi_domain_reasoning(self, enhanced_results: List[MultiDomainSearchResult], 
                                    query: str) -> List[MultiDomainSearchResult]:
        """Step 3: Apply multi-domain reasoning logic"""
        # For now, return as-is. This is where advanced reasoning would go
        # Future enhancements: conflict detection, path optimization, etc.
        return enhanced_results
    
    def _rank_multi_domain_results(self, results: List[MultiDomainSearchResult], 
                                 query: str) -> List[MultiDomainSearchResult]:
        """Step 4: Rank results by multi-domain relevance"""
        def calculate_multi_domain_score(result: MultiDomainSearchResult) -> float:
            base_score = result.confidence_score
            
            # Boost for cross-law relations
            cross_law_boost = len(result.cross_law_relations) * 0.1
            
            # Boost for multiple domains
            domain_boost = (len(result.related_domains) - 1) * 0.05
            
            return base_score + cross_law_boost + domain_boost
        
        # Sort by calculated score
        for result in results:
            result.confidence_score = calculate_multi_domain_score(result)
        
        return sorted(results, key=lambda x: x.confidence_score, reverse=True)
    
    def get_cross_law_analysis(self, entity_id: str, source_law: str) -> Dict[str, Any]:
        """Get detailed cross-law analysis for a specific entity"""
        analysis = {
            "entity_id": entity_id,
            "source_law": source_law,
            "cross_law_relations": [],
            "potential_conflicts": [],
            "coordination_points": []
        }
        
        # Find all cross-law relations for this entity
        lookup_key = f"{source_law}:{entity_id}"
        if lookup_key in self.cross_law_relations:
            analysis["cross_law_relations"] = self.cross_law_relations[lookup_key]
            
            # Categorize relations
            for relation in self.cross_law_relations[lookup_key]:
                if relation.relation_type == CrossLawRelationType.CONFLICT:
                    analysis["potential_conflicts"].append(relation)
                elif relation.relation_type == CrossLawRelationType.COORDINATION:
                    analysis["coordination_points"].append(relation)
        
        return analysis
    
    def test_multi_domain_functionality(self) -> Dict[str, Any]:
        """Test basic multi-domain functionality"""
        test_results = {
            "database_connection": False,
            "cross_law_relations": 0,
            "test_queries": []
        }
        
        try:
            # Test database connection
            if self.unified_retriever.connect_to_database():
                test_results["database_connection"] = True
            
            # Count cross-law relations
            total_relations = sum(len(relations) for relations in self.cross_law_relations.values())
            test_results["cross_law_relations"] = total_relations
            
            # Test sample queries
            test_queries = [
                "§33A udlandslempelse",
                "§1 skattepligt", 
                "§16A udbytte"
            ]
            
            for query in test_queries:
                try:
                    results = self.multi_domain_search(query, max_results=2, enable_cross_law=True)
                    test_results["test_queries"].append({
                        "query": query,
                        "results_count": len(results),
                        "has_cross_law": any(len(r.cross_law_relations) > 0 for r in results),
                        "status": "success"
                    })
                except Exception as e:
                    test_results["test_queries"].append({
                        "query": query,
                        "error": str(e),
                        "status": "failed"
                    })
            
            return test_results
            
        except Exception as e:
            logger.error(f"❌ Multi-domain test failed: {e}")
            test_results["error"] = str(e)
            return test_results 