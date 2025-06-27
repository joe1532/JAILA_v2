#!/usr/bin/env python3
"""
AI-Enhanced Graph Relations Retriever
=====================================

Combines static graph relations with AI-discovered relations for enhanced query enrichment.

CORRECT ARCHITECTURE:
1. Graph (static) = Relations discovery tool ("What should I be aware of?")
2. AI Discovery (dynamic) = Continuous relation learning 
3. LegalDocuments = Content source ("What is the text?")
4. Flow: Combined relations → Query enrichment → Search LegalDocuments ONLY

Integration with AI Discovery System from ai_discovery_implementation.py
"""

import logging
import time
import json
from typing import List, Dict, Any, Optional, Tuple, Set
from dataclasses import dataclass, asdict
from datetime import datetime
from enum import Enum

from .graph_relations_retriever import GraphRelationsRetriever, RelationsContext, LegalSearchResult
from core.search import SearchEngine
from ..config.database_config import DatabaseConfig

logger = logging.getLogger(__name__)

class DiscoveryTrigger(Enum):
    """Discovery trigger types from ai_discovery_implementation.py"""
    SCHEDULED = "scheduled"
    NEW_LAW_UPLOAD = "new_law_upload"
    LOW_CONFIDENCE = "low_confidence"
    MANUAL_REQUEST = "manual_request"
    BATCH_THRESHOLD = "batch_threshold"

@dataclass
class AIDiscoveredRelation:
    """AI-discovered relation structure"""
    source_entity: str
    target_entity: str
    relation_type: str
    confidence: float
    ai_reasoning: str
    discovery_trigger: str
    discovered_at: datetime
    usage_count: int = 0
    validated: bool = False

@dataclass
class EnhancedRelationsContext:
    """Enhanced context combining static and AI-discovered relations"""
    # Static relations (from graph)
    static_relations: List[str]
    static_entities: List[str]
    static_domains: List[str]
    static_paragraph_refs: List[str]
    static_cross_law_refs: List[str]
    static_related_concepts: List[str]
    
    # AI-discovered relations (dynamic)
    ai_relations: List[AIDiscoveredRelation]
    ai_entities: List[str]
    ai_cross_law_patterns: List[str]
    ai_confidence_score: float
    
    # Combined enrichment terms
    combined_enrichment_terms: List[str]
    total_relation_count: int
    discovery_metadata: Dict[str, Any]

class AIDiscoveryManager:
    """
    Simplified AI Discovery Manager for integration
    Based on AIDiscoveryOrchestrator from ai_discovery_implementation.py
    """
    
    def __init__(self, storage_file: str = "ai_discovered_relations.json"):
        self.storage_file = storage_file
        self.discovered_relations: Dict[str, List[AIDiscoveredRelation]] = {}
        self.discovery_queue: List[Dict[str, Any]] = []
        self.processed_entities: Set[str] = set()
        self.min_confidence_threshold = 0.7
        
        # Load existing discovered relations
        self.load_discovered_relations()
        
        logger.info(f"✅ AI Discovery Manager initialized with {len(self.discovered_relations)} relation groups")
    
    def get_discovered_relations_for_query(self, query: str, entities: List[str]) -> List[AIDiscoveredRelation]:
        """Get AI-discovered relations relevant to the query"""
        relevant_relations = []
        
        # Check discovered relations for query entities
        for entity in entities:
            if entity in self.discovered_relations:
                for relation in self.discovered_relations[entity]:
                    if relation.confidence >= self.min_confidence_threshold:
                        relevant_relations.append(relation)
                        
                        # Increment usage count
                        relation.usage_count += 1
        
        # Also check for partial matches in query text
        query_lower = query.lower()
        for entity_key, relations in self.discovered_relations.items():
            if any(entity_key.lower() in query_lower for entity_key in [entity_key]):
                for relation in relations:
                    if (relation.confidence >= self.min_confidence_threshold and 
                        relation not in relevant_relations):
                        relevant_relations.append(relation)
                        relation.usage_count += 1
        
        return relevant_relations
    
    def should_trigger_discovery(self, query: str, confidence: float, entities: List[str]) -> bool:
        """Check if AI discovery should be triggered"""
        # Trigger on low confidence
        if confidence < 0.6:
            return True
        
        # Trigger if entities haven't been analyzed recently
        unprocessed_entities = [e for e in entities if e not in self.processed_entities]
        if unprocessed_entities:
            return True
        
        # Trigger on complex multi-entity queries
        if len(entities) > 2:
            return True
        
        return False
    
    def add_discovery_job(self, trigger: DiscoveryTrigger, entities: List[str], 
                         query: str = "", confidence: float = 0.0):
        """Add discovery job to queue"""
        job = {
            "trigger": trigger.value,
            "entities": entities,
            "query": query,
            "confidence": confidence,
            "created_at": datetime.now().isoformat(),
            "priority": 1 if trigger in [DiscoveryTrigger.LOW_CONFIDENCE, DiscoveryTrigger.MANUAL_REQUEST] else 2
        }
        
        self.discovery_queue.append(job)
        
        if len(self.discovery_queue) >= 5:  # Process when we have enough jobs
            self.process_discovery_queue_async()
        
        logger.info(f"📝 Added AI discovery job: {trigger.value} for {len(entities)} entities")
    
    def process_discovery_queue_async(self):
        """Process discovery queue asynchronously (simulated)"""
        # In a real implementation, this would run in background
        # For now, we simulate with mock discovered relations
        
        if not self.discovery_queue:
            return
        
        logger.info(f"🤖 Processing {len(self.discovery_queue)} AI discovery jobs...")
        
        # Mock AI discovery (in real implementation: call OpenAI API)
        for job in self.discovery_queue:
            mock_relations = self._mock_ai_discovery(job["entities"], job["query"])
            for relation in mock_relations:
                self._store_discovered_relation(relation)
        
        # Clear queue and update processed entities
        all_entities = set()
        for job in self.discovery_queue:
            all_entities.update(job["entities"])
        
        self.processed_entities.update(all_entities)
        self.discovery_queue.clear()
        
        # Save to disk
        self.save_discovered_relations()
        
        logger.info(f"✅ AI discovery batch completed - {len(all_entities)} entities processed")
    
    def _mock_ai_discovery(self, entities: List[str], query: str) -> List[AIDiscoveredRelation]:
        """AI discovery temporarily disabled for safety"""
        logger.info("⚠️ AI Discovery temporarily disabled for safety review")
        return []  # Return empty list - no AI discovery for now
    
    def _parse_ai_discovery_response(self, ai_response: str, entities: List[str]) -> List[Dict]:
        """Parse AI response to extract relations"""
        import json
        import re
        
        # Try to extract JSON from response
        json_pattern = r'\[.*?\]'
        json_matches = re.findall(json_pattern, ai_response, re.DOTALL)
        
        relations_data = []
        
        for json_str in json_matches:
            try:
                parsed_data = json.loads(json_str)
                if isinstance(parsed_data, list):
                    relations_data.extend(parsed_data)
            except json.JSONDecodeError:
                continue
        
        # If no JSON found, try pattern extraction
        if not relations_data:
            relations_data = self._extract_relations_from_text(ai_response, entities)
        
        return relations_data
    
    def _extract_relations_from_text(self, text: str, entities: List[str]) -> List[Dict]:
        """Extract relations from natural language response"""
        relations = []
        
        # Pattern for relation extraction
        patterns = [
            r'§\s*(\d+[A-Z]*)\s*.*?(\w+loven).*?(?:koordinerer|relaterer|supplerer|undtagelse).*?§\s*(\d+[A-Z]*)\s*.*?(\w+loven)',
            r'(\w+loven)\s*§\s*(\d+[A-Z]*).*?(?:sammen med|i forhold til|koordinerer med).*?(\w+loven)\s*§\s*(\d+[A-Z]*)',
        ]
        
        for pattern in patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                groups = match.groups()
                if len(groups) >= 4:
                    relations.append({
                        "source_entity": f"§{groups[0]}_{groups[1].lower()}",
                        "target_entity": f"§{groups[2]}_{groups[3].lower()}",
                        "relation_type": "COORDINATION",
                        "confidence": 0.75,
                        "legal_reasoning": "Pattern extracted from AI response"
                    })
        
        return relations
    
    def _fallback_pattern_discovery(self, entities: List[str], query: str) -> List[AIDiscoveredRelation]:
        """Enhanced fallback pattern discovery"""
        relations = []
        
        # Enhanced cross-law patterns
        cross_law_patterns = {
            "§33A": ["§1_kildeskatteloven", "§65_kildeskatteloven", "§7_kildeskatteloven"],
            "§16A": ["§65_kildeskatteloven", "§27_kildeskatteloven"],
            "§1_aktieavancebeskatningsloven": ["§16B_ligningsloven", "§3_personskatteloven"],
            "§1_kursgevinstloven": ["§16A_ligningsloven", "§4_personskatteloven"],
            "§1_kildeskatteloven": ["§2_ligningsloven", "§1_personskatteloven"],
            "§1_skatteforvaltningsloven": ["§5_ligningsloven", "§10_kildeskatteloven"]
        }
        
        for entity in entities:
            if entity in cross_law_patterns:
                for target in cross_law_patterns[entity]:
                    relations.append(AIDiscoveredRelation(
                        source_entity=entity,
                        target_entity=target,
                        relation_type="COORDINATION",
                        confidence=0.80,
                        ai_reasoning=f"Enhanced pattern match: {entity} coordinated with {target}",
                        discovery_trigger="enhanced_fallback",
                        discovered_at=datetime.now()
                    ))
        
        return relations
    
    def _store_discovered_relation(self, relation: AIDiscoveredRelation):
        """Store discovered relation"""
        source_key = relation.source_entity
        if source_key not in self.discovered_relations:
            self.discovered_relations[source_key] = []
        
        # Check for duplicates
        existing = [r for r in self.discovered_relations[source_key] 
                   if r.target_entity == relation.target_entity and r.relation_type == relation.relation_type]
        
        if not existing:
            self.discovered_relations[source_key].append(relation)
            logger.info(f"💾 Stored AI relation: {relation.source_entity} → {relation.target_entity} ({relation.confidence:.2f})")
    
    def load_discovered_relations(self):
        """Load discovered relations from storage"""
        try:
            with open(self.storage_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
                for source_entity, relations_data in data.items():
                    self.discovered_relations[source_entity] = []
                    for rel_data in relations_data:
                        relation = AIDiscoveredRelation(
                            source_entity=rel_data["source_entity"],
                            target_entity=rel_data["target_entity"],
                            relation_type=rel_data["relation_type"],
                            confidence=rel_data["confidence"],
                            ai_reasoning=rel_data["ai_reasoning"],
                            discovery_trigger=rel_data["discovery_trigger"],
                            discovered_at=datetime.fromisoformat(rel_data["discovered_at"]),
                            usage_count=rel_data.get("usage_count", 0),
                            validated=rel_data.get("validated", False)
                        )
                        self.discovered_relations[source_entity].append(relation)
                        
        except FileNotFoundError:
            logger.info("📁 No previous AI relations found - starting fresh")
        except Exception as e:
            logger.warning(f"⚠️ Failed to load AI relations: {e}")
    
    def save_discovered_relations(self):
        """Save discovered relations to storage"""
        try:
            # Convert to serializable format
            data = {}
            for source_entity, relations in self.discovered_relations.items():
                data[source_entity] = [asdict(relation) for relation in relations]
                # Convert datetime to string
                for rel_data in data[source_entity]:
                    rel_data["discovered_at"] = rel_data["discovered_at"].isoformat()
            
            with open(self.storage_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
                
        except Exception as e:
            logger.warning(f"⚠️ Failed to save AI relations: {e}")

class AIEnhancedGraphRelationsRetriever:
    """
    AI-Enhanced Graph Relations Retriever
    
    Combines static graph relations with AI-discovered relations for superior query enrichment.
    Maintains CORRECT architecture: relations for enrichment ONLY, LegalDocuments for content.
    """
    
    def __init__(self, weaviate_client, verbose: bool = False):
        self.client = weaviate_client
        self.verbose = verbose
        
        # Create a simple database config wrapper for the weaviate client
        database_config = DatabaseConfig()
        
        # Initialize static relations retriever
        self.static_retriever = GraphRelationsRetriever(database_config, verbose=verbose)
        
        # Initialize AI discovery manager
        self.ai_discovery = AIDiscoveryManager()
        
        # Initialize search engine for LegalDocuments ONLY (using same interface as SimpleRAG)
        self.search_engine = SearchEngine(verbose=verbose)
        
        # Statistics
        self.stats = {
            "total_queries": 0,
            "ai_relations_used": 0,
            "static_relations_used": 0,
            "combined_enrichments": 0,
            "discovery_triggers": 0,
            "average_search_time": 0.0
        }
        
        logger.info("✅ AI-Enhanced Graph Relations Retriever initialized")
        logger.info(f"   Static relations: Available")
        logger.info(f"   AI relations: {len(self.ai_discovery.discovered_relations)} groups loaded")
    
    def search(self, query: str, limit: int = 10) -> Tuple[List[LegalSearchResult], Dict[str, Any]]:
        """
        Enhanced search with AI-discovered relations
        
        CORRECT ARCHITECTURE:
        1. Discover static + AI relations (NO content)
        2. Enrich query with combined relations
        3. Search ONLY in LegalDocuments
        4. Return LegalDocuments results + enhanced metadata
        """
        start_time = time.time()
        self.stats["total_queries"] += 1
        
        if self.verbose:
            logger.info(f"🔍 AI-Enhanced Graph Relations Search: '{query}'")
        
        # Step 1: Discover static relations
        static_context = self.static_retriever._discover_relations(query)
        
        # Step 2: Discover AI relations
        ai_relations = self.ai_discovery.get_discovered_relations_for_query(
            query, static_context.entities
        )
        
        # Step 3: Combine relations contexts
        enhanced_context = self._combine_relations_contexts(static_context, ai_relations)
        
        # Step 4: Enhanced query enrichment
        enriched_query = self._enhanced_query_enrichment(query, enhanced_context)
        
        # Step 5: Check if AI discovery should be triggered
        confidence = self._estimate_query_confidence(enhanced_context)
        if self.ai_discovery.should_trigger_discovery(query, confidence, enhanced_context.static_entities):
            self.ai_discovery.add_discovery_job(
                trigger=DiscoveryTrigger.LOW_CONFIDENCE,
                entities=enhanced_context.static_entities,
                query=query,
                confidence=confidence
            )
            self.stats["discovery_triggers"] += 1
        
        # Step 6: Search ONLY in LegalDocuments
        legal_results = self._search_legal_documents_only(enriched_query, limit)
        
        # Step 7: Prepare enhanced metadata
        search_time = time.time() - start_time
        metadata = self._create_enhanced_metadata(
            query, enriched_query, enhanced_context, legal_results, search_time
        )
        
        # Update statistics
        self._update_statistics(enhanced_context, search_time)
        
        if self.verbose:
            logger.info(f"✅ AI-Enhanced search completed: {len(legal_results)} results in {search_time:.3f}s")
            logger.info(f"   Static relations: {len(enhanced_context.static_relations)}")
            logger.info(f"   AI relations: {len(enhanced_context.ai_relations)}")
            logger.info(f"   Combined enrichment terms: {len(enhanced_context.combined_enrichment_terms)}")
        
        return legal_results, metadata
    
    def _combine_relations_contexts(self, static_context: RelationsContext, 
                                   ai_relations: List[AIDiscoveredRelation]) -> EnhancedRelationsContext:
        """Combine static and AI relations contexts"""
        
        # Extract AI entities and patterns
        ai_entities = []
        ai_cross_law_patterns = []
        
        for relation in ai_relations:
            if relation.source_entity not in ai_entities:
                ai_entities.append(relation.source_entity)
            if relation.target_entity not in ai_entities:
                ai_entities.append(relation.target_entity)
            
            # Detect cross-law patterns
            if any(law in relation.target_entity.lower() for law in ['kildeskatteloven', 'statsskatteloven']):
                pattern = f"{relation.source_entity} ↔ {relation.target_entity}"
                if pattern not in ai_cross_law_patterns:
                    ai_cross_law_patterns.append(pattern)
        
        # Calculate AI confidence score
        ai_confidence = sum(r.confidence for r in ai_relations) / max(len(ai_relations), 1)
        
        # Combine enrichment terms
        combined_terms = static_context.query_enrichment_terms.copy()
        
        # Add AI-derived enrichment terms
        for relation in ai_relations:
            # Extract enrichment terms from AI reasoning
            if "koordinerer" in relation.ai_reasoning.lower():
                combined_terms.extend(["koordination", "samspil"])
            if "udlandslempelse" in relation.ai_reasoning.lower():
                combined_terms.extend(["udlandslempelse", "international"])
            if "dobbeltbeskatning" in relation.ai_reasoning.lower():
                combined_terms.extend(["dobbeltbeskatning", "treaty"])
        
        # Remove duplicates
        combined_terms = list(set(combined_terms))
        
        return EnhancedRelationsContext(
            # Static relations
            static_relations=static_context.relations,
            static_entities=static_context.entities,
            static_domains=static_context.domains,
            static_paragraph_refs=static_context.paragraph_refs,
            static_cross_law_refs=static_context.cross_law_refs,
            static_related_concepts=static_context.related_concepts,
            
            # AI relations
            ai_relations=ai_relations,
            ai_entities=ai_entities,
            ai_cross_law_patterns=ai_cross_law_patterns,
            ai_confidence_score=ai_confidence,
            
            # Combined
            combined_enrichment_terms=combined_terms,
            total_relation_count=len(static_context.relations) + len(ai_relations),
            discovery_metadata={
                "static_relation_count": len(static_context.relations),
                "ai_relation_count": len(ai_relations),
                "highest_ai_confidence": max([r.confidence for r in ai_relations], default=0.0),
                "ai_patterns_found": len(ai_cross_law_patterns)
            }
        )
    
    def _enhanced_query_enrichment(self, original_query: str, context: EnhancedRelationsContext) -> str:
        """Enhanced query enrichment using both static and AI relations"""
        
        if not context.combined_enrichment_terms:
            return original_query
        
        # Use combined enrichment terms (max 5 to avoid query bloat)
        enrichment_terms = context.combined_enrichment_terms[:5]
        
        # Filter out terms already in query
        filtered_terms = [term for term in enrichment_terms if term.lower() not in original_query.lower()]
        
        if filtered_terms:
            enriched_query = f"{original_query} {' '.join(filtered_terms)}"
            if self.verbose:
                logger.info(f"✅ Enhanced query enrichment: '{original_query}' → '{enriched_query}'")
            return enriched_query
        else:
            return original_query
    
    def _search_legal_documents_only(self, enriched_query: str, limit: int) -> List[LegalSearchResult]:
        """Search ONLY in LegalDocuments with enriched query"""
        try:
            # Use search engine with same parameters as SimpleRAG
            results = self.search_engine.search(
                query=enriched_query,
                limit=limit,
                search_type="auto"  # Use same search_type as SimpleRAG default
            )
            
            # Convert to LegalSearchResult format
            legal_results = []
            for result in results:
                legal_result = LegalSearchResult(
                    chunk_id=result.get('chunk_id', ''),
                    title=result.get('title', ''),
                    text=result.get('text', ''),
                    score=result.get('score', 0.0),
                    metadata=result
                )
                legal_results.append(legal_result)
            
            return legal_results
            
        except Exception as e:
            logger.warning(f"⚠️ LegalDocuments search failed: {e}")
            return []
    
    def _estimate_query_confidence(self, context: EnhancedRelationsContext) -> float:
        """Estimate query confidence based on relations found"""
        base_confidence = 0.5
        
        # Boost for static relations
        if context.static_relations:
            base_confidence += 0.2
        
        # Boost for AI relations
        if context.ai_relations:
            base_confidence += 0.1 + (context.ai_confidence_score * 0.2)
        
        # Boost for paragraph references
        if context.static_paragraph_refs:
            base_confidence += 0.15
        
        # Boost for cross-law patterns
        if context.static_cross_law_refs or context.ai_cross_law_patterns:
            base_confidence += 0.1
        
        return min(base_confidence, 1.0)
    
    def _create_enhanced_metadata(self, original_query: str, enriched_query: str,
                                 context: EnhancedRelationsContext, results: List[LegalSearchResult],
                                 search_time: float) -> Dict[str, Any]:
        """Create enhanced metadata with both static and AI information"""
        return {
            'original_query': original_query,
            'enriched_query': enriched_query,
            'architecture': 'AI_ENHANCED_GRAPH_RELATIONS_ONLY',
            'static_relations_found': len(context.static_relations),
            'ai_relations_found': len(context.ai_relations),
            'total_relations': context.total_relation_count,
            'ai_confidence_score': context.ai_confidence_score,
            'combined_enrichment_terms': context.combined_enrichment_terms,
            'legal_results_count': len(results),
            'search_time': search_time,
            'discovery_metadata': context.discovery_metadata,
            'ai_patterns': context.ai_cross_law_patterns,
            'source': 'ai_enhanced_graph_relations_legal_only',
            'timestamp': time.time()
        }
    
    def _update_statistics(self, context: EnhancedRelationsContext, search_time: float):
        """Update retriever statistics"""
        if context.static_relations:
            self.stats["static_relations_used"] += 1
        if context.ai_relations:
            self.stats["ai_relations_used"] += 1
        if context.combined_enrichment_terms:
            self.stats["combined_enrichments"] += 1
        
        # Update average search time
        self.stats["average_search_time"] = (
            (self.stats["average_search_time"] * (self.stats["total_queries"] - 1) + search_time) 
            / self.stats["total_queries"]
        )
    
    def get_ai_discovery_stats(self) -> Dict[str, Any]:
        """Get AI discovery statistics"""
        total_ai_relations = sum(len(relations) for relations in self.ai_discovery.discovered_relations.values())
        
        return {
            'ai_relation_groups': len(self.ai_discovery.discovered_relations),
            'total_ai_relations': total_ai_relations,
            'processed_entities': len(self.ai_discovery.processed_entities),
            'discovery_queue_size': len(self.ai_discovery.discovery_queue),
            'min_confidence_threshold': self.ai_discovery.min_confidence_threshold,
            'usage_stats': self.stats
        }
    
    def force_ai_discovery(self, entities: List[str], query: str = ""):
        """Force AI discovery for specific entities (for testing/manual use)"""
        self.ai_discovery.add_discovery_job(
            trigger=DiscoveryTrigger.MANUAL_REQUEST,
            entities=entities,
            query=query
        )
        self.stats["discovery_triggers"] += 1
        
        logger.info(f"🔧 Forced AI discovery for {len(entities)} entities") 