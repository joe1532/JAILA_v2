#!/usr/bin/env python3
"""
Enhanced Graph Retriever for JAILA RAG
======================================

Advanced graph-based legal document retrieval with:
- 4-level granularity (§ → stk → nr → litra)
- Bidirectional relations with 6 juridical types
- LangChain GraphRetriever integration
- Multihop reasoning support

Integration with JAILA RAG Core System
Author: JAILA RAG Development Team
Date: December 2024
"""

import os
import re
import json
import logging
from typing import List, Dict, Any, Optional, Tuple, Set
from datetime import datetime
from dataclasses import dataclass
from enum import Enum

# Import existing JAILA RAG components
from ..search.search_strategies import SearchConfig
from ..llm.llm_manager import LLMManager

logger = logging.getLogger(__name__)

# =============================================================================
# 1. ENHANCED GRAPH STRUCTURES
# =============================================================================

class GranularityLevel(Enum):
    """Granularity levels for legal entities"""
    PARAGRAPH = 1    # § 15P
    STYKKE = 2      # § 15P, stk. 2 
    NUMMER = 3      # § 15P, stk. 2, nr. 1
    LITRA = 4       # § 15P, stk. 2, nr. 1, litra a

class RelationType(Enum):
    """Legal relation types with inverse pairs"""
    # Forward relations
    BETINGELSE = "BETINGELSE"         # "såfremt", "når", "hvis"
    UNDTAGELSE = "UNDTAGELSE"         # "jf. dog", "bortset fra"
    DEFINITION = "DEFINITION"         # "forstås ved", "anses for"
    BEREGNING = "BEREGNING"          # procent, kr-beløb, satser
    REFERENCE = "REFERENCE"          # "efter reglerne i", "jf."
    KOORDINATION = "KOORDINATION"    # parallelle bestemmelser
    
    # Inverse relations (auto-generated)
    AKTIVERET_AF = "AKTIVERET_AF"    # inverse of BETINGELSE
    UNDTAGER = "UNDTAGER"            # inverse of UNDTAGELSE
    DEFINERET_AF = "DEFINERET_AF"    # inverse of DEFINITION
    BEREGNET_AF = "BEREGNET_AF"      # inverse of BEREGNING
    REFERERET_AF = "REFERERET_AF"    # inverse of REFERENCE
    KOORDINERET_AF = "KOORDINERET_AF" # inverse of KOORDINATION
    
    # Special relations
    HIERARCHICAL = "HIERARCHICAL"    # parent-child in legal structure

@dataclass
class LegalEntity:
    """Legal entity with full granularity support"""
    id: str
    content: str
    law_name: str
    paragraph: str
    stykke: Optional[str] = None
    nummer: Optional[str] = None
    litra: Optional[str] = None
    entity_type: str = "paragraph"
    parent_paragraph: Optional[str] = None
    granularity_level: int = 1
    title: Optional[str] = None
    chapter: Optional[str] = None
    section: Optional[str] = None
    status: str = "gældende"
    embedding: Optional[List[float]] = None
    created_at: Optional[str] = None

@dataclass
class LegalRelation:
    """Legal relation with type and bidirectional support"""
    source: str
    target: str
    relation_type: RelationType
    strength: float
    confidence: float
    explanation: str
    law_context: str
    auto_generated: bool = False
    subtype: Optional[str] = None
    legal_context: Optional[str] = None

class EnhancedLegalGraph:
    """
    Enhanced legal knowledge graph with 4-level granularity and bidirectional relations
    """
    
    def __init__(self, law_name: str):
        self.law_name = law_name
        self.entities: Dict[str, LegalEntity] = {}
        self.relations: List[LegalRelation] = []
        self.hierarchical_relations: List[LegalRelation] = []
        self.metadata = {
            'created_at': datetime.now().isoformat(),
            'law_name': law_name,
            'enhanced_granularity': True,
            'version': '2.0',
            'bidirectional': True
        }
        
    def add_legal_entity(self, entity: LegalEntity):
        """Add legal entity to graph"""
        if entity.created_at is None:
            entity.created_at = datetime.now().isoformat()
            
        self.entities[entity.id] = entity
        
        # Queue hierarchical relations for later processing
        self._queue_hierarchical_relations(entity)
        
    def _queue_hierarchical_relations(self, entity: LegalEntity):
        """Queue hierarchical relations to be created after all entities are loaded"""
        if entity.entity_type in ['stykke', 'nummer', 'litra'] and entity.parent_paragraph:
            hierarchical_relation = LegalRelation(
                source=entity.parent_paragraph,
                target=entity.id,
                relation_type=RelationType.HIERARCHICAL,
                strength=1.0,
                confidence=1.0,
                explanation=f"Hierarkisk relation: {entity.parent_paragraph} indeholder {entity.id}",
                law_context=self.law_name,
                auto_generated=True,
                subtype=entity.entity_type
            )
            self.hierarchical_relations.append(hierarchical_relation)
            
        # Create relations between stykke and nummer within same paragraph
        if entity.entity_type == 'nummer' and entity.stykke and entity.paragraph:
            stk_id = f"§{entity.paragraph}, stk. {entity.stykke}"
            if stk_id != entity.parent_paragraph:  # Avoid duplicate
                hierarchical_relation = LegalRelation(
                    source=stk_id,
                    target=entity.id,
                    relation_type=RelationType.HIERARCHICAL,
                    strength=1.0,
                    confidence=1.0,
                    explanation=f"Hierarkisk relation: {stk_id} indeholder {entity.id}",
                    law_context=self.law_name,
                    auto_generated=True,
                    subtype='stk_to_nr'
                )
                self.hierarchical_relations.append(hierarchical_relation)
    
    def finalize_hierarchical_relations(self) -> int:
        """Finalize all queued hierarchical relations"""
        finalized_count = 0
        
        for relation in self.hierarchical_relations:
            # Only add if both source and target exist
            if relation.source in self.entities and relation.target in self.entities:
                self.relations.append(relation)
                finalized_count += 1
                
        return finalized_count
    
    def add_relation(self, relation: LegalRelation):
        """Add content relation to graph"""
        self.relations.append(relation)
        
        # Auto-generate inverse relation for bidirectional support
        if not relation.auto_generated and self._should_create_inverse(relation.relation_type):
            inverse_relation = self._create_inverse_relation(relation)
            if inverse_relation:
                self.relations.append(inverse_relation)
    
    def _should_create_inverse(self, relation_type: RelationType) -> bool:
        """Check if relation type should have inverse"""
        forward_types = {
            RelationType.BETINGELSE, RelationType.UNDTAGELSE, RelationType.DEFINITION,
            RelationType.BEREGNING, RelationType.REFERENCE, RelationType.KOORDINATION
        }
        return relation_type in forward_types
    
    def _create_inverse_relation(self, relation: LegalRelation) -> Optional[LegalRelation]:
        """Create inverse relation for bidirectional support"""
        inverse_mapping = {
            RelationType.BETINGELSE: RelationType.AKTIVERET_AF,
            RelationType.UNDTAGELSE: RelationType.UNDTAGER,
            RelationType.DEFINITION: RelationType.DEFINERET_AF,
            RelationType.BEREGNING: RelationType.BEREGNET_AF,
            RelationType.REFERENCE: RelationType.REFERERET_AF,
            RelationType.KOORDINATION: RelationType.KOORDINERET_AF
        }
        
        inverse_type = inverse_mapping.get(relation.relation_type)
        if not inverse_type:
            return None
            
        return LegalRelation(
            source=relation.target,
            target=relation.source,
            relation_type=inverse_type,
            strength=relation.strength,
            confidence=relation.confidence,
            explanation=f"Inverse: {relation.explanation}",
            law_context=relation.law_context,
            auto_generated=True,
            subtype=f"inverse_{relation.subtype}" if relation.subtype else "inverse"
        )
    
    def get_related_entities(self, entity_id: str, max_depth: int = 2, 
                           include_hierarchical: bool = True,
                           relation_types: Optional[List[RelationType]] = None) -> List[str]:
        """Find related entities up to specified depth"""
        related = set()
        to_explore = [(entity_id, 0)]
        explored = set()
        
        while to_explore:
            current_id, depth = to_explore.pop(0)
            if depth >= max_depth or current_id in explored:
                continue
                
            explored.add(current_id)
            
            # Find direct connections
            for relation in self.relations:
                # Skip hierarchical if not wanted
                if not include_hierarchical and relation.relation_type == RelationType.HIERARCHICAL:
                    continue
                    
                # Filter by relation types if specified
                if relation_types and relation.relation_type not in relation_types:
                    continue
                
                if relation.source == current_id and relation.target not in explored:
                    related.add(relation.target)
                    if depth + 1 < max_depth:
                        to_explore.append((relation.target, depth + 1))
                elif relation.target == current_id and relation.source not in explored:
                    related.add(relation.source)
                    if depth + 1 < max_depth:
                        to_explore.append((relation.source, depth + 1))
        
        return list(related)
    
    def get_entity_hierarchy(self, entity_id: str) -> Dict[str, Any]:
        """Get complete hierarchy for an entity"""
        if entity_id not in self.entities:
            return {}
            
        entity = self.entities[entity_id]
        hierarchy = {
            'entity': entity,
            'children': [],
            'siblings': [],
            'ancestors': []
        }
        
        # Find children (hierarchical relations going out)
        for relation in self.relations:
            if (relation.source == entity_id and 
                relation.relation_type == RelationType.HIERARCHICAL):
                hierarchy['children'].append(relation.target)
        
        # Find ancestors (hierarchical relations going in)
        for relation in self.relations:
            if (relation.target == entity_id and 
                relation.relation_type == RelationType.HIERARCHICAL):
                hierarchy['ancestors'].append(relation.source)
        
        return hierarchy
    
    def get_central_nodes(self, top_n: int = 10) -> List[Tuple[str, int]]:
        """Get most central nodes by relation count"""
        relation_counts = {}
        
        for relation in self.relations:
            relation_counts[relation.source] = relation_counts.get(relation.source, 0) + 1
            relation_counts[relation.target] = relation_counts.get(relation.target, 0) + 1
        
        # Sort by relation count
        sorted_nodes = sorted(relation_counts.items(), key=lambda x: x[1], reverse=True)
        return sorted_nodes[:top_n]
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get comprehensive graph statistics"""
        total_entities = len(self.entities)
        total_relations = len(self.relations)
        
        # Count by entity type
        entity_types = {}
        for entity in self.entities.values():
            entity_types[entity.entity_type] = entity_types.get(entity.entity_type, 0) + 1
        
        # Count by relation type  
        relation_types = {}
        hierarchical_count = 0
        content_relations = 0
        
        for relation in self.relations:
            rel_type = relation.relation_type.value
            relation_types[rel_type] = relation_types.get(rel_type, 0) + 1
            
            if relation.relation_type == RelationType.HIERARCHICAL:
                hierarchical_count += 1
            else:
                content_relations += 1
        
        return {
            'total_entities': total_entities,
            'total_relations': total_relations,
            'hierarchical_relations': hierarchical_count,
            'content_relations': content_relations,
            'entity_types': entity_types,
            'relation_types': relation_types,
            'law_name': self.law_name,
            'granularity_levels': len(set(e.granularity_level for e in self.entities.values())),
            'bidirectional_support': True
        }

# =============================================================================
# 2. GRANULARITY EXTRACTOR
# =============================================================================

class GranularityExtractor:
    """Extract 4-level granularity from legal documents"""
    
    def __init__(self):
        self.paragraph_pattern = re.compile(r'§\s*(\d+[A-ZÅ]*)')
        self.stykke_pattern = re.compile(r'stk\.\s*(\d+)')
        self.nummer_pattern = re.compile(r'nr\.\s*(\d+)')
        self.litra_pattern = re.compile(r'litra\s*([a-z])')
        
    def extract_hierarchy_from_text(self, text: str) -> Dict[str, Any]:
        """Extract hierarchical elements from text"""
        result = {
            'paragraph': None,
            'stykke': None, 
            'nummer': None,
            'litra': None,
            'entity_type': 'paragraph',
            'granularity_level': 1
        }
        
        # Extract paragraph
        para_match = self.paragraph_pattern.search(text)
        if para_match:
            result['paragraph'] = para_match.group(1)
        
        # Extract stykke
        stk_match = self.stykke_pattern.search(text)
        if stk_match:
            result['stykke'] = stk_match.group(1)
            result['entity_type'] = 'stykke'
            result['granularity_level'] = 2
        
        # Extract nummer
        nr_match = self.nummer_pattern.search(text)
        if nr_match:
            result['nummer'] = nr_match.group(1)
            result['entity_type'] = 'nummer'
            result['granularity_level'] = 3
        
        # Extract litra
        litra_match = self.litra_pattern.search(text)
        if litra_match:
            result['litra'] = litra_match.group(1)
            result['entity_type'] = 'litra'
            result['granularity_level'] = 4
        
        return result
    
    def build_entity_id(self, hierarchy: Dict[str, Any]) -> str:
        """Build complete entity ID from hierarchy"""
        parts = []
        
        if hierarchy.get('paragraph'):
            parts.append(f"§{hierarchy['paragraph']}")
            
        if hierarchy.get('stykke'):
            parts.append(f"stk. {hierarchy['stykke']}")
            
        if hierarchy.get('nummer'):
            parts.append(f"nr. {hierarchy['nummer']}")
        
        if hierarchy.get('litra'):
            parts.append(f"litra {hierarchy['litra']}")
        
        return ', '.join(parts) if parts else "Unknown"
    
    def determine_parent_paragraph(self, hierarchy: Dict[str, Any]) -> Optional[str]:
        """Determine parent paragraph for hierarchical relations"""
        if not hierarchy.get('paragraph'):
            return None
            
        paragraph = hierarchy['paragraph']
        entity_type = hierarchy.get('entity_type', 'paragraph')
        
        if entity_type == 'paragraph':
            return None
        elif entity_type == 'stykke':
            return f"§{paragraph}"
        elif entity_type == 'nummer':
            if hierarchy.get('stykke'):
                return f"§{paragraph}, stk. {hierarchy['stykke']}"
            else:
                return f"§{paragraph}"
        elif entity_type == 'litra':
            if hierarchy.get('nummer') and hierarchy.get('stykke'):
                return f"§{paragraph}, stk. {hierarchy['stykke']}, nr. {hierarchy['nummer']}"
            elif hierarchy.get('stykke'):
                return f"§{paragraph}, stk. {hierarchy['stykke']}"
            else:
                return f"§{paragraph}"
        
        return None

# =============================================================================
# 3. RELATION DETECTOR  
# =============================================================================

class RelationDetector:
    """Detect legal relations between entities"""
    
    def __init__(self):
        # Legal relation patterns
        self.relation_patterns = {
            RelationType.BETINGELSE: [
                r'såfremt\b', r'\bnår\b', r'\bhvis\b', r'i tilfælde af',
                r'under forudsætning af', r'forudsat at'
            ],
            RelationType.UNDTAGELSE: [
                r'jf\.\s*dog\b', r'bortset fra', r'undtaget', r'med undtagelse af',
                r'dog ikke', r'undtages'
            ],
            RelationType.DEFINITION: [
                r'forstås ved', r'anses for', r'defineres som', r'betyder',
                r'omfatter', r'skal forstås som'
            ],
            RelationType.BEREGNING: [
                r'\d+\s*%', r'\d+\s*kr\.?', r'\d+\.\d+\s*kr\.?', r'procent',
                r'beregnes som', r'udgør', r'mindst', r'højst', r'maksimum'
            ],
            RelationType.REFERENCE: [
                r'efter reglerne i', r'jf\.?\s*§', r'i henhold til', r'som nævnt i',
                r'som omhandlet i', r'henvises til'
            ],
            RelationType.KOORDINATION: [
                r'tilsvarende gælder', r'samme regler', r'parallelt med',
                r'på samme måde', r'lignende bestemmelser'
            ]
        }
    
    def detect_relations(self, source_entity: LegalEntity, 
                        target_entity: LegalEntity) -> List[LegalRelation]:
        """Detect relations between two entities"""
        relations = []
        
        # Analyze source content for relation patterns
        for relation_type, patterns in self.relation_patterns.items():
            for pattern in patterns:
                if re.search(pattern, source_entity.content, re.IGNORECASE):
                    # Check if target is mentioned in source
                    if self._mentions_target(source_entity.content, target_entity):
                        strength = self._calculate_relation_strength(
                            source_entity.content, pattern, target_entity)
                        
                        relation = LegalRelation(
                            source=source_entity.id,
                            target=target_entity.id,
                            relation_type=relation_type,
                            strength=strength,
                            confidence=0.8,
                            explanation=f"Detected {relation_type.value} via pattern: {pattern}",
                            law_context=source_entity.law_name,
                            legal_context=pattern
                        )
                        relations.append(relation)
        
        return relations
    
    def _mentions_target(self, content: str, target_entity: LegalEntity) -> bool:
        """Check if content mentions target entity"""
        # Simple heuristic - check for paragraph reference
        if target_entity.paragraph:
            para_pattern = f"§\\s*{re.escape(target_entity.paragraph)}"
            if re.search(para_pattern, content, re.IGNORECASE):
                return True
        
        # Check for exact ID match
        if target_entity.id in content:
            return True
            
        return False
    
    def _calculate_relation_strength(self, content: str, pattern: str, 
                                   target_entity: LegalEntity) -> float:
        """Calculate strength of relation"""
        base_strength = 0.5
        
        # Increase strength based on proximity of pattern to target mention
        pattern_matches = list(re.finditer(pattern, content, re.IGNORECASE))
        target_mentions = []
        
        if target_entity.paragraph:
            para_pattern = f"§\\s*{re.escape(target_entity.paragraph)}"
            target_mentions.extend(re.finditer(para_pattern, content, re.IGNORECASE))
        
        if pattern_matches and target_mentions:
            # Calculate minimum distance between pattern and target mention
            min_distance = float('inf')
            for p_match in pattern_matches:
                for t_match in target_mentions:
                    distance = abs(p_match.start() - t_match.start())
                    min_distance = min(min_distance, distance)
            
            # Closer mentions get higher strength
            if min_distance < 100:  # Within 100 characters
                base_strength += 0.3
            elif min_distance < 500:  # Within 500 characters
                base_strength += 0.2
        
        return min(base_strength, 1.0)

# =============================================================================
# 4. ENHANCED GRAPH RETRIEVER
# =============================================================================

class EnhancedGraphRetriever:
    """
    Enhanced Graph Retriever with 4-level granularity and bidirectional relations
    Integration with JAILA RAG system
    """
    
    def __init__(self, llm_manager: Optional[LLMManager] = None):
        self.llm_manager = llm_manager
        self.granularity_extractor = GranularityExtractor()
        self.relation_detector = RelationDetector()
        self.legal_graphs: Dict[str, EnhancedLegalGraph] = {}
        
        logger.info("Enhanced Graph Retriever initialized with 4-level granularity support")
    
    def build_graph_from_manual_analysis(self, manual_analysis_path: str) -> EnhancedLegalGraph:
        """Build graph from MANUAL_ANALYSIS_GRAPH.md"""
        logger.info(f"Building graph from manual analysis: {manual_analysis_path}")
        
        graph = EnhancedLegalGraph("Ligningsloven")
        
        # Parse manual analysis file
        entities_data = self._parse_manual_analysis_file(manual_analysis_path)
        
        # Add entities to graph
        for entity_data in entities_data:
            entity = self._create_legal_entity(entity_data)
            graph.add_legal_entity(entity)
        
        # Finalize hierarchical relations
        hierarchical_count = graph.finalize_hierarchical_relations()
        logger.info(f"Created {hierarchical_count} hierarchical relations")
        
        # Add content relations (could be extracted from manual analysis)
        # For now, this would be a separate step
        
        self.legal_graphs["Ligningsloven"] = graph
        
        return graph
    
    def _parse_manual_analysis_file(self, file_path: str) -> List[Dict[str, Any]]:
        """Parse MANUAL_ANALYSIS_GRAPH.md file"""
        # This is a simplified parser - in practice, this would need to be more sophisticated
        # to parse the complex structure of MANUAL_ANALYSIS_GRAPH.md
        
        entities = []
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Extract paragraphs and their sub-elements
            # This is a placeholder implementation
            paragraph_sections = re.split(r'\*\*§\s*(\d+[A-ZÅ]*)\*\*', content)
            
            for i in range(1, len(paragraph_sections), 2):
                if i + 1 < len(paragraph_sections):
                    paragraph_num = paragraph_sections[i]
                    paragraph_content = paragraph_sections[i + 1]
                    
                    # Create main paragraph entity
                    entities.append({
                        'id': f'§{paragraph_num}',
                        'content': f'Paragraf {paragraph_num}: {paragraph_content[:200]}...',
                        'paragraph': paragraph_num,
                        'entity_type': 'paragraph',
                        'granularity_level': 1
                    })
            
        except Exception as e:
            logger.error(f"Error parsing manual analysis file: {e}")
        
        return entities
    
    def _create_legal_entity(self, entity_data: Dict[str, Any]) -> LegalEntity:
        """Create LegalEntity from parsed data"""
        hierarchy = self.granularity_extractor.extract_hierarchy_from_text(entity_data['id'])
        parent_paragraph = self.granularity_extractor.determine_parent_paragraph(hierarchy)
        
        return LegalEntity(
            id=entity_data['id'],
            content=entity_data['content'],
            law_name="Ligningsloven",
            paragraph=entity_data.get('paragraph', ''),
            stykke=entity_data.get('stykke'),
            nummer=entity_data.get('nummer'),
            litra=entity_data.get('litra'),
            entity_type=entity_data.get('entity_type', 'paragraph'),
            parent_paragraph=parent_paragraph,
            granularity_level=entity_data.get('granularity_level', 1),
            title=entity_data.get('title', entity_data['id'])
        )
    
    def enhanced_retrieve(self, query: str, law_name: str = "Ligningsloven", 
                         max_hops: int = 3,
                         relation_types: Optional[List[RelationType]] = None) -> List[Dict[str, Any]]:
        """
        Enhanced retrieval with graph traversal
        """
        if law_name not in self.legal_graphs:
            logger.warning(f"No graph available for law: {law_name}")
            return []
        
        graph = self.legal_graphs[law_name]
        
        # 1. Find initial matching entities (semantic search would happen here)
        initial_entities = self._find_initial_entities(query, graph)
        
        # 2. Expand via graph traversal  
        related_entities = set(initial_entities)
        
        for entity_id in initial_entities:
            related = graph.get_related_entities(
                entity_id, 
                max_depth=max_hops,
                relation_types=relation_types
            )
            related_entities.update(related)
        
        # 3. Build result with graph context
        results = []
        for entity_id in related_entities:
            if entity_id in graph.entities:
                entity = graph.entities[entity_id]
                result = {
                    'id': entity.id,
                    'content': entity.content,
                    'paragraph': entity.paragraph,
                    'stykke': entity.stykke,
                    'nummer': entity.nummer,
                    'litra': entity.litra,
                    'entity_type': entity.entity_type,
                    'granularity_level': entity.granularity_level,
                    'law_name': entity.law_name,
                    'graph_enhanced': True
                }
                results.append(result)
        
        logger.info(f"Enhanced retrieval found {len(results)} entities for query: {query}")
        return results
    
    def _find_initial_entities(self, query: str, graph: EnhancedLegalGraph) -> List[str]:
        """Find initial entities matching query (placeholder for semantic search)"""
        # This is a placeholder - in practice, this would use semantic search
        # to find initial relevant entities
        
        matching_entities = []
        query_lower = query.lower()
        
        for entity_id, entity in graph.entities.items():
            if (query_lower in entity.content.lower() or 
                query_lower in entity_id.lower()):
                matching_entities.append(entity_id)
        
        return matching_entities[:5]  # Limit initial matches
    
    def get_graph_statistics(self, law_name: str = "Ligningsloven") -> Dict[str, Any]:
        """Get statistics for a specific graph"""
        if law_name not in self.legal_graphs:
            return {}
        
        return self.legal_graphs[law_name].get_statistics()
    
    def get_central_nodes(self, law_name: str = "Ligningsloven", top_n: int = 10) -> List[Tuple[str, int]]:
        """Get central nodes in the graph"""
        if law_name not in self.legal_graphs:
            return []
        
        return self.legal_graphs[law_name].get_central_nodes(top_n)

# =============================================================================
# 5. INTEGRATION WITH JAILA RAG
# =============================================================================

def create_enhanced_graph_retriever(llm_manager: Optional[LLMManager] = None) -> EnhancedGraphRetriever:
    """Factory function to create Enhanced Graph Retriever"""
    return EnhancedGraphRetriever(llm_manager)

def demo_enhanced_graph_retriever():
    """Demo function to test the enhanced graph retriever"""
    print("🚀 Enhanced Graph Retriever Demo")
    print("=" * 50)
    
    # Create retriever
    retriever = create_enhanced_graph_retriever()
    
    # Create demo graph
    graph = EnhancedLegalGraph("Ligningsloven")
    
    # Add demo entities
    demo_entities = [
        LegalEntity(
            id="§15O",
            content="Hovedparagraf om fritidsbolig bundfradrag...",
            law_name="Ligningsloven",
            paragraph="15O",
            entity_type="paragraph",
            granularity_level=1,
            title="§15O - Fritidsboliger"
        ),
        LegalEntity(
            id="§15O, stk. 1",
            content="Bundfradrag beregnes som standardfradrag...",
            law_name="Ligningsloven", 
            paragraph="15O",
            stykke="1",
            entity_type="stykke",
            parent_paragraph="§15O",
            granularity_level=2,
            title="§15O, stk. 1"
        ),
        LegalEntity(
            id="§15P, stk. 1",
            content="For helårsboliger beregnes bundfradrag som...",
            law_name="Ligningsloven",
            paragraph="15P",
            stykke="1", 
            entity_type="stykke",
            parent_paragraph="§15P",
            granularity_level=2,
            title="§15P, stk. 1"
        )
    ]
    
    for entity in demo_entities:
        graph.add_legal_entity(entity)
    
    # Finalize hierarchical relations
    hierarchical_count = graph.finalize_hierarchical_relations()
    print(f"✅ Created {hierarchical_count} hierarchical relations")
    
    # Add to retriever
    retriever.legal_graphs["Ligningsloven"] = graph
    
    # Test retrieval
    results = retriever.enhanced_retrieve("fritidsbolig bundfradrag")
    print(f"✅ Found {len(results)} results for 'fritidsbolig bundfradrag'")
    
    # Show statistics
    stats = retriever.get_graph_statistics()
    print(f"📊 Graph Statistics:")
    for key, value in stats.items():
        print(f"   {key}: {value}")
    
    print("\n🎯 Enhanced Graph Retriever Demo Complete!")

if __name__ == "__main__":
    demo_enhanced_graph_retriever()