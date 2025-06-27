#!/usr/bin/env python3
"""
Phase 9 Step 2: Advanced Conflict Detection
Automatic identification and resolution of conflicts between legal entities and laws
"""

import time
import logging
from typing import List, Dict, Any, Optional, Set, Tuple
from dataclasses import dataclass, field
from enum import Enum
import re
from datetime import datetime

# Import Phase 8 and Phase 9 Step 1 components
from .dynamic_query_rewriter import QueryAnalysis, QueryComplexity

logger = logging.getLogger(__name__)

class ConflictType(Enum):
    """Types of legal conflicts"""
    DIRECT_CONTRADICTION = "direct_contradiction"
    TEMPORAL_CONFLICT = "temporal_conflict"
    SCOPE_OVERLAP = "scope_overlap"
    DEFINITIONAL_INCONSISTENCY = "definitional_inconsistency"
    PROCEDURAL_CONFLICT = "procedural_conflict"
    JURISDICTIONAL_CONFLICT = "jurisdictional_conflict"
    PRIORITY_AMBIGUITY = "priority_ambiguity"

class ConflictSeverity(Enum):
    """Severity levels for conflicts"""
    CRITICAL = "critical"      # Must be resolved immediately
    HIGH = "high"             # Should be resolved soon
    MEDIUM = "medium"         # Should be noted and monitored
    LOW = "low"               # Minor inconsistency
    INFORMATIONAL = "informational"  # Worth noting but not problematic

class ConflictResolutionStrategy(Enum):
    """Strategies for resolving conflicts"""
    LEX_POSTERIOR = "lex_posterior"        # Later law takes precedence
    LEX_SUPERIOR = "lex_superior"          # Higher authority takes precedence
    LEX_SPECIALIS = "lex_specialis"        # More specific law takes precedence
    HARMONIZATION = "harmonization"        # Interpret to avoid conflict
    EXPLICIT_HIERARCHY = "explicit_hierarchy"  # Follow explicit legal hierarchy
    CONTEXTUAL_APPLICATION = "contextual_application"  # Apply based on context

@dataclass
class ConflictEntity:
    """Represents an entity involved in a conflict"""
    entity_id: str
    domain: str
    entity_type: str
    legal_text: str
    effective_date: Optional[str]
    authority_level: str  # national, regional, local
    specificity_score: float  # 0.0-1.0, higher = more specific

@dataclass
class LegalConflict:
    """Represents a detected legal conflict"""
    conflict_id: str
    conflict_type: ConflictType
    severity: ConflictSeverity
    entities: List[ConflictEntity]
    description: str
    legal_reasoning: str
    resolution_strategy: Optional[ConflictResolutionStrategy]
    resolution_explanation: str
    confidence_score: float
    detection_timestamp: datetime = field(default_factory=datetime.now)

@dataclass
class ConflictAnalysisResult:
    """Result of conflict analysis"""
    query: str
    analysis: QueryAnalysis
    detected_conflicts: List[LegalConflict]
    conflict_statistics: Dict[str, Any]
    resolution_recommendations: List[str]
    execution_time: float

class AdvancedConflictDetector:
    """
    Phase 9 Step 2: Advanced Conflict Detection
    
    Automatically identifies and analyzes conflicts between:
    - Different laws (Ligningsloven vs Kildeskatteloven)
    - Different versions of same law
    - Different interpretations
    - Overlapping jurisdictions
    - Temporal conflicts
    """
    
    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        
        # Conflict detection patterns
        self.conflict_patterns = self._initialize_conflict_patterns()
        
        # Legal hierarchy and authority levels
        self.legal_hierarchy = self._initialize_legal_hierarchy()
        
        # Known conflicts database (would be populated from legal analysis)
        self.known_conflicts: Dict[str, LegalConflict] = {}
        
        # Conflict resolution rules
        self.resolution_rules = self._initialize_resolution_rules()
        
        if self.verbose:
            logger.info("⚖️ Advanced Conflict Detector initialized")
            logger.info(f"   📋 Conflict patterns: {len(self.conflict_patterns)}")
            logger.info(f"   🏛️ Legal hierarchy levels: {len(self.legal_hierarchy)}")
    
    def detect_conflicts(self, query: str, analysis: QueryAnalysis, 
                        entities: List[Dict[str, Any]] = None) -> ConflictAnalysisResult:
        """
        Main conflict detection method
        
        Args:
            query: Original query
            analysis: Query analysis from Step 1
            entities: Optional list of legal entities to analyze
            
        Returns:
            ConflictAnalysisResult with detected conflicts and recommendations
        """
        if self.verbose:
            logger.info(f"⚖️ Advanced Conflict Detection: '{query}'")
        
        start_time = time.time()
        
        try:
            # Step 1: Prepare entities for analysis
            conflict_entities = self._prepare_entities(analysis, entities)
            
            # Step 2: Detect different types of conflicts
            detected_conflicts = []
            
            # Direct contradictions
            contradictions = self._detect_direct_contradictions(conflict_entities)
            detected_conflicts.extend(contradictions)
            
            # Temporal conflicts
            temporal_conflicts = self._detect_temporal_conflicts(conflict_entities)
            detected_conflicts.extend(temporal_conflicts)
            
            # Scope overlaps
            scope_conflicts = self._detect_scope_overlaps(conflict_entities)
            detected_conflicts.extend(scope_conflicts)
            
            # Definitional inconsistencies
            definitional_conflicts = self._detect_definitional_inconsistencies(conflict_entities)
            detected_conflicts.extend(definitional_conflicts)
            
            # Cross-domain conflicts
            cross_domain_conflicts = self._detect_cross_domain_conflicts(conflict_entities, analysis)
            detected_conflicts.extend(cross_domain_conflicts)
            
            # Step 3: Analyze and prioritize conflicts
            prioritized_conflicts = self._prioritize_conflicts(detected_conflicts)
            
            # Step 4: Generate resolution strategies
            resolved_conflicts = self._generate_resolution_strategies(prioritized_conflicts)
            
            # Step 5: Create recommendations
            recommendations = self._generate_recommendations(resolved_conflicts, analysis)
            
            # Step 6: Calculate statistics
            statistics = self._calculate_conflict_statistics(resolved_conflicts)
            
            execution_time = time.time() - start_time
            
            result = ConflictAnalysisResult(
                query=query,
                analysis=analysis,
                detected_conflicts=resolved_conflicts,
                conflict_statistics=statistics,
                resolution_recommendations=recommendations,
                execution_time=execution_time
            )
            
            if self.verbose:
                logger.info(f"✅ Conflict detection completed: {len(resolved_conflicts)} conflicts in {execution_time:.2f}s")
            
            return result
            
        except Exception as e:
            logger.error(f"❌ Conflict detection failed: {e}")
            return ConflictAnalysisResult(
                query=query,
                analysis=analysis,
                detected_conflicts=[],
                conflict_statistics={},
                resolution_recommendations=[],
                execution_time=time.time() - start_time
            )
    
    def _initialize_conflict_patterns(self) -> Dict[str, List[str]]:
        """Initialize patterns for detecting different types of conflicts"""
        return {
            "contradiction_indicators": [
                "modsiger", "konflikt", "uenighed", "inkonsistent",
                "modstridende", "paradoks", "selvmodsigelse"
            ],
            "temporal_indicators": [
                "før", "efter", "samtidig", "tidligere", "senere",
                "gældende fra", "ophævet", "ændret", "revideret"
            ],
            "scope_indicators": [
                "overlapper", "dækker", "omfatter", "gælder for",
                "anvendes på", "undtaget", "begrænset til"
            ],
            "definitional_indicators": [
                "defineret som", "betyder", "forstås ved", "omfatter",
                "inkluderer", "ekskluderer", "begreb", "term"
            ],
            "priority_indicators": [
                "har forrang", "prioriteres", "går forud for",
                "underordnet", "overordnet", "hierarki"
            ]
        }
    
    def _initialize_legal_hierarchy(self) -> Dict[str, int]:
        """Initialize legal hierarchy with authority levels"""
        return {
            "grundlov": 100,
            "lov": 80,
            "bekendtgørelse": 60,
            "cirkulære": 40,
            "vejledning": 20,
            "praksis": 10
        }
    
    def _initialize_resolution_rules(self) -> Dict[ConflictType, List[ConflictResolutionStrategy]]:
        """Initialize rules for resolving different types of conflicts"""
        return {
            ConflictType.DIRECT_CONTRADICTION: [
                ConflictResolutionStrategy.LEX_POSTERIOR,
                ConflictResolutionStrategy.LEX_SUPERIOR,
                ConflictResolutionStrategy.LEX_SPECIALIS
            ],
            ConflictType.TEMPORAL_CONFLICT: [
                ConflictResolutionStrategy.LEX_POSTERIOR,
                ConflictResolutionStrategy.EXPLICIT_HIERARCHY
            ],
            ConflictType.SCOPE_OVERLAP: [
                ConflictResolutionStrategy.LEX_SPECIALIS,
                ConflictResolutionStrategy.HARMONIZATION
            ],
            ConflictType.DEFINITIONAL_INCONSISTENCY: [
                ConflictResolutionStrategy.HARMONIZATION,
                ConflictResolutionStrategy.CONTEXTUAL_APPLICATION
            ],
            ConflictType.JURISDICTIONAL_CONFLICT: [
                ConflictResolutionStrategy.LEX_SUPERIOR,
                ConflictResolutionStrategy.EXPLICIT_HIERARCHY
            ]
        }
    
    def _prepare_entities(self, analysis: QueryAnalysis, 
                         entities: List[Dict[str, Any]] = None) -> List[ConflictEntity]:
        """Prepare entities for conflict analysis"""
        conflict_entities = []
        
        # Convert detected entities to ConflictEntity objects
        for entity_id in analysis.detected_entities:
            # Mock entity data - in real implementation, this would fetch from database
            conflict_entity = ConflictEntity(
                entity_id=entity_id,
                domain=self._determine_entity_domain(entity_id, analysis.detected_domains),
                entity_type=self._determine_entity_type(entity_id),
                legal_text=f"Legal text for {entity_id}",  # Would be fetched from database
                effective_date=None,  # Would be determined from metadata
                authority_level="lov",  # Would be determined from entity type
                specificity_score=self._calculate_specificity_score(entity_id)
            )
            conflict_entities.append(conflict_entity)
        
        return conflict_entities
    
    def _determine_entity_domain(self, entity_id: str, detected_domains: List[str]) -> str:
        """Determine which domain an entity belongs to"""
        if "§" in entity_id:
            # For paragraphs, use context from detected domains
            if "ligningsloven" in detected_domains:
                return "ligningsloven"
            elif "kildeskatteloven" in detected_domains:
                return "kildeskatteloven"
        
        # Default domain determination
        if "ligningslov" in entity_id.lower():
            return "ligningsloven"
        elif "kildeskattelov" in entity_id.lower():
            return "kildeskatteloven"
        
        return "unknown"
    
    def _determine_entity_type(self, entity_id: str) -> str:
        """Determine the type of legal entity"""
        if entity_id.startswith("§"):
            return "paragraph"
        elif "kapitel" in entity_id.lower():
            return "chapter"
        elif "afsnit" in entity_id.lower():
            return "section"
        else:
            return "law"
    
    def _calculate_specificity_score(self, entity_id: str) -> float:
        """Calculate how specific an entity is (0.0-1.0)"""
        specificity = 0.0
        
        # Paragraphs are more specific than chapters
        if entity_id.startswith("§"):
            specificity += 0.6
            
            # Subsections are even more specific
            if "stk." in entity_id:
                specificity += 0.2
            
            # Numbered items are most specific
            if "nr." in entity_id or "litra" in entity_id:
                specificity += 0.2
        
        elif "kapitel" in entity_id.lower():
            specificity += 0.3
        elif "afsnit" in entity_id.lower():
            specificity += 0.1
        
        return min(specificity, 1.0)
    
    def _detect_direct_contradictions(self, entities: List[ConflictEntity]) -> List[LegalConflict]:
        """Detect direct contradictions between entities"""
        conflicts = []
        
        # Known contradictory patterns in Danish tax law
        contradiction_patterns = [
            # Example: Different treatment of same concept
            {
                "pattern": ["§16A", "§65"],  # Udbytte treatment in different laws
                "description": "Potential conflict in dividend taxation between Ligningsloven and Kildeskatteloven",
                "severity": ConflictSeverity.MEDIUM
            },
            {
                "pattern": ["§2", "§1"],  # Skattepligt definitions
                "description": "Potential overlap in tax liability definitions",
                "severity": ConflictSeverity.LOW
            }
        ]
        
        entity_ids = [e.entity_id for e in entities]
        
        for pattern in contradiction_patterns:
            if all(entity_id in entity_ids for entity_id in pattern["pattern"]):
                # Found potential contradiction
                involved_entities = [e for e in entities if e.entity_id in pattern["pattern"]]
                
                conflict = LegalConflict(
                    conflict_id=f"contradiction_{len(conflicts)+1}",
                    conflict_type=ConflictType.DIRECT_CONTRADICTION,
                    severity=pattern["severity"],
                    entities=involved_entities,
                    description=pattern["description"],
                    legal_reasoning="Detected based on known contradiction patterns",
                    resolution_strategy=None,  # Will be set later
                    resolution_explanation="",
                    confidence_score=0.7
                )
                conflicts.append(conflict)
        
        return conflicts
    
    def _detect_temporal_conflicts(self, entities: List[ConflictEntity]) -> List[LegalConflict]:
        """Detect temporal conflicts (different effective dates)"""
        conflicts = []
        
        # Group entities by domain
        domain_groups = {}
        for entity in entities:
            if entity.domain not in domain_groups:
                domain_groups[entity.domain] = []
            domain_groups[entity.domain].append(entity)
        
        # Check for temporal conflicts within each domain
        for domain, domain_entities in domain_groups.items():
            if len(domain_entities) > 1:
                # Mock temporal conflict detection
                # In real implementation, would check effective dates
                conflict = LegalConflict(
                    conflict_id=f"temporal_{domain}_{len(conflicts)+1}",
                    conflict_type=ConflictType.TEMPORAL_CONFLICT,
                    severity=ConflictSeverity.LOW,
                    entities=domain_entities,
                    description=f"Potential temporal conflict in {domain} entities",
                    legal_reasoning="Different entities may have different effective dates",
                    resolution_strategy=None,
                    resolution_explanation="",
                    confidence_score=0.4
                )
                conflicts.append(conflict)
        
        return conflicts
    
    def _detect_scope_overlaps(self, entities: List[ConflictEntity]) -> List[LegalConflict]:
        """Detect scope overlaps between entities"""
        conflicts = []
        
        # Check for entities that might have overlapping scope
        for i, entity1 in enumerate(entities):
            for entity2 in entities[i+1:]:
                if entity1.domain != entity2.domain:
                    # Cross-domain scope overlap
                    overlap_score = self._calculate_scope_overlap(entity1, entity2)
                    
                    if overlap_score > 0.5:
                        conflict = LegalConflict(
                            conflict_id=f"scope_overlap_{len(conflicts)+1}",
                            conflict_type=ConflictType.SCOPE_OVERLAP,
                            severity=ConflictSeverity.MEDIUM,
                            entities=[entity1, entity2],
                            description=f"Scope overlap between {entity1.entity_id} and {entity2.entity_id}",
                            legal_reasoning=f"Calculated overlap score: {overlap_score:.2f}",
                            resolution_strategy=None,
                            resolution_explanation="",
                            confidence_score=overlap_score
                        )
                        conflicts.append(conflict)
        
        return conflicts
    
    def _calculate_scope_overlap(self, entity1: ConflictEntity, entity2: ConflictEntity) -> float:
        """Calculate scope overlap between two entities"""
        # Simple heuristic based on entity types and IDs
        overlap = 0.0
        
        # Same entity type increases overlap
        if entity1.entity_type == entity2.entity_type:
            overlap += 0.3
        
        # Similar entity IDs increase overlap
        if entity1.entity_id.startswith("§") and entity2.entity_id.startswith("§"):
            # Extract paragraph numbers
            try:
                num1 = int(re.findall(r'\d+', entity1.entity_id)[0])
                num2 = int(re.findall(r'\d+', entity2.entity_id)[0])
                
                # Close paragraph numbers suggest related scope
                if abs(num1 - num2) <= 5:
                    overlap += 0.4
            except (IndexError, ValueError):
                pass
        
        # Cross-domain entities with similar concepts
        concept_overlap = self._calculate_concept_overlap(entity1, entity2)
        overlap += concept_overlap * 0.3
        
        return min(overlap, 1.0)
    
    def _calculate_concept_overlap(self, entity1: ConflictEntity, entity2: ConflictEntity) -> float:
        """Calculate conceptual overlap between entities"""
        # Mock implementation - would use semantic analysis in real system
        concept_keywords = {
            "skattepligt": ["skat", "pligt", "beskatning"],
            "udbytte": ["udbytte", "dividend", "aktie"],
            "lempelse": ["lempelse", "reduktion", "nedsættelse"]
        }
        
        overlap = 0.0
        for concept, keywords in concept_keywords.items():
            entity1_matches = sum(1 for keyword in keywords if keyword in entity1.legal_text.lower())
            entity2_matches = sum(1 for keyword in keywords if keyword in entity2.legal_text.lower())
            
            if entity1_matches > 0 and entity2_matches > 0:
                overlap += 0.3
        
        return min(overlap, 1.0)
    
    def _detect_definitional_inconsistencies(self, entities: List[ConflictEntity]) -> List[LegalConflict]:
        """Detect definitional inconsistencies between entities"""
        conflicts = []
        
        # Mock definitional conflict detection
        # In real implementation, would analyze definitions of key terms
        if len(entities) > 1:
            conflict = LegalConflict(
                conflict_id=f"definitional_{len(conflicts)+1}",
                conflict_type=ConflictType.DEFINITIONAL_INCONSISTENCY,
                severity=ConflictSeverity.LOW,
                entities=entities[:2],  # Take first two entities
                description="Potential definitional inconsistency detected",
                legal_reasoning="Different laws may define same terms differently",
                resolution_strategy=None,
                resolution_explanation="",
                confidence_score=0.3
            )
            conflicts.append(conflict)
        
        return conflicts
    
    def _detect_cross_domain_conflicts(self, entities: List[ConflictEntity], 
                                     analysis: QueryAnalysis) -> List[LegalConflict]:
        """Detect conflicts between different legal domains"""
        conflicts = []
        
        # Check if we have entities from multiple domains
        domains = set(entity.domain for entity in entities)
        
        if len(domains) > 1 and analysis.complexity == QueryComplexity.MULTI_DOMAIN:
            # Potential cross-domain conflict
            domain_entities = {domain: [e for e in entities if e.domain == domain] 
                             for domain in domains}
            
            conflict = LegalConflict(
                conflict_id=f"cross_domain_{len(conflicts)+1}",
                conflict_type=ConflictType.JURISDICTIONAL_CONFLICT,
                severity=ConflictSeverity.MEDIUM,
                entities=entities,
                description=f"Cross-domain conflict between {', '.join(domains)}",
                legal_reasoning="Multiple legal domains involved may have conflicting provisions",
                resolution_strategy=None,
                resolution_explanation="",
                confidence_score=0.6
            )
            conflicts.append(conflict)
        
        return conflicts
    
    def _prioritize_conflicts(self, conflicts: List[LegalConflict]) -> List[LegalConflict]:
        """Prioritize conflicts by severity and confidence"""
        severity_order = {
            ConflictSeverity.CRITICAL: 5,
            ConflictSeverity.HIGH: 4,
            ConflictSeverity.MEDIUM: 3,
            ConflictSeverity.LOW: 2,
            ConflictSeverity.INFORMATIONAL: 1
        }
        
        # Sort by severity (descending) then by confidence (descending)
        return sorted(conflicts, 
                     key=lambda c: (severity_order[c.severity], c.confidence_score), 
                     reverse=True)
    
    def _generate_resolution_strategies(self, conflicts: List[LegalConflict]) -> List[LegalConflict]:
        """Generate resolution strategies for detected conflicts"""
        for conflict in conflicts:
            # Get applicable resolution strategies
            strategies = self.resolution_rules.get(conflict.conflict_type, [])
            
            if strategies:
                # Select best strategy based on conflict characteristics
                best_strategy = self._select_best_strategy(conflict, strategies)
                conflict.resolution_strategy = best_strategy
                conflict.resolution_explanation = self._generate_resolution_explanation(conflict, best_strategy)
        
        return conflicts
    
    def _select_best_strategy(self, conflict: LegalConflict, 
                            strategies: List[ConflictResolutionStrategy]) -> ConflictResolutionStrategy:
        """Select the best resolution strategy for a conflict"""
        # Simple heuristic - in real implementation would be more sophisticated
        if conflict.severity in [ConflictSeverity.CRITICAL, ConflictSeverity.HIGH]:
            # For serious conflicts, prefer clear hierarchical resolution
            if ConflictResolutionStrategy.LEX_SUPERIOR in strategies:
                return ConflictResolutionStrategy.LEX_SUPERIOR
            elif ConflictResolutionStrategy.LEX_POSTERIOR in strategies:
                return ConflictResolutionStrategy.LEX_POSTERIOR
        
        # For less serious conflicts, prefer harmonization
        if ConflictResolutionStrategy.HARMONIZATION in strategies:
            return ConflictResolutionStrategy.HARMONIZATION
        
        # Default to first available strategy
        return strategies[0] if strategies else ConflictResolutionStrategy.CONTEXTUAL_APPLICATION
    
    def _generate_resolution_explanation(self, conflict: LegalConflict, 
                                       strategy: ConflictResolutionStrategy) -> str:
        """Generate explanation for resolution strategy"""
        explanations = {
            ConflictResolutionStrategy.LEX_POSTERIOR: "Nyere lov har forrang over ældre lov",
            ConflictResolutionStrategy.LEX_SUPERIOR: "Højere retskilder har forrang over lavere",
            ConflictResolutionStrategy.LEX_SPECIALIS: "Mere specifik regel har forrang over generel regel",
            ConflictResolutionStrategy.HARMONIZATION: "Fortolk bestemmelserne så konflikten undgås",
            ConflictResolutionStrategy.EXPLICIT_HIERARCHY: "Følg eksplicit juridisk hierarki",
            ConflictResolutionStrategy.CONTEXTUAL_APPLICATION: "Anvend baseret på specifik kontekst"
        }
        
        base_explanation = explanations.get(strategy, "Anvend standard konfliktløsning")
        
        # Add conflict-specific details
        entity_names = [e.entity_id for e in conflict.entities]
        return f"{base_explanation}. Gælder for: {', '.join(entity_names)}"
    
    def _generate_recommendations(self, conflicts: List[LegalConflict], 
                                analysis: QueryAnalysis) -> List[str]:
        """Generate recommendations based on detected conflicts"""
        recommendations = []
        
        if not conflicts:
            recommendations.append("Ingen konflikter detekteret - juridisk analyse kan fortsætte")
            return recommendations
        
        # High-priority recommendations
        critical_conflicts = [c for c in conflicts if c.severity == ConflictSeverity.CRITICAL]
        if critical_conflicts:
            recommendations.append(f"⚠️ KRITISK: {len(critical_conflicts)} kritiske konflikter kræver øjeblikkelig opmærksomhed")
        
        high_conflicts = [c for c in conflicts if c.severity == ConflictSeverity.HIGH]
        if high_conflicts:
            recommendations.append(f"🔴 HØJ: {len(high_conflicts)} konflikter bør løses snarest")
        
        # Resolution strategy recommendations
        strategy_counts = {}
        for conflict in conflicts:
            if conflict.resolution_strategy:
                strategy = conflict.resolution_strategy
                strategy_counts[strategy] = strategy_counts.get(strategy, 0) + 1
        
        if strategy_counts:
            most_common_strategy = max(strategy_counts, key=strategy_counts.get)
            recommendations.append(f"📋 Anbefalet hovedstrategi: {most_common_strategy.value}")
        
        # Domain-specific recommendations
        if analysis.complexity == QueryComplexity.MULTI_DOMAIN:
            recommendations.append("🔄 Multi-domæne analyse: Vær særligt opmærksom på krydsreferencer")
        
        # General recommendations
        if len(conflicts) > 3:
            recommendations.append("📚 Mange konflikter detekteret - overvej juridisk ekspertise")
        
        return recommendations
    
    def _calculate_conflict_statistics(self, conflicts: List[LegalConflict]) -> Dict[str, Any]:
        """Calculate statistics about detected conflicts"""
        if not conflicts:
            return {"total_conflicts": 0}
        
        # Count by type
        type_counts = {}
        for conflict in conflicts:
            conflict_type = conflict.conflict_type
            type_counts[conflict_type.value] = type_counts.get(conflict_type.value, 0) + 1
        
        # Count by severity
        severity_counts = {}
        for conflict in conflicts:
            severity = conflict.severity
            severity_counts[severity.value] = severity_counts.get(severity.value, 0) + 1
        
        # Calculate average confidence
        avg_confidence = sum(c.confidence_score for c in conflicts) / len(conflicts)
        
        # Count resolved conflicts
        resolved_count = sum(1 for c in conflicts if c.resolution_strategy is not None)
        
        return {
            "total_conflicts": len(conflicts),
            "conflicts_by_type": type_counts,
            "conflicts_by_severity": severity_counts,
            "average_confidence": avg_confidence,
            "resolved_conflicts": resolved_count,
            "resolution_rate": resolved_count / len(conflicts) if conflicts else 0.0
        }
    
    def get_conflict_detector_stats(self) -> Dict[str, Any]:
        """Get conflict detector statistics"""
        return {
            "known_conflicts": len(self.known_conflicts),
            "conflict_patterns": len(self.conflict_patterns),
            "resolution_rules": len(self.resolution_rules)
        }