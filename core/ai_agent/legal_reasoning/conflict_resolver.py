# Legal Reasoning - Conflict Resolution
"""
Conflict resolution component for handling contradictory legal sources.
Resolves conflicts between legal rules, precedents, and interpretations.
"""

from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple, Any
from enum import Enum
from datetime import datetime

class ConflictType(Enum):
    """Types of legal conflicts"""
    RULE_CONTRADICTION = "rule_contradiction"           # Contradictory rules
    PRECEDENT_CONFLICT = "precedent_conflict"          # Conflicting precedents
    INTERPRETATION_DISPUTE = "interpretation_dispute"   # Different interpretations
    TEMPORAL_CONFLICT = "temporal_conflict"            # Time-based conflicts
    HIERARCHICAL_CONFLICT = "hierarchical_conflict"    # Different authority levels
    FACTUAL_INCONSISTENCY = "factual_inconsistency"   # Inconsistent facts

class ConflictSeverity(Enum):
    """Severity of conflicts"""
    CRITICAL = "critical"       # Fundamental contradiction
    HIGH = "high"              # Significant conflict
    MEDIUM = "medium"          # Moderate conflict
    LOW = "low"               # Minor inconsistency

class ResolutionStrategy(Enum):
    """Conflict resolution strategies"""
    HIERARCHY = "hierarchy"                    # Use authority hierarchy
    TEMPORAL = "temporal"                     # Use temporal priority
    SPECIFICITY = "specificity"               # Use more specific rule
    CONSENSUS = "consensus"                   # Find common ground
    BALANCING = "balancing"                   # Balance competing interests
    AVOIDANCE = "avoidance"                   # Avoid the conflict

@dataclass
class ConflictSource:
    """Source involved in conflict"""
    source_id: str
    content: str
    authority_level: int        # 1 (highest) to 10 (lowest)
    date: Optional[datetime]
    law_source: str
    paragraph: str
    confidence: float
    metadata: Dict[str, Any]

@dataclass
class LegalConflict:
    """Represents a legal conflict"""
    conflict_id: str
    conflict_type: ConflictType
    severity: ConflictSeverity
    description: str
    conflicting_sources: List[ConflictSource]
    affected_issues: List[str]
    potential_impact: str
    confidence: float

@dataclass
class ResolutionResult:
    """Result of conflict resolution"""
    conflict: LegalConflict
    strategy: ResolutionStrategy
    preferred_source: Optional[ConflictSource]
    reasoning: List[str]
    confidence: float
    alternative_resolutions: List[Dict[str, Any]]
    remaining_uncertainty: List[str]
    recommendations: List[str]

class ConflictResolver:
    """
    Legal conflict resolution engine
    Identifies and resolves conflicts between legal sources
    """
    
    def __init__(self):
        self.authority_hierarchy = self._load_authority_hierarchy()
        self.resolution_rules = self._load_resolution_rules()
        
    def _load_authority_hierarchy(self) -> Dict[str, int]:
        """Load legal authority hierarchy"""
        return {
            # Danish legal hierarchy (1 = highest authority)
            'grundlov': 1,
            'eu_forordning': 2,
            'eu_direktiv': 3,
            'lov': 4,
            'bekendtgørelse': 5,
            'cirkulære': 6,
            'vejledning': 7,
            'højesteret': 2,
            'landsret': 3,
            'byretten': 4,
            'skatterådet': 5,
            'landsskatteretten': 6,
            'told_skat': 7,
            'administrative_afgørelser': 8,
            'juridisk_litteratur': 9,
            'andre_kilder': 10
        }
    
    def _load_resolution_rules(self) -> Dict[str, List[str]]:
        """Load conflict resolution rules"""
        return {
            'hierarchy_rules': [
                'Højere autoritet går forud for lavere',
                'Lov går forud for bekendtgørelse',
                'Nyere lov går forud for ældre',
                'Specifik regel går forud for generel'
            ],
            'temporal_rules': [
                'Nyere afgørelse går forud for ældre',
                'Seneste lovændring er gældende',
                'Ikrafttrædelsesdatoer skal respekteres'
            ],
            'specificity_rules': [
                'Specifik regel går forud for generel regel',
                'Detaljeret regulering går forud for overordnet',
                'Særregler går forud for hovedregler'
            ]
        }
    
    def identify_conflicts(self, research_results: List[Dict]) -> List[LegalConflict]:
        """
        Identify conflicts in research results
        
        Args:
            research_results: Results from legal research
            
        Returns:
            List of identified conflicts
        """
        conflicts = []
        
        # Convert research results to conflict sources
        sources = self._convert_to_conflict_sources(research_results)
        
        # Check for different types of conflicts
        conflicts.extend(self._find_rule_contradictions(sources))
        conflicts.extend(self._find_precedent_conflicts(sources))
        conflicts.extend(self._find_interpretation_disputes(sources))
        conflicts.extend(self._find_temporal_conflicts(sources))
        conflicts.extend(self._find_hierarchical_conflicts(sources))
        
        # Sort by severity
        conflicts.sort(key=lambda x: self._severity_score(x.severity), reverse=True)
        
        return conflicts
    
    def resolve_conflicts(self, conflicts: List[LegalConflict]) -> List[ResolutionResult]:
        """
        Resolve identified conflicts
        
        Args:
            conflicts: List of conflicts to resolve
            
        Returns:
            List of resolution results
        """
        resolutions = []
        
        for conflict in conflicts:
            resolution = self._resolve_single_conflict(conflict)
            resolutions.append(resolution)
        
        return resolutions
    
    def _convert_to_conflict_sources(self, research_results: List[Dict]) -> List[ConflictSource]:
        """Convert research results to conflict sources"""
        sources = []
        
        for i, result in enumerate(research_results):
            # Determine authority level
            source_type = result.get('source_type', 'andre_kilder').lower()
            authority_level = self.authority_hierarchy.get(source_type, 10)
            
            # Extract date if available
            date = None
            if 'date' in result:
                try:
                    date = datetime.fromisoformat(result['date'])
                except:
                    date = None
            
            source = ConflictSource(
                source_id=f"source_{i}",
                content=result.get('content', ''),
                authority_level=authority_level,
                date=date,
                law_source=result.get('law_source', 'Unknown'),
                paragraph=result.get('paragraph', 'Unknown'),
                confidence=result.get('confidence', 0.5),
                metadata=result
            )
            sources.append(source)
        
        return sources
    
    def _find_rule_contradictions(self, sources: List[ConflictSource]) -> List[LegalConflict]:
        """Find contradictory rules"""
        conflicts = []
        
        # Look for contradictory statements
        contradiction_patterns = [
            ('skal', 'skal ikke'),
            ('må', 'må ikke'),
            ('er', 'er ikke'),
            ('gælder', 'gælder ikke'),
            ('omfatter', 'omfatter ikke'),
            ('kan', 'kan ikke')
        ]
        
        for i, source1 in enumerate(sources):
            content1 = source1.content.lower()
            for j, source2 in enumerate(sources[i+1:], i+1):
                content2 = source2.content.lower()
                
                for positive, negative in contradiction_patterns:
                    if positive in content1 and negative in content2:
                        conflict = LegalConflict(
                            conflict_id=f"rule_contradiction_{i}_{j}",
                            conflict_type=ConflictType.RULE_CONTRADICTION,
                            severity=self._assess_contradiction_severity(source1, source2),
                            description=f"Modstridende regler: '{positive}' vs '{negative}'",
                            conflicting_sources=[source1, source2],
                            affected_issues=[f"{positive} vs {negative}"],
                            potential_impact="Usikkerhed om gældende ret",
                            confidence=0.8
                        )
                        conflicts.append(conflict)
        
        return conflicts
    
    def _find_precedent_conflicts(self, sources: List[ConflictSource]) -> List[LegalConflict]:
        """Find conflicting precedents"""
        conflicts = []
        
        # Find court decisions
        court_sources = [s for s in sources if any(court in s.law_source.lower() 
                        for court in ['højesteret', 'landsret', 'byretten'])]
        
        if len(court_sources) > 1:
            # Simple precedent conflict detection
            for i, source1 in enumerate(court_sources):
                for j, source2 in enumerate(court_sources[i+1:], i+1):
                    # Check if they reach different conclusions on similar issues
                    if self._have_conflicting_conclusions(source1, source2):
                        conflict = LegalConflict(
                            conflict_id=f"precedent_conflict_{i}_{j}",
                            conflict_type=ConflictType.PRECEDENT_CONFLICT,
                            severity=ConflictSeverity.HIGH,
                            description="Modstridende retspraksis identificeret",
                            conflicting_sources=[source1, source2],
                            affected_issues=["Retspraksis fortolkning"],
                            potential_impact="Usikkerhed om domstolenes tilgang",
                            confidence=0.7
                        )
                        conflicts.append(conflict)
        
        return conflicts
    
    def _find_interpretation_disputes(self, sources: List[ConflictSource]) -> List[LegalConflict]:
        """Find interpretation disputes"""
        conflicts = []
        
        # Look for different interpretations of same paragraph
        paragraph_groups = {}
        for source in sources:
            para = source.paragraph
            if para not in paragraph_groups:
                paragraph_groups[para] = []
            paragraph_groups[para].append(source)
        
        for paragraph, para_sources in paragraph_groups.items():
            if len(para_sources) > 1:
                # Check for interpretation differences
                different_interpretations = self._find_interpretation_differences(para_sources)
                if different_interpretations:
                    conflict = LegalConflict(
                        conflict_id=f"interpretation_{paragraph}",
                        conflict_type=ConflictType.INTERPRETATION_DISPUTE,
                        severity=ConflictSeverity.MEDIUM,
                        description=f"Forskellige fortolkninger af {paragraph}",
                        conflicting_sources=para_sources,
                        affected_issues=[f"Fortolkning af {paragraph}"],
                        potential_impact="Usikkerhed om korrekt fortolkning",
                        confidence=0.6
                    )
                    conflicts.append(conflict)
        
        return conflicts
    
    def _find_temporal_conflicts(self, sources: List[ConflictSource]) -> List[LegalConflict]:
        """Find temporal conflicts"""
        conflicts = []
        
        # Group sources by law and paragraph
        temporal_groups = {}
        for source in sources:
            key = f"{source.law_source}_{source.paragraph}"
            if key not in temporal_groups:
                temporal_groups[key] = []
            temporal_groups[key].append(source)
        
        for key, group_sources in temporal_groups.items():
            if len(group_sources) > 1:
                # Sort by date
                dated_sources = [s for s in group_sources if s.date]
                if len(dated_sources) > 1:
                    dated_sources.sort(key=lambda x: x.date)
                    
                    # Check if newer source contradicts older
                    if self._sources_contradict(dated_sources[-1], dated_sources[0]):
                        conflict = LegalConflict(
                            conflict_id=f"temporal_{key}",
                            conflict_type=ConflictType.TEMPORAL_CONFLICT,
                            severity=ConflictSeverity.LOW,
                            description="Tidsmæssig konflikt mellem kilder",
                            conflicting_sources=[dated_sources[0], dated_sources[-1]],
                            affected_issues=["Tidsmæssig gyldighed"],
                            potential_impact="Usikkerhed om gældende version",
                            confidence=0.7
                        )
                        conflicts.append(conflict)
        
        return conflicts
    
    def _find_hierarchical_conflicts(self, sources: List[ConflictSource]) -> List[LegalConflict]:
        """Find hierarchical conflicts"""
        conflicts = []
        
        # Find sources with different authority levels that contradict
        for i, source1 in enumerate(sources):
            for j, source2 in enumerate(sources[i+1:], i+1):
                if (source1.authority_level != source2.authority_level and 
                    self._sources_contradict(source1, source2)):
                    
                    conflict = LegalConflict(
                        conflict_id=f"hierarchical_{i}_{j}",
                        conflict_type=ConflictType.HIERARCHICAL_CONFLICT,
                        severity=ConflictSeverity.HIGH,
                        description="Konflikt mellem forskellige myndighedsniveauer",
                        conflicting_sources=[source1, source2],
                        affected_issues=["Myndighedshierarki"],
                        potential_impact="Usikkerhed om bindende autoritet",
                        confidence=0.8
                    )
                    conflicts.append(conflict)
        
        return conflicts
    
    def _resolve_single_conflict(self, conflict: LegalConflict) -> ResolutionResult:
        """Resolve a single conflict"""
        
        # Determine resolution strategy
        strategy = self._select_resolution_strategy(conflict)
        
        # Apply resolution strategy
        if strategy == ResolutionStrategy.HIERARCHY:
            result = self._resolve_by_hierarchy(conflict)
        elif strategy == ResolutionStrategy.TEMPORAL:
            result = self._resolve_by_temporal(conflict)
        elif strategy == ResolutionStrategy.SPECIFICITY:
            result = self._resolve_by_specificity(conflict)
        elif strategy == ResolutionStrategy.CONSENSUS:
            result = self._resolve_by_consensus(conflict)
        elif strategy == ResolutionStrategy.BALANCING:
            result = self._resolve_by_balancing(conflict)
        else:  # AVOIDANCE
            result = self._resolve_by_avoidance(conflict)
        
        return result
    
    def _select_resolution_strategy(self, conflict: LegalConflict) -> ResolutionStrategy:
        """Select appropriate resolution strategy"""
        
        if conflict.conflict_type == ConflictType.HIERARCHICAL_CONFLICT:
            return ResolutionStrategy.HIERARCHY
        elif conflict.conflict_type == ConflictType.TEMPORAL_CONFLICT:
            return ResolutionStrategy.TEMPORAL
        elif conflict.conflict_type == ConflictType.RULE_CONTRADICTION:
            # Check if one source is more specific
            if self._has_specificity_difference(conflict.conflicting_sources):
                return ResolutionStrategy.SPECIFICITY
            else:
                return ResolutionStrategy.HIERARCHY
        elif conflict.conflict_type == ConflictType.INTERPRETATION_DISPUTE:
            return ResolutionStrategy.CONSENSUS
        else:
            return ResolutionStrategy.BALANCING
    
    def _resolve_by_hierarchy(self, conflict: LegalConflict) -> ResolutionResult:
        """Resolve conflict using authority hierarchy"""
        # Find source with highest authority (lowest number)
        preferred_source = min(conflict.conflicting_sources, key=lambda x: x.authority_level)
        
        reasoning = [
            "Konflikt løst ved myndighedshierarki",
            f"Højeste autoritet: {preferred_source.law_source}",
            f"Autoritetsniveau: {preferred_source.authority_level}"
        ]
        
        return ResolutionResult(
            conflict=conflict,
            strategy=ResolutionStrategy.HIERARCHY,
            preferred_source=preferred_source,
            reasoning=reasoning,
            confidence=0.9,
            alternative_resolutions=[],
            remaining_uncertainty=[],
            recommendations=["Følg kilder med højest autoritet"]
        )
    
    def _resolve_by_temporal(self, conflict: LegalConflict) -> ResolutionResult:
        """Resolve conflict using temporal priority"""
        # Find newest source
        dated_sources = [s for s in conflict.conflicting_sources if s.date]
        if dated_sources:
            preferred_source = max(dated_sources, key=lambda x: x.date)
        else:
            preferred_source = conflict.conflicting_sources[0]
        
        reasoning = [
            "Konflikt løst ved tidsprioritet",
            f"Nyeste kilde: {preferred_source.law_source}",
            f"Dato: {preferred_source.date}" if preferred_source.date else "Dato ikke tilgængelig"
        ]
        
        return ResolutionResult(
            conflict=conflict,
            strategy=ResolutionStrategy.TEMPORAL,
            preferred_source=preferred_source,
            reasoning=reasoning,
            confidence=0.8,
            alternative_resolutions=[],
            remaining_uncertainty=["Verificer ikrafttrædelsesdatoer"],
            recommendations=["Brug seneste version af regelværk"]
        )
    
    def _resolve_by_specificity(self, conflict: LegalConflict) -> ResolutionResult:
        """Resolve conflict using specificity principle"""
        # Find most specific source (simplified)
        preferred_source = self._find_most_specific_source(conflict.conflicting_sources)
        
        reasoning = [
            "Konflikt løst ved specificitetsprincippet",
            f"Mest specifikke regel: {preferred_source.paragraph}",
            "Specifik regel går forud for generel regel"
        ]
        
        return ResolutionResult(
            conflict=conflict,
            strategy=ResolutionStrategy.SPECIFICITY,
            preferred_source=preferred_source,
            reasoning=reasoning,
            confidence=0.7,
            alternative_resolutions=[],
            remaining_uncertainty=["Verificer specificitetsniveau"],
            recommendations=["Anvend mest specifikke regel"]
        )
    
    def _resolve_by_consensus(self, conflict: LegalConflict) -> ResolutionResult:
        """Resolve conflict by finding consensus"""
        reasoning = [
            "Søger fælles forståelse mellem kilder",
            "Identificerer områder med enighed",
            "Fremhæver uenigheder for videre analyse"
        ]
        
        return ResolutionResult(
            conflict=conflict,
            strategy=ResolutionStrategy.CONSENSUS,
            preferred_source=None,
            reasoning=reasoning,
            confidence=0.6,
            alternative_resolutions=[],
            remaining_uncertainty=["Fortsat uenighed om fortolkning"],
            recommendations=["Søg yderligere kilder", "Konsulter specialist"]
        )
    
    def _resolve_by_balancing(self, conflict: LegalConflict) -> ResolutionResult:
        """Resolve conflict by balancing competing interests"""
        reasoning = [
            "Afvejer konkurrerende hensyn",
            "Søger proportional løsning",
            "Berører alle relevante interesser"
        ]
        
        return ResolutionResult(
            conflict=conflict,
            strategy=ResolutionStrategy.BALANCING,
            preferred_source=None,
            reasoning=reasoning,
            confidence=0.5,
            alternative_resolutions=[],
            remaining_uncertainty=["Afvejning kræver skønsmæssig vurdering"],
            recommendations=["Struktureret interesseafvejning", "Proportionalitetsanalyse"]
        )
    
    def _resolve_by_avoidance(self, conflict: LegalConflict) -> ResolutionResult:
        """Resolve conflict by avoidance"""
        reasoning = [
            "Konflikt kan ikke løses entydigt",
            "Anbefaler alternative tilgange",
            "Undgår problematisk område"
        ]
        
        return ResolutionResult(
            conflict=conflict,
            strategy=ResolutionStrategy.AVOIDANCE,
            preferred_source=None,
            reasoning=reasoning,
            confidence=0.3,
            alternative_resolutions=[],
            remaining_uncertainty=["Grundlæggende uenighed forbliver"],
            recommendations=["Søg alternative løsninger", "Undgå konfliktområdet"]
        )
    
    # Helper methods
    def _assess_contradiction_severity(self, source1: ConflictSource, source2: ConflictSource) -> ConflictSeverity:
        """Assess severity of contradiction"""
        # Authority difference
        auth_diff = abs(source1.authority_level - source2.authority_level)
        
        if auth_diff >= 3:
            return ConflictSeverity.CRITICAL
        elif auth_diff >= 2:
            return ConflictSeverity.HIGH
        else:
            return ConflictSeverity.MEDIUM
    
    def _have_conflicting_conclusions(self, source1: ConflictSource, source2: ConflictSource) -> bool:
        """Check if sources have conflicting conclusions"""
        # Simplified conflict detection
        content1 = source1.content.lower()
        content2 = source2.content.lower()
        
        positive_indicators = ['ja', 'gælder', 'skal', 'er omfattet', 'kan']
        negative_indicators = ['nej', 'gælder ikke', 'skal ikke', 'er ikke omfattet', 'kan ikke']
        
        source1_positive = any(indicator in content1 for indicator in positive_indicators)
        source1_negative = any(indicator in content1 for indicator in negative_indicators)
        
        source2_positive = any(indicator in content2 for indicator in positive_indicators)
        source2_negative = any(indicator in content2 for indicator in negative_indicators)
        
        return (source1_positive and source2_negative) or (source1_negative and source2_positive)
    
    def _find_interpretation_differences(self, sources: List[ConflictSource]) -> bool:
        """Find interpretation differences between sources"""
        # Simplified - check for different key terms
        key_terms = set()
        for source in sources:
            words = source.content.lower().split()
            key_terms.update(words)
        
        # If sources use very different vocabulary, likely different interpretations
        return len(key_terms) > len(sources) * 10  # Arbitrary threshold
    
    def _sources_contradict(self, source1: ConflictSource, source2: ConflictSource) -> bool:
        """Check if two sources contradict each other"""
        return self._have_conflicting_conclusions(source1, source2)
    
    def _has_specificity_difference(self, sources: List[ConflictSource]) -> bool:
        """Check if sources have different specificity levels"""
        # Simple heuristic: longer content = more specific
        lengths = [len(source.content) for source in sources]
        return max(lengths) > min(lengths) * 2
    
    def _find_most_specific_source(self, sources: List[ConflictSource]) -> ConflictSource:
        """Find most specific source"""
        # Simple heuristic: longest content
        return max(sources, key=lambda x: len(x.content))
    
    def _severity_score(self, severity: ConflictSeverity) -> int:
        """Convert severity to numeric score"""
        return {
            ConflictSeverity.CRITICAL: 4,
            ConflictSeverity.HIGH: 3,
            ConflictSeverity.MEDIUM: 2,
            ConflictSeverity.LOW: 1
        }[severity]