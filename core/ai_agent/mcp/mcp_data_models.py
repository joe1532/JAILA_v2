"""
MCP Data Models - Phase 1: Bidirectional Memory
Defines data structures for MCP guided results and agent guidance
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any, Union
from datetime import datetime
from enum import Enum

class QueryComplexity(Enum):
    """Query complexity levels for agent strategy planning"""
    SIMPLE = "simple"
    MEDIUM = "medium" 
    COMPLEX = "complex"
    MULTI_DOMAIN = "multi_domain"

class AgentStrategy(Enum):
    """Recommended agent strategies based on MCP analysis"""
    DIRECT_ANSWER = "direct_answer"
    DEEP_ANALYSIS = "deep_analysis"
    MULTI_STEP_REASONING = "multi_step_reasoning"
    CLARIFICATION_DIALOGUE = "clarification_dialogue"
    CROSS_DOMAIN_ANALYSIS = "cross_domain_analysis"

class UserIntent(Enum):
    """Inferred user intent categories"""
    FACTUAL_LOOKUP = "factual_lookup"
    LEGAL_ANALYSIS = "legal_analysis"
    COMPARISON_ANALYSIS = "comparison_analysis"
    PROCEDURAL_GUIDANCE = "procedural_guidance"
    CROSS_BORDER_TAX = "cross_border_tax"
    REGULATORY_COMPLIANCE = "regulatory_compliance"

@dataclass
class EntityContext:
    """Context information about entities mentioned in conversation"""
    entity_name: str
    entity_type: str  # person, law, concept, location, etc.
    first_mentioned: datetime
    last_mentioned: datetime
    mention_count: int
    related_queries: List[str] = field(default_factory=list)
    confidence: float = 0.0

@dataclass
class ConversationContext:
    """Complete conversation context for intelligent guidance"""
    session_id: str
    entities: Dict[str, EntityContext] = field(default_factory=dict)
    query_history: List[str] = field(default_factory=list)
    legal_domains: List[str] = field(default_factory=list)
    user_preferences: Dict[str, Any] = field(default_factory=dict)
    inferred_case_facts: List[str] = field(default_factory=list)
    
    def add_entity(self, name: str, entity_type: str, query: str) -> None:
        """Add or update entity in conversation context"""
        if name in self.entities:
            self.entities[name].last_mentioned = datetime.now()
            self.entities[name].mention_count += 1
            if query not in self.entities[name].related_queries:
                self.entities[name].related_queries.append(query)
        else:
            self.entities[name] = EntityContext(
                entity_name=name,
                entity_type=entity_type,
                first_mentioned=datetime.now(),
                last_mentioned=datetime.now(),
                mention_count=1,
                related_queries=[query]
            )

@dataclass
class AgentGuidance:
    """Strategic guidance from MCP to AI agent for intelligent planning"""
    
    # Core guidance
    recommended_strategy: AgentStrategy
    confidence_level: float
    inferred_user_intent: UserIntent
    
    # Context from conversation memory
    relevant_past_queries: List[str] = field(default_factory=list)
    known_entities: List[str] = field(default_factory=list)
    conversation_context: Optional[ConversationContext] = None
    
    # Strategic suggestions
    suggested_follow_ups: List[str] = field(default_factory=list)
    domain_expansion_suggestions: List[str] = field(default_factory=list)
    clarification_questions: List[str] = field(default_factory=list)
    
    # Technical guidance
    search_complexity: QueryComplexity = QueryComplexity.MEDIUM
    requires_multi_hop: bool = False
    requires_cross_domain: bool = False
    legal_hierarchy_needed: bool = False
    
    # Performance optimization
    optimization_hints: Dict[str, Any] = field(default_factory=dict)
    expected_result_quality: float = 0.8
    
    def should_use_deep_analysis(self) -> bool:
        """Determine if deep analysis is recommended"""
        return (self.recommended_strategy in [AgentStrategy.DEEP_ANALYSIS, 
                                            AgentStrategy.MULTI_STEP_REASONING,
                                            AgentStrategy.CROSS_DOMAIN_ANALYSIS] or
                self.search_complexity in [QueryComplexity.COMPLEX, QueryComplexity.MULTI_DOMAIN])
    
    def needs_clarification(self) -> bool:
        """Determine if clarification dialogue is needed"""
        return (self.recommended_strategy == AgentStrategy.CLARIFICATION_DIALOGUE or
                self.confidence_level < 0.6)

@dataclass
class SearchResult:
    """Enhanced search result with MCP metadata"""
    content: str
    source: str
    score: float
    chunk_id: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    legal_domain: Optional[str] = None
    relevance_explanation: Optional[str] = None

@dataclass
class MCPGuidedResult:
    """Complete MCP result containing both search results and agent guidance"""
    
    # Standard search results
    search_results: List[SearchResult]
    query: str
    
    # MCP Enhancement: Agent guidance
    agent_guidance: AgentGuidance
    
    # Timestamp with default
    timestamp: datetime = field(default_factory=datetime.now)
    
    # Context and memory
    conversation_context: Optional[ConversationContext] = None
    memory_updates: List[str] = field(default_factory=list)
    
    # Performance metadata
    search_time_ms: float = 0.0
    guidance_generation_time_ms: float = 0.0
    total_time_ms: float = 0.0
    
    def get_high_confidence_results(self, threshold: float = 0.8) -> List[SearchResult]:
        """Get search results above confidence threshold"""
        return [r for r in self.search_results if r.score >= threshold]
    
    def has_sufficient_results(self, min_results: int = 3) -> bool:
        """Check if we have sufficient high-quality results"""
        return len(self.get_high_confidence_results()) >= min_results

@dataclass
class MCPPerformanceMetrics:
    """Performance tracking for MCP system optimization"""
    query_id: str
    query: str
    guidance_accuracy: float
    result_quality: float
    user_satisfaction: Optional[float] = None
    execution_time_ms: float = 0.0
    strategy_effectiveness: float = 0.0
    timestamp: datetime = field(default_factory=datetime.now)

@dataclass
class LegalDomainInfo:
    """Information about legal domains for cross-domain analysis"""
    domain_name: str
    primary_laws: List[str]
    key_concepts: List[str]
    interaction_patterns: Dict[str, float] = field(default_factory=dict)
    confidence: float = 0.0 