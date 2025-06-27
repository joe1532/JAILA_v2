"""
Adaptive Query Optimizer for Phase 3 Implementation
Intelligent query optimization based on learned patterns and performance feedback
"""

import re
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import asyncio
import json
import logging
from enum import Enum
import statistics
from collections import defaultdict

from .feedback_engine import (
    MCPFeedbackEngine, OptimizationStrategy, QueryComplexity, 
    OptimizationRecommendation, LearningInsight
)

logger = logging.getLogger(__name__)

class SearchScope(Enum):
    """Different search scope strategies"""
    FOCUSED = "focused"
    STANDARD = "standard"
    BROAD = "broad"
    CROSS_DOMAIN = "cross_domain"

class FilterStrategy(Enum):
    """Different filtering strategies"""
    STRICT = "strict"
    MODERATE = "moderate"
    LOOSE = "loose"
    ADAPTIVE = "adaptive"

@dataclass
class OptimizedSearchStrategy:
    """Comprehensive search strategy with optimizations"""
    strategy_id: str
    base_strategy: str
    
    # Search parameters
    search_scope: SearchScope
    filter_strategy: FilterStrategy
    include_cross_source: bool
    enable_hierarchy_analysis: bool
    
    # Query modifications
    query_expansions: List[str] = field(default_factory=list)
    additional_filters: Dict[str, Any] = field(default_factory=dict)
    boost_terms: List[str] = field(default_factory=list)
    
    # Execution parameters
    max_results: int = 50
    relevance_threshold: float = 0.5
    timeout_seconds: int = 30
    
    # Learning parameters
    confidence: float = 0.7
    expected_performance: float = 0.75
    risk_level: str = "medium"
    
    # Context enhancements
    context_enrichments: List[str] = field(default_factory=list)
    entity_expansions: Dict[str, List[str]] = field(default_factory=dict)

@dataclass
class AdaptiveRule:
    """Rule for adaptive optimization"""
    rule_id: str
    condition: str
    action: str
    confidence: float
    success_count: int = 0
    total_applications: int = 0
    
    def success_rate(self) -> float:
        """Calculate success rate for this rule"""
        if self.total_applications == 0:
            return 0.0
        return self.success_count / self.total_applications
    
    def apply_result(self, success: bool):
        """Record the result of applying this rule"""
        self.total_applications += 1
        if success:
            self.success_count += 1

class AdaptiveMCPQueryOptimizer:
    """
    Intelligent query optimizer that learns from performance patterns
    and applies adaptive optimizations to improve search results.
    """
    
    def __init__(self, feedback_engine: MCPFeedbackEngine):
        self.feedback_engine = feedback_engine
        
        # Adaptive rules
        self.adaptive_rules: Dict[str, AdaptiveRule] = {}
        self.rule_performance: Dict[str, List[float]] = defaultdict(list)
        
        # Strategy templates
        self.strategy_templates = self._initialize_strategy_templates()
        
        # Learning parameters
        self.learning_rate = 0.1
        self.confidence_threshold = 0.75
        self.min_samples_for_learning = 5
        
        # Performance tracking
        self.optimization_history: List[Dict[str, Any]] = []
        self.strategy_performance: Dict[str, List[float]] = defaultdict(list)
        
        # Initialize with basic adaptive rules
        self._initialize_adaptive_rules()
        
        logger.info("AdaptiveMCPQueryOptimizer initialized")
    
    async def optimize_query_strategy(
        self,
        query: str,
        context: Optional[Dict[str, Any]] = None,
        user_preferences: Optional[Dict[str, Any]] = None
    ) -> OptimizedSearchStrategy:
        """
        Generate optimized search strategy based on learned patterns
        """
        try:
            # Get optimization recommendation from feedback engine
            recommendation = await self.feedback_engine.get_optimization_recommendation(
                query, context
            )
            
            # Analyze query characteristics
            query_analysis = await self._analyze_query_characteristics(query, context)
            
            # Apply adaptive rules
            adaptive_adjustments = await self._apply_adaptive_rules(
                query, query_analysis, recommendation
            )
            
            # Generate optimized strategy
            strategy = await self._generate_optimized_strategy(
                query, query_analysis, recommendation, adaptive_adjustments, user_preferences
            )
            
            # Record optimization decision
            await self._record_optimization_decision(query, strategy, recommendation)
            
            logger.info(f"Generated optimized strategy: {strategy.base_strategy} with {len(adaptive_adjustments)} adaptive adjustments")
            return strategy
            
        except Exception as e:
            logger.error(f"Error optimizing query strategy: {e}")
            return self._get_fallback_strategy(query)
    
    async def learn_from_results(
        self,
        query: str,
        strategy: OptimizedSearchStrategy,
        actual_performance: float,
        user_feedback: Optional[Dict[str, Any]] = None
    ):
        """
        Learn from actual performance results to improve future optimizations
        """
        try:
            # Record strategy performance
            self.strategy_performance[strategy.strategy_id].append(actual_performance)
            
            # Update adaptive rules based on performance
            await self._update_adaptive_rules(strategy, actual_performance)
            
            # Analyze performance vs expectations
            performance_delta = actual_performance - strategy.expected_performance
            
            # Learn from significant deviations
            if abs(performance_delta) > 0.2:  # Significant deviation
                await self._learn_from_performance_deviation(
                    query, strategy, performance_delta, user_feedback
                )
            
            # Update optimization history
            self.optimization_history.append({
                'timestamp': datetime.now(),
                'query': query,
                'strategy_id': strategy.strategy_id,
                'expected_performance': strategy.expected_performance,
                'actual_performance': actual_performance,
                'performance_delta': performance_delta,
                'user_feedback': user_feedback
            })
            
            # Maintain history size
            if len(self.optimization_history) > 1000:
                self.optimization_history = self.optimization_history[-1000:]
            
            logger.info(f"Learned from results - performance delta: {performance_delta:.2f}")
            
        except Exception as e:
            logger.error(f"Error learning from results: {e}")
    
    async def get_adaptive_insights(self) -> List[LearningInsight]:
        """
        Get insights about adaptive optimization performance
        """
        try:
            insights = []
            
            # Rule performance insights
            rule_insights = await self._analyze_rule_performance()
            insights.extend(rule_insights)
            
            # Strategy effectiveness insights
            strategy_insights = await self._analyze_strategy_effectiveness()
            insights.extend(strategy_insights)
            
            # Learning progress insights
            learning_insights = await self._analyze_learning_progress()
            insights.extend(learning_insights)
            
            return insights
            
        except Exception as e:
            logger.error(f"Error generating adaptive insights: {e}")
            return []
    
    def get_optimization_analytics(self) -> Dict[str, Any]:
        """
        Get comprehensive analytics about optimization performance
        """
        try:
            if not self.optimization_history:
                return {"status": "no_data"}
            
            recent_history = self.optimization_history[-100:]  # Last 100 optimizations
            
            # Calculate key metrics
            avg_performance = statistics.mean([h['actual_performance'] for h in recent_history])
            avg_expected = statistics.mean([h['expected_performance'] for h in recent_history])
            prediction_accuracy = 1.0 - statistics.mean([abs(h['performance_delta']) for h in recent_history])
            
            # Rule performance
            active_rules = {rule_id: rule for rule_id, rule in self.adaptive_rules.items() 
                          if rule.total_applications > 0}
            
            best_rules = sorted(active_rules.values(), key=lambda r: r.success_rate(), reverse=True)[:5]
            
            analytics = {
                "overview": {
                    "total_optimizations": len(self.optimization_history),
                    "recent_avg_performance": avg_performance,
                    "recent_avg_expected": avg_expected,
                    "prediction_accuracy": prediction_accuracy,
                    "active_rules": len(active_rules)
                },
                "top_performing_rules": [
                    {
                        "rule_id": rule.rule_id,
                        "success_rate": rule.success_rate(),
                        "applications": rule.total_applications,
                        "condition": rule.condition
                    }
                    for rule in best_rules
                ],
                "strategy_performance": {
                    strategy_id: {
                        "avg_performance": statistics.mean(performances),
                        "applications": len(performances)
                    }
                    for strategy_id, performances in self.strategy_performance.items()
                    if len(performances) >= 3
                },
                "learning_trends": self._calculate_learning_trends(recent_history)
            }
            
            return analytics
            
        except Exception as e:
            logger.error(f"Error generating optimization analytics: {e}")
            return {"status": "error", "message": str(e)}
    
    async def _analyze_query_characteristics(
        self, 
        query: str, 
        context: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Analyze query characteristics for optimization"""
        
        query_lower = query.lower()
        
        # Legal domain detection
        legal_domains = []
        domain_keywords = {
            'tax': ['skat', 'afgift', 'moms', 'told', 'tax'],
            'property': ['ejendom', 'bolig', 'grund', 'property'],
            'international': ['international', 'dbo', 'treaty', 'eu'],
            'corporate': ['selskab', 'virksomhed', 'corporate', 'company']
        }
        
        for domain, keywords in domain_keywords.items():
            if any(keyword in query_lower for keyword in keywords):
                legal_domains.append(domain)
        
        # Entity detection
        entities = []
        if context and 'entities' in context:
            entities = context['entities']
        
        # Complexity indicators
        complexity_indicators = {
            'multi_sentence': len([s for s in query.split('.') if s.strip()]) > 1,
            'long_query': len(query.split()) > 15,
            'legal_references': bool(re.search(r'§\s*\d+|artikel\s*\d+', query_lower)),
            'multiple_domains': len(legal_domains) > 1,
            'specific_entities': len(entities) > 2
        }
        
        return {
            'legal_domains': legal_domains,
            'entities': entities,
            'complexity_indicators': complexity_indicators,
            'word_count': len(query.split()),
            'has_legal_references': complexity_indicators['legal_references'],
            'estimated_complexity': self._estimate_complexity_score(complexity_indicators)
        }
    
    def _estimate_complexity_score(self, indicators: Dict[str, bool]) -> float:
        """Estimate complexity score from indicators"""
        
        weights = {
            'multi_sentence': 0.2,
            'long_query': 0.15,
            'legal_references': 0.25,
            'multiple_domains': 0.3,
            'specific_entities': 0.1
        }
        
        score = sum(weights.get(key, 0) for key, value in indicators.items() if value)
        return min(1.0, score)
    
    async def _apply_adaptive_rules(
        self,
        query: str,
        query_analysis: Dict[str, Any],
        recommendation: OptimizationRecommendation
    ) -> List[Dict[str, Any]]:
        """Apply learned adaptive rules to the query"""
        
        adjustments = []
        
        try:
            for rule_id, rule in self.adaptive_rules.items():
                if await self._rule_condition_matches(rule, query, query_analysis, recommendation):
                    adjustment = await self._apply_rule_action(rule, query_analysis)
                    if adjustment:
                        adjustments.append({
                            'rule_id': rule_id,
                            'adjustment': adjustment,
                            'confidence': rule.confidence
                        })
            
            # Sort by confidence
            adjustments.sort(key=lambda x: x['confidence'], reverse=True)
            
        except Exception as e:
            logger.error(f"Error applying adaptive rules: {e}")
        
        return adjustments
    
    async def _rule_condition_matches(
        self,
        rule: AdaptiveRule,
        query: str,
        query_analysis: Dict[str, Any],
        recommendation: OptimizationRecommendation
    ) -> bool:
        """Check if rule condition matches current situation"""
        
        condition = rule.condition.lower()
        
        # Simple condition matching logic
        if 'multi_domain' in condition:
            return len(query_analysis['legal_domains']) > 1
        
        if 'complex' in condition:
            return query_analysis['estimated_complexity'] > 0.6
        
        if 'international' in condition:
            return 'international' in query_analysis['legal_domains']
        
        if 'low_confidence' in condition:
            return recommendation.confidence < 0.7
        
        if 'cross_source' in condition:
            return recommendation.strategy == OptimizationStrategy.CROSS_DOMAIN
        
        return False
    
    async def _apply_rule_action(
        self,
        rule: AdaptiveRule,
        query_analysis: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """Apply rule action and return adjustment"""
        
        action = rule.action.lower()
        
        if 'enable_cross_source' in action:
            return {
                'type': 'enable_feature',
                'feature': 'cross_source_analysis',
                'value': True
            }
        
        if 'expand_search_scope' in action:
            return {
                'type': 'adjust_scope',
                'scope': SearchScope.BROAD,
                'reason': 'Rule-based expansion'
            }
        
        if 'add_legal_hierarchy' in action:
            return {
                'type': 'enable_feature',
                'feature': 'legal_hierarchy_analysis',
                'value': True
            }
        
        if 'increase_result_limit' in action:
            return {
                'type': 'adjust_parameter',
                'parameter': 'max_results',
                'value': 100
            }
        
        if 'enhance_context' in action:
            return {
                'type': 'enhance_context',
                'enhancements': ['related_entities', 'domain_context'],
                'reason': 'Rule-based enhancement'
            }
        
        return None
    
    async def _generate_optimized_strategy(
        self,
        query: str,
        query_analysis: Dict[str, Any],
        recommendation: OptimizationRecommendation,
        adaptive_adjustments: List[Dict[str, Any]],
        user_preferences: Optional[Dict[str, Any]]
    ) -> OptimizedSearchStrategy:
        """Generate comprehensive optimized strategy"""
        
        # Start with base strategy from recommendation
        base_strategy = recommendation.strategy.value
        
        # Determine search scope
        search_scope = self._determine_search_scope(query_analysis, recommendation, adaptive_adjustments)
        
        # Determine filtering strategy
        filter_strategy = self._determine_filter_strategy(query_analysis, recommendation)
        
        # Feature enablement
        include_cross_source = any(
            adj.get('adjustment', {}).get('feature') == 'cross_source_analysis'
            for adj in adaptive_adjustments
        ) or recommendation.strategy == OptimizationStrategy.CROSS_DOMAIN
        
        enable_hierarchy_analysis = any(
            adj.get('adjustment', {}).get('feature') == 'legal_hierarchy_analysis'
            for adj in adaptive_adjustments
        ) or recommendation.strategy == OptimizationStrategy.ENHANCE_HIERARCHY
        
        # Query modifications
        query_expansions = self._generate_query_expansions(query_analysis, recommendation)
        boost_terms = self._identify_boost_terms(query_analysis)
        
        # Parameters
        max_results = self._determine_max_results(query_analysis, adaptive_adjustments, user_preferences)
        relevance_threshold = self._determine_relevance_threshold(query_analysis, recommendation)
        
        # Calculate expected performance
        expected_performance = self._estimate_expected_performance(
            query_analysis, recommendation, adaptive_adjustments
        )
        
        strategy = OptimizedSearchStrategy(
            strategy_id=f"adaptive_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{hash(query) % 10000}",
            base_strategy=base_strategy,
            search_scope=search_scope,
            filter_strategy=filter_strategy,
            include_cross_source=include_cross_source,
            enable_hierarchy_analysis=enable_hierarchy_analysis,
            query_expansions=query_expansions,
            boost_terms=boost_terms,
            max_results=max_results,
            relevance_threshold=relevance_threshold,
            confidence=recommendation.confidence,
            expected_performance=expected_performance,
            risk_level=self._assess_risk_level(query_analysis, recommendation)
        )
        
        return strategy
    
    def _determine_search_scope(
        self,
        query_analysis: Dict[str, Any],
        recommendation: OptimizationRecommendation,
        adaptive_adjustments: List[Dict[str, Any]]
    ) -> SearchScope:
        """Determine optimal search scope"""
        
        # Check for scope adjustments from adaptive rules
        for adjustment in adaptive_adjustments:
            if adjustment.get('adjustment', {}).get('type') == 'adjust_scope':
                return adjustment['adjustment']['scope']
        
        # Base on recommendation strategy
        if recommendation.strategy == OptimizationStrategy.CROSS_DOMAIN:
            return SearchScope.CROSS_DOMAIN
        elif recommendation.strategy == OptimizationStrategy.BROADEN_SEARCH:
            return SearchScope.BROAD
        elif recommendation.strategy == OptimizationStrategy.NARROW_SEARCH:
            return SearchScope.FOCUSED
        else:
            # Determine based on query analysis
            if len(query_analysis['legal_domains']) > 1:
                return SearchScope.CROSS_DOMAIN
            elif query_analysis['estimated_complexity'] > 0.7:
                return SearchScope.BROAD
            elif query_analysis['has_legal_references']:
                return SearchScope.FOCUSED
            else:
                return SearchScope.STANDARD
    
    def _determine_filter_strategy(
        self,
        query_analysis: Dict[str, Any],
        recommendation: OptimizationRecommendation
    ) -> FilterStrategy:
        """Determine optimal filtering strategy"""
        
        if recommendation.strategy == OptimizationStrategy.NARROW_SEARCH:
            return FilterStrategy.STRICT
        elif recommendation.strategy == OptimizationStrategy.BROADEN_SEARCH:
            return FilterStrategy.LOOSE
        elif query_analysis['estimated_complexity'] > 0.6:
            return FilterStrategy.ADAPTIVE
        else:
            return FilterStrategy.MODERATE
    
    def _generate_query_expansions(
        self,
        query_analysis: Dict[str, Any],
        recommendation: OptimizationRecommendation
    ) -> List[str]:
        """Generate query expansions based on analysis"""
        
        expansions = []
        
        # Domain-based expansions
        if 'tax' in query_analysis['legal_domains']:
            expansions.extend(['beskatning', 'skattelovgivning', 'skattepligt'])
        
        if 'international' in query_analysis['legal_domains']:
            expansions.extend(['DBO', 'dobbeltbeskatningsoverenskomst', 'treaty'])
        
        # Add recommendation-specific expansions
        expansions.extend(recommendation.specific_suggestions[:3])  # Top 3 suggestions
        
        return expansions[:5]  # Limit to 5 expansions
    
    def _identify_boost_terms(self, query_analysis: Dict[str, Any]) -> List[str]:
        """Identify terms that should be boosted in search"""
        
        boost_terms = []
        
        # Legal reference patterns
        if query_analysis['has_legal_references']:
            boost_terms.extend(['§', 'artikel', 'stk', 'nr'])
        
        # Domain-specific terms
        for domain in query_analysis['legal_domains']:
            if domain == 'tax':
                boost_terms.extend(['skat', 'lempelse', 'fradrag'])
            elif domain == 'international':
                boost_terms.extend(['DBO', 'international', 'grænsegænger'])
        
        return boost_terms
    
    def _determine_max_results(
        self,
        query_analysis: Dict[str, Any],
        adaptive_adjustments: List[Dict[str, Any]],
        user_preferences: Optional[Dict[str, Any]]
    ) -> int:
        """Determine optimal maximum results"""
        
        # Check for parameter adjustments from adaptive rules
        for adjustment in adaptive_adjustments:
            if (adjustment.get('adjustment', {}).get('type') == 'adjust_parameter' and
                adjustment.get('adjustment', {}).get('parameter') == 'max_results'):
                return adjustment['adjustment']['value']
        
        # User preference
        if user_preferences and 'max_results' in user_preferences:
            return user_preferences['max_results']
        
        # Based on complexity
        if query_analysis['estimated_complexity'] > 0.7:
            return 100
        elif query_analysis['estimated_complexity'] > 0.4:
            return 75
        else:
            return 50
    
    def _determine_relevance_threshold(
        self,
        query_analysis: Dict[str, Any],
        recommendation: OptimizationRecommendation
    ) -> float:
        """Determine optimal relevance threshold"""
        
        if recommendation.strategy == OptimizationStrategy.NARROW_SEARCH:
            return 0.7
        elif recommendation.strategy == OptimizationStrategy.BROADEN_SEARCH:
            return 0.3
        elif query_analysis['has_legal_references']:
            return 0.6
        else:
            return 0.5
    
    def _estimate_expected_performance(
        self,
        query_analysis: Dict[str, Any],
        recommendation: OptimizationRecommendation,
        adaptive_adjustments: List[Dict[str, Any]]
    ) -> float:
        """Estimate expected performance for the strategy"""
        
        base_performance = recommendation.confidence
        
        # Adjust based on query complexity
        complexity_adjustment = 0.1 * (1.0 - query_analysis['estimated_complexity'])
        
        # Adjust based on adaptive rules confidence
        if adaptive_adjustments:
            avg_rule_confidence = statistics.mean([adj['confidence'] for adj in adaptive_adjustments])
            rule_adjustment = 0.1 * (avg_rule_confidence - 0.5)
        else:
            rule_adjustment = 0.0
        
        expected = base_performance + complexity_adjustment + rule_adjustment
        return min(0.95, max(0.1, expected))
    
    def _assess_risk_level(
        self,
        query_analysis: Dict[str, Any],
        recommendation: OptimizationRecommendation
    ) -> str:
        """Assess risk level of the optimization strategy"""
        
        if recommendation.confidence > 0.8 and query_analysis['estimated_complexity'] < 0.5:
            return "low"
        elif recommendation.confidence < 0.6 or query_analysis['estimated_complexity'] > 0.8:
            return "high"
        else:
            return "medium"
    
    def _get_fallback_strategy(self, query: str) -> OptimizedSearchStrategy:
        """Get fallback strategy when optimization fails"""
        
        return OptimizedSearchStrategy(
            strategy_id=f"fallback_{hash(query) % 10000}",
            base_strategy="standard",
            search_scope=SearchScope.STANDARD,
            filter_strategy=FilterStrategy.MODERATE,
            include_cross_source=False,
            enable_hierarchy_analysis=False,
            confidence=0.5,
            expected_performance=0.6,
            risk_level="low"
        )
    
    async def _record_optimization_decision(
        self,
        query: str,
        strategy: OptimizedSearchStrategy,
        recommendation: OptimizationRecommendation
    ):
        """Record optimization decision for learning"""
        
        try:
            # This would typically be stored in a database
            # For now, we'll just log the decision
            logger.info(f"Optimization decision recorded: {strategy.strategy_id} for query: {query[:50]}...")
            
        except Exception as e:
            logger.error(f"Error recording optimization decision: {e}")
    
    async def _update_adaptive_rules(
        self,
        strategy: OptimizedSearchStrategy,
        actual_performance: float
    ):
        """Update adaptive rules based on performance results"""
        
        try:
            success = actual_performance > strategy.expected_performance
            
            # Find rules that were applied in this strategy
            # This is a simplified approach - in practice, you'd track which rules were applied
            for rule in self.adaptive_rules.values():
                if rule.total_applications > 0:  # Only update active rules
                    rule.apply_result(success)
                    
                    # Adjust rule confidence based on performance
                    if success and rule.confidence < 0.9:
                        rule.confidence = min(0.9, rule.confidence + self.learning_rate)
                    elif not success and rule.confidence > 0.1:
                        rule.confidence = max(0.1, rule.confidence - self.learning_rate)
            
        except Exception as e:
            logger.error(f"Error updating adaptive rules: {e}")
    
    async def _learn_from_performance_deviation(
        self,
        query: str,
        strategy: OptimizedSearchStrategy,
        performance_delta: float,
        user_feedback: Optional[Dict[str, Any]]
    ):
        """Learn from significant performance deviations"""
        
        try:
            if performance_delta > 0.2:  # Better than expected
                # Create or strengthen positive rule
                await self._create_positive_rule(query, strategy, performance_delta)
            elif performance_delta < -0.2:  # Worse than expected
                # Create or strengthen negative rule
                await self._create_negative_rule(query, strategy, performance_delta)
            
        except Exception as e:
            logger.error(f"Error learning from performance deviation: {e}")
    
    async def _create_positive_rule(
        self,
        query: str,
        strategy: OptimizedSearchStrategy,
        performance_delta: float
    ):
        """Create rule from positive performance deviation"""
        
        # Identify key characteristics that led to success
        if strategy.include_cross_source and performance_delta > 0.3:
            rule_id = "cross_source_success"
            if rule_id not in self.adaptive_rules:
                self.adaptive_rules[rule_id] = AdaptiveRule(
                    rule_id=rule_id,
                    condition="multi_domain and complex",
                    action="enable_cross_source",
                    confidence=0.7
                )
            else:
                # Strengthen existing rule
                rule = self.adaptive_rules[rule_id]
                rule.confidence = min(0.95, rule.confidence + 0.1)
    
    async def _create_negative_rule(
        self,
        query: str,
        strategy: OptimizedSearchStrategy,
        performance_delta: float
    ):
        """Create rule from negative performance deviation"""
        
        # Identify characteristics that led to poor performance
        if strategy.search_scope == SearchScope.BROAD and performance_delta < -0.3:
            rule_id = "avoid_broad_for_simple"
            if rule_id not in self.adaptive_rules:
                self.adaptive_rules[rule_id] = AdaptiveRule(
                    rule_id=rule_id,
                    condition="simple and not multi_domain",
                    action="use_focused_search",
                    confidence=0.6
                )
    
    def _initialize_strategy_templates(self) -> Dict[str, Dict[str, Any]]:
        """Initialize strategy templates"""
        
        return {
            "standard": {
                "search_scope": SearchScope.STANDARD,
                "filter_strategy": FilterStrategy.MODERATE,
                "include_cross_source": False,
                "enable_hierarchy_analysis": False
            },
            "focused": {
                "search_scope": SearchScope.FOCUSED,
                "filter_strategy": FilterStrategy.STRICT,
                "include_cross_source": False,
                "enable_hierarchy_analysis": True
            },
            "comprehensive": {
                "search_scope": SearchScope.CROSS_DOMAIN,
                "filter_strategy": FilterStrategy.ADAPTIVE,
                "include_cross_source": True,
                "enable_hierarchy_analysis": True
            }
        }
    
    def _initialize_adaptive_rules(self):
        """Initialize basic adaptive rules"""
        
        self.adaptive_rules = {
            "multi_domain_cross_source": AdaptiveRule(
                rule_id="multi_domain_cross_source",
                condition="multi_domain",
                action="enable_cross_source",
                confidence=0.8
            ),
            "complex_hierarchy": AdaptiveRule(
                rule_id="complex_hierarchy",
                condition="complex and legal_references",
                action="add_legal_hierarchy",
                confidence=0.75
            ),
            "international_expand": AdaptiveRule(
                rule_id="international_expand",
                condition="international",
                action="expand_search_scope",
                confidence=0.7
            ),
            "low_confidence_enhance": AdaptiveRule(
                rule_id="low_confidence_enhance",
                condition="low_confidence",
                action="enhance_context",
                confidence=0.65
            )
        }
    
    async def _analyze_rule_performance(self) -> List[LearningInsight]:
        """Analyze performance of adaptive rules"""
        
        insights = []
        
        try:
            active_rules = [rule for rule in self.adaptive_rules.values() if rule.total_applications > 0]
            
            if active_rules:
                # Find best performing rule
                best_rule = max(active_rules, key=lambda r: r.success_rate())
                if best_rule.success_rate() > 0.8 and best_rule.total_applications >= 5:
                    insights.append(LearningInsight(
                        insight_type="rule_performance",
                        description=f"Rule '{best_rule.rule_id}' is highly effective ({best_rule.success_rate():.1%} success)",
                        supporting_evidence=[f"{best_rule.total_applications} applications"],
                        confidence=0.9,
                        actionable_recommendations=[f"Prioritize conditions matching rule '{best_rule.rule_id}'"]
                    ))
                
                # Find underperforming rules
                poor_rules = [rule for rule in active_rules if rule.success_rate() < 0.4 and rule.total_applications >= 5]
                if poor_rules:
                    worst_rule = min(poor_rules, key=lambda r: r.success_rate())
                    insights.append(LearningInsight(
                        insight_type="rule_performance",
                        description=f"Rule '{worst_rule.rule_id}' is underperforming ({worst_rule.success_rate():.1%} success)",
                        supporting_evidence=[f"{worst_rule.total_applications} applications"],
                        confidence=0.8,
                        actionable_recommendations=[f"Review and revise rule '{worst_rule.rule_id}'"]
                    ))
            
        except Exception as e:
            logger.error(f"Error analyzing rule performance: {e}")
        
        return insights
    
    async def _analyze_strategy_effectiveness(self) -> List[LearningInsight]:
        """Analyze effectiveness of different strategies"""
        
        insights = []
        
        try:
            if not self.strategy_performance:
                return insights
            
            # Find most effective strategy
            strategy_averages = {
                strategy_id: statistics.mean(performances)
                for strategy_id, performances in self.strategy_performance.items()
                if len(performances) >= 3
            }
            
            if strategy_averages:
                best_strategy = max(strategy_averages.items(), key=lambda x: x[1])
                insights.append(LearningInsight(
                    insight_type="strategy_effectiveness",
                    description=f"Strategy type '{best_strategy[0]}' is most effective ({best_strategy[1]:.2f} avg performance)",
                    supporting_evidence=[f"{len(self.strategy_performance[best_strategy[0]])} applications"],
                    confidence=0.85,
                    actionable_recommendations=[f"Favor strategy patterns similar to '{best_strategy[0]}'"]
                ))
            
        except Exception as e:
            logger.error(f"Error analyzing strategy effectiveness: {e}")
        
        return insights
    
    async def _analyze_learning_progress(self) -> List[LearningInsight]:
        """Analyze learning progress over time"""
        
        insights = []
        
        try:
            if len(self.optimization_history) < 20:
                return insights
            
            # Analyze prediction accuracy over time
            recent_accuracy = []
            for entry in self.optimization_history[-20:]:
                accuracy = 1.0 - abs(entry['performance_delta'])
                recent_accuracy.append(accuracy)
            
            older_accuracy = []
            if len(self.optimization_history) >= 40:
                for entry in self.optimization_history[-40:-20]:
                    accuracy = 1.0 - abs(entry['performance_delta'])
                    older_accuracy.append(accuracy)
            
            if older_accuracy:
                recent_avg = statistics.mean(recent_accuracy)
                older_avg = statistics.mean(older_accuracy)
                improvement = recent_avg - older_avg
                
                if improvement > 0.1:
                    insights.append(LearningInsight(
                        insight_type="learning_progress",
                        description=f"Prediction accuracy is improving over time (+{improvement:.1%})",
                        supporting_evidence=[f"Recent: {recent_avg:.2f}", f"Previous: {older_avg:.2f}"],
                        confidence=0.8,
                        actionable_recommendations=["Continue current learning approach"]
                    ))
                elif improvement < -0.1:
                    insights.append(LearningInsight(
                        insight_type="learning_progress",
                        description=f"Prediction accuracy is declining ({improvement:.1%})",
                        supporting_evidence=[f"Recent: {recent_avg:.2f}", f"Previous: {older_avg:.2f}"],
                        confidence=0.8,
                        actionable_recommendations=["Review learning parameters", "Investigate recent changes"]
                    ))
            
        except Exception as e:
            logger.error(f"Error analyzing learning progress: {e}")
        
        return insights
    
    def _calculate_learning_trends(self, recent_history: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Calculate learning trends from recent history"""
        
        try:
            if len(recent_history) < 10:
                return {"status": "insufficient_data"}
            
            # Calculate prediction accuracy trend
            accuracies = [1.0 - abs(entry['performance_delta']) for entry in recent_history]
            
            # Split into halves for trend calculation
            mid_point = len(accuracies) // 2
            first_half = accuracies[:mid_point]
            second_half = accuracies[mid_point:]
            
            first_avg = statistics.mean(first_half)
            second_avg = statistics.mean(second_half)
            
            trend = second_avg - first_avg
            
            return {
                "prediction_accuracy_trend": {
                    "direction": "improving" if trend > 0.02 else "declining" if trend < -0.02 else "stable",
                    "magnitude": abs(trend),
                    "first_half_avg": first_avg,
                    "second_half_avg": second_avg
                },
                "sample_size": len(recent_history)
            }
            
        except Exception as e:
            logger.error(f"Error calculating learning trends: {e}")
            return {"status": "error", "message": str(e)} 