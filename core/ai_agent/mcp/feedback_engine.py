"""
Phase 3: Iterative Feedback Loop Implementation
Intelligent self-improvement system for MCP optimization
"""

from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import asyncio
import json
import logging
from enum import Enum
import statistics
from collections import defaultdict, deque

logger = logging.getLogger(__name__)

class QueryComplexity(Enum):
    """Classification of query complexity levels"""
    SIMPLE = "simple"
    MODERATE = "moderate"
    COMPLEX = "complex"
    MULTI_DOMAIN = "multi_domain"

class PerformanceCategory(Enum):
    """Categories for performance measurement"""
    EXCELLENT = "excellent"  # 90%+ success
    GOOD = "good"           # 70-89% success
    MODERATE = "moderate"   # 50-69% success
    POOR = "poor"          # <50% success

class OptimizationStrategy(Enum):
    """Different optimization strategies"""
    BROADEN_SEARCH = "broaden_search"
    NARROW_SEARCH = "narrow_search"
    IMPROVE_CONTEXT = "improve_context"
    CROSS_DOMAIN = "cross_domain"
    MAINTAIN_CURRENT = "maintain_current"
    ENHANCE_HIERARCHY = "enhance_hierarchy"

@dataclass
class PerformanceMetrics:
    """Comprehensive performance metrics for a query"""
    query_id: str
    timestamp: datetime
    query_text: str
    query_complexity: QueryComplexity
    
    # Search metrics
    result_count: int
    search_time_ms: float
    relevance_score: float
    
    # User interaction metrics
    user_satisfaction: Optional[float] = None
    follow_up_questions: int = 0
    task_completion: bool = False
    
    # Legal analysis metrics
    legal_accuracy: Optional[float] = None
    hierarchy_correctness: Optional[float] = None
    cross_source_success: Optional[float] = None
    
    # Context metrics
    context_utilization: float = 0.0
    entity_recognition_accuracy: float = 0.0
    
    # Overall success indicators
    first_answer_accuracy: bool = False
    required_clarification: bool = False
    
    def overall_success_score(self) -> float:
        """Calculate overall success score from all metrics"""
        scores = []
        
        # Core metrics
        scores.append(self.relevance_score)
        
        # Optional metrics with defaults
        if self.user_satisfaction is not None:
            scores.append(self.user_satisfaction)
        
        if self.legal_accuracy is not None:
            scores.append(self.legal_accuracy)
            
        if self.hierarchy_correctness is not None:
            scores.append(self.hierarchy_correctness)
            
        if self.cross_source_success is not None:
            scores.append(self.cross_source_success)
        
        # Bonus/penalty adjustments
        base_score = statistics.mean(scores) if scores else 0.0
        
        if self.first_answer_accuracy:
            base_score += 0.1
            
        if self.required_clarification:
            base_score -= 0.1
            
        if self.task_completion:
            base_score += 0.05
            
        return min(1.0, max(0.0, base_score))

@dataclass
class QueryPattern:
    """Represents a learned pattern from historical queries"""
    pattern_id: str
    pattern_type: str  # "legal_domain", "entity_type", "complexity_level"
    pattern_signature: str
    
    # Performance data
    total_queries: int = 0
    successful_queries: int = 0
    average_performance: float = 0.0
    
    # Learned optimizations
    optimal_strategies: List[str] = field(default_factory=list)
    successful_filters: Dict[str, Any] = field(default_factory=dict)
    timing_insights: Dict[str, float] = field(default_factory=dict)
    
    # Context patterns
    common_entities: List[str] = field(default_factory=list)
    typical_follow_ups: List[str] = field(default_factory=list)
    
    def success_rate(self) -> float:
        """Calculate success rate for this pattern"""
        if self.total_queries == 0:
            return 0.0
        return self.successful_queries / self.total_queries
    
    def add_query_result(self, metrics: PerformanceMetrics, success: bool):
        """Add a new query result to this pattern"""
        self.total_queries += 1
        if success:
            self.successful_queries += 1
        
        # Update average performance
        old_avg = self.average_performance
        self.average_performance = ((old_avg * (self.total_queries - 1)) + 
                                  metrics.overall_success_score()) / self.total_queries

@dataclass
class OptimizationRecommendation:
    """Recommendation for optimizing future queries"""
    strategy: OptimizationStrategy
    confidence: float
    rationale: str
    specific_suggestions: List[str]
    
    # Implementation details
    filter_adjustments: Dict[str, Any] = field(default_factory=dict)
    search_scope_changes: List[str] = field(default_factory=list)
    context_enhancements: List[str] = field(default_factory=list)
    
    # Expected impact
    expected_improvement: float = 0.0
    risk_assessment: str = "low"

@dataclass
class LearningInsight:
    """Insights learned from pattern analysis"""
    insight_type: str
    description: str
    supporting_evidence: List[str]
    confidence: float
    actionable_recommendations: List[str]

class MCPFeedbackEngine:
    """
    Phase 3: Intelligent Feedback System for MCP Optimization
    
    This engine tracks query performance, identifies patterns, and learns
    to optimize future searches based on successful strategies.
    """
    
    def __init__(self, max_history_size: int = 10000):
        self.max_history_size = max_history_size
        
        # Performance tracking
        self.query_history: deque = deque(maxlen=max_history_size)
        self.performance_metrics: Dict[str, PerformanceMetrics] = {}
        
        # Pattern recognition
        self.learned_patterns: Dict[str, QueryPattern] = {}
        self.failure_patterns: Dict[str, List[str]] = defaultdict(list)
        
        # Optimization rules
        self.optimization_rules: Dict[str, OptimizationRecommendation] = {}
        self.learning_insights: List[LearningInsight] = []
        
        # Performance analytics
        self.performance_by_complexity: Dict[QueryComplexity, List[float]] = defaultdict(list)
        self.performance_by_domain: Dict[str, List[float]] = defaultdict(list)
        self.temporal_performance: List[Tuple[datetime, float]] = []
        
        # Adaptive thresholds
        self.success_threshold = 0.7
        self.confidence_threshold = 0.8
        self.pattern_min_samples = 5
        
        logger.info("MCPFeedbackEngine initialized for Phase 3 implementation")
    
    async def track_query_performance(
        self, 
        query_id: str,
        query_text: str,
        search_results: Any,
        execution_time: float,
        user_feedback: Optional[Dict[str, Any]] = None
    ) -> PerformanceMetrics:
        """
        Track comprehensive performance metrics for a query
        """
        try:
            # Calculate performance metrics
            metrics = await self._calculate_performance_metrics(
                query_id, query_text, search_results, execution_time, user_feedback
            )
            
            # Store in history
            self.query_history.append(metrics)
            self.performance_metrics[query_id] = metrics
            
            # Update pattern recognition
            await self._update_pattern_recognition(metrics)
            
            # Update performance analytics
            self._update_performance_analytics(metrics)
            
            # Generate optimization feedback if needed
            if len(self.query_history) >= self.pattern_min_samples:
                await self._generate_optimization_insights()
            
            logger.info(f"Tracked performance for query {query_id}: {metrics.overall_success_score():.2f}")
            return metrics
            
        except Exception as e:
            logger.error(f"Error tracking query performance: {e}")
            # Return basic metrics as fallback
            return PerformanceMetrics(
                query_id=query_id,
                timestamp=datetime.now(),
                query_text=query_text,
                query_complexity=QueryComplexity.SIMPLE,
                result_count=0,
                search_time_ms=execution_time,
                relevance_score=0.0
            )
    
    async def get_optimization_recommendation(
        self, 
        query_text: str,
        context: Optional[Dict[str, Any]] = None
    ) -> OptimizationRecommendation:
        """
        Get intelligent optimization recommendation for a query
        """
        try:
            # Analyze query characteristics
            query_signature = self._generate_query_signature(query_text, context)
            
            # Find similar historical patterns
            similar_patterns = await self._find_similar_patterns(query_signature)
            
            # Generate recommendation based on patterns
            if similar_patterns:
                recommendation = await self._generate_pattern_based_recommendation(
                    query_text, similar_patterns
                )
            else:
                recommendation = await self._generate_heuristic_recommendation(
                    query_text, context
                )
            
            logger.info(f"Generated optimization recommendation: {recommendation.strategy.value}")
            return recommendation
            
        except Exception as e:
            logger.error(f"Error generating optimization recommendation: {e}")
            return OptimizationRecommendation(
                strategy=OptimizationStrategy.MAINTAIN_CURRENT,
                confidence=0.5,
                rationale="Default recommendation due to error",
                specific_suggestions=["Use standard search approach"]
            )
    
    async def get_learning_insights(self) -> List[LearningInsight]:
        """
        Get comprehensive learning insights from historical data
        """
        try:
            insights = []
            
            # Performance trend insights
            performance_insights = await self._analyze_performance_trends()
            insights.extend(performance_insights)
            
            # Pattern-based insights
            pattern_insights = await self._analyze_successful_patterns()
            insights.extend(pattern_insights)
            
            # Failure analysis insights
            failure_insights = await self._analyze_failure_patterns()
            insights.extend(failure_insights)
            
            # Domain-specific insights
            domain_insights = await self._analyze_domain_performance()
            insights.extend(domain_insights)
            
            self.learning_insights = insights
            logger.info(f"Generated {len(insights)} learning insights")
            return insights
            
        except Exception as e:
            logger.error(f"Error generating learning insights: {e}")
            return []
    
    def get_performance_analytics(self) -> Dict[str, Any]:
        """
        Get comprehensive performance analytics
        """
        try:
            if not self.query_history:
                return {"status": "no_data", "message": "No performance data available"}
            
            recent_metrics = list(self.query_history)[-100:]  # Last 100 queries
            
            analytics = {
                "overview": {
                    "total_queries": len(self.query_history),
                    "average_performance": statistics.mean([m.overall_success_score() for m in recent_metrics]),
                    "success_rate": sum(1 for m in recent_metrics if m.overall_success_score() > self.success_threshold) / len(recent_metrics),
                    "average_response_time": statistics.mean([m.search_time_ms for m in recent_metrics])
                },
                "complexity_breakdown": {
                    complexity.value: {
                        "count": len([m for m in recent_metrics if m.query_complexity == complexity]),
                        "avg_performance": statistics.mean([m.overall_success_score() for m in recent_metrics if m.query_complexity == complexity]) if [m for m in recent_metrics if m.query_complexity == complexity] else 0.0
                    }
                    for complexity in QueryComplexity
                },
                "learned_patterns": {
                    "total_patterns": len(self.learned_patterns),
                    "high_confidence_patterns": len([p for p in self.learned_patterns.values() if p.success_rate() > 0.8]),
                    "optimization_rules": len(self.optimization_rules)
                },
                "recent_trends": self._calculate_performance_trends(recent_metrics)
            }
            
            return analytics
            
        except Exception as e:
            logger.error(f"Error generating performance analytics: {e}")
            return {"status": "error", "message": str(e)}
    
    async def _calculate_performance_metrics(
        self,
        query_id: str,
        query_text: str,
        search_results: Any,
        execution_time: float,
        user_feedback: Optional[Dict[str, Any]]
    ) -> PerformanceMetrics:
        """Calculate comprehensive performance metrics"""
        
        # Basic metrics
        result_count = len(search_results.get('results', [])) if hasattr(search_results, 'get') else 0
        relevance_score = search_results.get('relevance_score', 0.5) if hasattr(search_results, 'get') else 0.5
        
        # Query complexity analysis
        complexity = self._analyze_query_complexity(query_text)
        
        # User feedback analysis
        user_satisfaction = None
        task_completion = False
        if user_feedback:
            user_satisfaction = user_feedback.get('satisfaction_score')
            task_completion = user_feedback.get('task_completed', False)
        
        # Legal analysis metrics (if available)
        legal_accuracy = search_results.get('legal_accuracy') if hasattr(search_results, 'get') else None
        hierarchy_correctness = search_results.get('hierarchy_correctness') if hasattr(search_results, 'get') else None
        cross_source_success = search_results.get('cross_source_success') if hasattr(search_results, 'get') else None
        
        return PerformanceMetrics(
            query_id=query_id,
            timestamp=datetime.now(),
            query_text=query_text,
            query_complexity=complexity,
            result_count=result_count,
            search_time_ms=execution_time,
            relevance_score=relevance_score,
            user_satisfaction=user_satisfaction,
            task_completion=task_completion,
            legal_accuracy=legal_accuracy,
            hierarchy_correctness=hierarchy_correctness,
            cross_source_success=cross_source_success,
            first_answer_accuracy=relevance_score > 0.8,
            required_clarification=result_count == 0 or relevance_score < 0.5
        )
    
    def _analyze_query_complexity(self, query_text: str) -> QueryComplexity:
        """Analyze and classify query complexity"""
        
        # Multi-domain indicators
        multi_domain_keywords = ['dbo', 'eu', 'treaty', 'international', 'cross-border']
        legal_domains = ['tax', 'property', 'inheritance', 'corporate']
        
        query_lower = query_text.lower()
        
        # Count complexity indicators
        domain_count = sum(1 for domain in legal_domains if domain in query_lower)
        multi_domain_indicators = sum(1 for keyword in multi_domain_keywords if keyword in query_lower)
        
        # Word count and sentence complexity
        word_count = len(query_text.split())
        sentence_count = len([s for s in query_text.split('.') if s.strip()])
        
        # Classification logic
        if multi_domain_indicators > 0 or domain_count > 1:
            return QueryComplexity.MULTI_DOMAIN
        elif word_count > 20 or sentence_count > 2:
            return QueryComplexity.COMPLEX
        elif word_count > 10:
            return QueryComplexity.MODERATE
        else:
            return QueryComplexity.SIMPLE
    
    def _generate_query_signature(self, query_text: str, context: Optional[Dict[str, Any]]) -> str:
        """Generate a signature for pattern matching"""
        
        # Extract key components
        query_lower = query_text.lower()
        
        # Legal terms
        legal_terms = []
        common_legal_keywords = ['§', 'artikel', 'lov', 'bekendtgørelse', 'dbo', 'eu', 'skat', 'lempelse']
        for keyword in common_legal_keywords:
            if keyword in query_lower:
                legal_terms.append(keyword)
        
        # Entity types (if context available)
        entity_types = []
        if context and 'entities' in context:
            entity_types = [entity.get('type', 'unknown') for entity in context['entities']]
        
        # Create signature
        signature_parts = [
            f"legal_terms:{','.join(legal_terms)}",
            f"entity_types:{','.join(entity_types)}",
            f"complexity:{self._analyze_query_complexity(query_text).value}"
        ]
        
        return "|".join(signature_parts)
    
    async def _find_similar_patterns(self, query_signature: str) -> List[QueryPattern]:
        """Find similar patterns from historical data"""
        
        similar_patterns = []
        
        for pattern in self.learned_patterns.values():
            # Simple similarity check based on signature components
            signature_similarity = self._calculate_signature_similarity(
                query_signature, pattern.pattern_signature
            )
            
            if signature_similarity > 0.6:  # 60% similarity threshold
                similar_patterns.append(pattern)
        
        # Sort by success rate and similarity
        similar_patterns.sort(key=lambda p: p.success_rate(), reverse=True)
        
        return similar_patterns[:5]  # Top 5 most similar patterns
    
    def _calculate_signature_similarity(self, sig1: str, sig2: str) -> float:
        """Calculate similarity between two query signatures"""
        
        parts1 = set(sig1.split('|'))
        parts2 = set(sig2.split('|'))
        
        if not parts1 and not parts2:
            return 1.0
        
        intersection = len(parts1.intersection(parts2))
        union = len(parts1.union(parts2))
        
        return intersection / union if union > 0 else 0.0
    
    async def _generate_pattern_based_recommendation(
        self,
        query_text: str,
        similar_patterns: List[QueryPattern]
    ) -> OptimizationRecommendation:
        """Generate recommendation based on similar successful patterns"""
        
        if not similar_patterns:
            return await self._generate_heuristic_recommendation(query_text, None)
        
        # Use the most successful pattern
        best_pattern = similar_patterns[0]
        
        # Determine strategy based on pattern performance
        if best_pattern.success_rate() > 0.8:
            strategy = OptimizationStrategy.MAINTAIN_CURRENT
            suggestions = [f"Apply successful strategy from similar queries"]
            suggestions.extend(best_pattern.optimal_strategies)
        elif best_pattern.average_performance < 0.6:
            strategy = OptimizationStrategy.IMPROVE_CONTEXT
            suggestions = [
                "Enhance context with additional information",
                "Consider cross-domain search approach"
            ]
        else:
            strategy = OptimizationStrategy.ENHANCE_HIERARCHY
            suggestions = [
                "Apply legal hierarchy analysis",
                "Include cross-source reasoning"
            ]
        
        return OptimizationRecommendation(
            strategy=strategy,
            confidence=min(0.9, best_pattern.success_rate() + 0.1),
            rationale=f"Based on {best_pattern.total_queries} similar queries with {best_pattern.success_rate():.1%} success rate",
            specific_suggestions=suggestions,
            expected_improvement=max(0.1, best_pattern.success_rate() - 0.6)
        )
    
    async def _generate_heuristic_recommendation(
        self,
        query_text: str,
        context: Optional[Dict[str, Any]]
    ) -> OptimizationRecommendation:
        """Generate recommendation based on heuristics when no patterns exist"""
        
        query_lower = query_text.lower()
        complexity = self._analyze_query_complexity(query_text)
        
        # Heuristic rules
        if complexity == QueryComplexity.MULTI_DOMAIN:
            return OptimizationRecommendation(
                strategy=OptimizationStrategy.CROSS_DOMAIN,
                confidence=0.8,
                rationale="Multi-domain query detected - cross-source analysis recommended",
                specific_suggestions=[
                    "Enable cross-source reasoning",
                    "Apply legal hierarchy analysis",
                    "Include relevant treaty and EU law sources"
                ],
                expected_improvement=0.3
            )
        
        elif any(term in query_lower for term in ['dbo', 'treaty', 'international']):
            return OptimizationRecommendation(
                strategy=OptimizationStrategy.ENHANCE_HIERARCHY,
                confidence=0.75,
                rationale="International law elements detected",
                specific_suggestions=[
                    "Prioritize treaty law sources",
                    "Include DBO analysis",
                    "Apply international tax hierarchy"
                ],
                expected_improvement=0.25
            )
        
        elif complexity == QueryComplexity.COMPLEX:
            return OptimizationRecommendation(
                strategy=OptimizationStrategy.IMPROVE_CONTEXT,
                confidence=0.7,
                rationale="Complex query requires enhanced context",
                specific_suggestions=[
                    "Expand search scope",
                    "Include related legal provisions",
                    "Apply subsumption reasoning"
                ],
                expected_improvement=0.2
            )
        
        else:
            return OptimizationRecommendation(
                strategy=OptimizationStrategy.MAINTAIN_CURRENT,
                confidence=0.6,
                rationale="Standard approach appropriate for simple query",
                specific_suggestions=[
                    "Use focused semantic search",
                    "Apply standard relevance ranking"
                ],
                expected_improvement=0.1
            )
    
    async def _update_pattern_recognition(self, metrics: PerformanceMetrics):
        """Update pattern recognition with new metrics"""
        
        try:
            # Generate pattern signature
            signature = self._generate_query_signature(metrics.query_text, None)
            
            # Find or create pattern
            pattern_key = f"{metrics.query_complexity.value}_{hash(signature) % 10000}"
            
            if pattern_key not in self.learned_patterns:
                self.learned_patterns[pattern_key] = QueryPattern(
                    pattern_id=pattern_key,
                    pattern_type=metrics.query_complexity.value,
                    pattern_signature=signature
                )
            
            # Update pattern with new result
            pattern = self.learned_patterns[pattern_key]
            success = metrics.overall_success_score() > self.success_threshold
            pattern.add_query_result(metrics, success)
            
            # Update failure patterns if needed
            if not success:
                failure_signature = f"{metrics.query_complexity.value}_{metrics.relevance_score:.1f}"
                self.failure_patterns[failure_signature].append(metrics.query_text)
            
        except Exception as e:
            logger.error(f"Error updating pattern recognition: {e}")
    
    def _update_performance_analytics(self, metrics: PerformanceMetrics):
        """Update performance analytics with new metrics"""
        
        try:
            # Update complexity-based performance
            self.performance_by_complexity[metrics.query_complexity].append(
                metrics.overall_success_score()
            )
            
            # Update temporal performance
            self.temporal_performance.append((metrics.timestamp, metrics.overall_success_score()))
            
            # Keep only recent temporal data (last 1000 entries)
            if len(self.temporal_performance) > 1000:
                self.temporal_performance = self.temporal_performance[-1000:]
            
        except Exception as e:
            logger.error(f"Error updating performance analytics: {e}")
    
    async def _generate_optimization_insights(self):
        """Generate optimization insights from accumulated data"""
        
        try:
            # Only generate insights if we have sufficient data
            if len(self.query_history) < self.pattern_min_samples:
                return
            
            # Analyze recent performance trends
            recent_performance = [m.overall_success_score() for m in list(self.query_history)[-20:]]
            avg_recent = statistics.mean(recent_performance)
            
            # Generate optimization rules based on patterns
            for pattern in self.learned_patterns.values():
                if pattern.total_queries >= self.pattern_min_samples:
                    if pattern.success_rate() > 0.8:
                        # High-success pattern - create optimization rule
                        rule_key = f"success_pattern_{pattern.pattern_id}"
                        self.optimization_rules[rule_key] = OptimizationRecommendation(
                            strategy=OptimizationStrategy.MAINTAIN_CURRENT,
                            confidence=pattern.success_rate(),
                            rationale=f"Proven successful approach for {pattern.pattern_type} queries",
                            specific_suggestions=pattern.optimal_strategies,
                            expected_improvement=0.1
                        )
            
            logger.info(f"Generated optimization insights - avg recent performance: {avg_recent:.2f}")
            
        except Exception as e:
            logger.error(f"Error generating optimization insights: {e}")
    
    async def _analyze_performance_trends(self) -> List[LearningInsight]:
        """Analyze performance trends over time"""
        
        insights = []
        
        try:
            if len(self.temporal_performance) < 10:
                return insights
            
            # Calculate trend
            recent_scores = [score for _, score in self.temporal_performance[-20:]]
            older_scores = [score for _, score in self.temporal_performance[-40:-20]] if len(self.temporal_performance) >= 40 else []
            
            if older_scores:
                recent_avg = statistics.mean(recent_scores)
                older_avg = statistics.mean(older_scores)
                trend = recent_avg - older_avg
                
                if trend > 0.05:
                    insights.append(LearningInsight(
                        insight_type="performance_trend",
                        description=f"Performance is improving over time (+{trend:.1%})",
                        supporting_evidence=[f"Recent average: {recent_avg:.2f}", f"Previous average: {older_avg:.2f}"],
                        confidence=0.8,
                        actionable_recommendations=["Continue current optimization strategies"]
                    ))
                elif trend < -0.05:
                    insights.append(LearningInsight(
                        insight_type="performance_trend",
                        description=f"Performance is declining over time ({trend:.1%})",
                        supporting_evidence=[f"Recent average: {recent_avg:.2f}", f"Previous average: {older_avg:.2f}"],
                        confidence=0.8,
                        actionable_recommendations=["Review and adjust current strategies", "Investigate failure patterns"]
                    ))
            
        except Exception as e:
            logger.error(f"Error analyzing performance trends: {e}")
        
        return insights
    
    async def _analyze_successful_patterns(self) -> List[LearningInsight]:
        """Analyze successful patterns for insights"""
        
        insights = []
        
        try:
            high_success_patterns = [
                p for p in self.learned_patterns.values() 
                if p.success_rate() > 0.8 and p.total_queries >= self.pattern_min_samples
            ]
            
            if high_success_patterns:
                # Find common characteristics
                common_strategies = defaultdict(int)
                for pattern in high_success_patterns:
                    for strategy in pattern.optimal_strategies:
                        common_strategies[strategy] += 1
                
                if common_strategies:
                    most_common = max(common_strategies.items(), key=lambda x: x[1])
                    insights.append(LearningInsight(
                        insight_type="successful_pattern",
                        description=f"'{most_common[0]}' strategy is highly successful",
                        supporting_evidence=[f"Used in {most_common[1]} high-success patterns"],
                        confidence=0.9,
                        actionable_recommendations=[f"Prioritize '{most_common[0]}' strategy for similar queries"]
                    ))
            
        except Exception as e:
            logger.error(f"Error analyzing successful patterns: {e}")
        
        return insights
    
    async def _analyze_failure_patterns(self) -> List[LearningInsight]:
        """Analyze failure patterns for insights"""
        
        insights = []
        
        try:
            if self.failure_patterns:
                # Find most common failure scenarios
                failure_counts = {k: len(v) for k, v in self.failure_patterns.items()}
                if failure_counts:
                    most_common_failure = max(failure_counts.items(), key=lambda x: x[1])
                    
                    if most_common_failure[1] >= 3:  # At least 3 occurrences
                        insights.append(LearningInsight(
                            insight_type="failure_pattern",
                            description=f"Common failure pattern: {most_common_failure[0]}",
                            supporting_evidence=[f"{most_common_failure[1]} occurrences"],
                            confidence=0.7,
                            actionable_recommendations=[
                                "Develop specific optimization for this failure pattern",
                                "Consider alternative search strategies"
                            ]
                        ))
            
        except Exception as e:
            logger.error(f"Error analyzing failure patterns: {e}")
        
        return insights
    
    async def _analyze_domain_performance(self) -> List[LearningInsight]:
        """Analyze performance by legal domain"""
        
        insights = []
        
        try:
            # Analyze performance by complexity
            complexity_performance = {}
            for complexity, scores in self.performance_by_complexity.items():
                if scores:
                    complexity_performance[complexity] = statistics.mean(scores)
            
            if complexity_performance:
                best_complexity = max(complexity_performance.items(), key=lambda x: x[1])
                worst_complexity = min(complexity_performance.items(), key=lambda x: x[1])
                
                if best_complexity[1] - worst_complexity[1] > 0.2:  # Significant difference
                    insights.append(LearningInsight(
                        insight_type="domain_performance",
                        description=f"{best_complexity[0].value} queries perform best ({best_complexity[1]:.2f}), {worst_complexity[0].value} queries need improvement ({worst_complexity[1]:.2f})",
                        supporting_evidence=[f"Performance difference: {best_complexity[1] - worst_complexity[1]:.2f}"],
                        confidence=0.8,
                        actionable_recommendations=[
                            f"Optimize strategies for {worst_complexity[0].value} queries",
                            f"Apply successful {best_complexity[0].value} strategies to other complexity levels"
                        ]
                    ))
            
        except Exception as e:
            logger.error(f"Error analyzing domain performance: {e}")
        
        return insights
    
    def _calculate_performance_trends(self, recent_metrics: List[PerformanceMetrics]) -> Dict[str, Any]:
        """Calculate performance trends from recent metrics"""
        
        try:
            if len(recent_metrics) < 10:
                return {"status": "insufficient_data"}
            
            # Split into two halves for trend calculation
            mid_point = len(recent_metrics) // 2
            first_half = recent_metrics[:mid_point]
            second_half = recent_metrics[mid_point:]
            
            first_avg = statistics.mean([m.overall_success_score() for m in first_half])
            second_avg = statistics.mean([m.overall_success_score() for m in second_half])
            
            trend = second_avg - first_avg
            
            return {
                "trend_direction": "improving" if trend > 0.02 else "declining" if trend < -0.02 else "stable",
                "trend_magnitude": abs(trend),
                "first_half_avg": first_avg,
                "second_half_avg": second_avg,
                "sample_size": len(recent_metrics)
            }
            
        except Exception as e:
            logger.error(f"Error calculating performance trends: {e}")
            return {"status": "error", "message": str(e)} 