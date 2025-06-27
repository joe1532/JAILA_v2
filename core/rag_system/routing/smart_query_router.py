#!/usr/bin/env python3
"""
JAILA RAG - Smart Query Router
Intelligent tier selection for optimal performance
"""

import re
import logging
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import json

logger = logging.getLogger(__name__)

class SmartQueryRouter:
    """
    Intelligent query router that selects optimal tier based on query intent
    """
    
    def __init__(self):
        self.intent_markers = {
            "current": {
                "keywords": ["aktuel", "gældende", "nuværende", "seneste", "nu", "i dag", "for tiden"],
                "patterns": [r"hvad siger.*nu", r"gældende.*regel", r"aktuelle.*bestemmelse"],
                "weight": 1.0
            },
            "temporal": {
                "keywords": ["tidligere", "før", "efter", "på tidspunkt", "version", "historik", "sammenlign", "ændring"],
                "patterns": [r"\d{4}", r"version.*\d+", r"sammenlign.*med", r"før.*\d{4}", r"efter.*\d{4}"],
                "weight": 1.2
            },
            "graph": {
                "keywords": ["relation", "henvisning", "sammenhæng", "forbindelse", "påvirker", "relateret", "i forhold til"],
                "patterns": [r"hvad.*påvirker", r"relation.*til", r"henviser.*til", r"sammenhæng.*mellem"],
                "weight": 1.1
            }
        }
        
        self.performance_thresholds = {
            "current": {"max_response_time": 100, "priority_score": 3},
            "complete": {"max_response_time": 400, "priority_score": 2}, 
            "graph": {"max_response_time": 300, "priority_score": 1}
        }
        
        # Query complexity detection
        self.complexity_indicators = {
            "simple": ["§", "paragraf", "stykke", "nummer"],
            "medium": ["beregning", "betingelse", "undtagelse"],
            "complex": ["multihop", "tværgående", "sammenhæng", "kombination"]
        }
    
    def route_query(self, query: str, context: Dict = None) -> Dict:
        """
        Route query to optimal tier based on intent analysis
        
        Returns:
            {
                "primary_tier": "current|complete|graph",
                "fallback_tiers": ["tier1", "tier2"],
                "confidence": 0.0-1.0,
                "reasoning": "explanation",
                "estimated_response_time": "ms",
                "query_complexity": "simple|medium|complex"
            }
        """
        
        # Analyze query intent
        intent_analysis = self._analyze_query_intent(query)
        
        # Detect query complexity
        complexity = self._detect_query_complexity(query)
        
        # Consider context if provided
        context_weight = self._analyze_context(context) if context else {}
        
        # Calculate tier scores
        tier_scores = self._calculate_tier_scores(intent_analysis, complexity, context_weight)
        
        # Select primary tier
        primary_tier = max(tier_scores.items(), key=lambda x: x[1]["total_score"])[0]
        
        # Generate fallback strategy
        fallback_tiers = self._generate_fallback_strategy(primary_tier, tier_scores)
        
        # Estimate response time
        estimated_time = self._estimate_response_time(primary_tier, complexity)
        
        # Build routing decision
        routing_decision = {
            "primary_tier": primary_tier,
            "fallback_tiers": fallback_tiers,
            "confidence": tier_scores[primary_tier]["confidence"],
            "reasoning": tier_scores[primary_tier]["reasoning"],
            "estimated_response_time": f"{estimated_time}ms",
            "query_complexity": complexity,
            "intent_analysis": intent_analysis,
            "tier_scores": {k: v["total_score"] for k, v in tier_scores.items()}
        }
        
        logger.info(f"🎯 Query routed to {primary_tier} tier (confidence: {routing_decision['confidence']:.2f})")
        
        return routing_decision
    
    def _analyze_query_intent(self, query: str) -> Dict:
        """Analyze query to determine intent markers"""
        
        query_lower = query.lower()
        intent_scores = {}
        
        for intent, config in self.intent_markers.items():
            score = 0.0
            matched_keywords = []
            matched_patterns = []
            
            # Check keywords
            for keyword in config["keywords"]:
                if keyword in query_lower:
                    score += 1.0
                    matched_keywords.append(keyword)
            
            # Check patterns  
            for pattern in config["patterns"]:
                if re.search(pattern, query_lower):
                    score += 1.5  # Patterns are stronger indicators
                    matched_patterns.append(pattern)
            
            # Apply intent weight
            weighted_score = score * config["weight"]
            
            intent_scores[intent] = {
                "raw_score": score,
                "weighted_score": weighted_score,
                "matched_keywords": matched_keywords,
                "matched_patterns": matched_patterns
            }
        
        return intent_scores
    
    def _detect_query_complexity(self, query: str) -> str:
        """Detect query complexity level"""
        
        query_lower = query.lower()
        complexity_scores = {"simple": 0, "medium": 0, "complex": 0}
        
        for complexity, indicators in self.complexity_indicators.items():
            for indicator in indicators:
                if indicator in query_lower:
                    complexity_scores[complexity] += 1
        
        # Additional complexity heuristics
        if len(query.split()) > 15:
            complexity_scores["complex"] += 1
        
        if "og" in query_lower and "eller" in query_lower:
            complexity_scores["medium"] += 1
        
        if re.search(r"§\s*\d+.*§\s*\d+", query):  # Multiple paragraphs
            complexity_scores["complex"] += 1
        
        # Return highest scoring complexity
        return max(complexity_scores.items(), key=lambda x: x[1])[0]
    
    def _analyze_context(self, context: Dict) -> Dict:
        """Analyze query context for additional routing hints"""
        
        context_weights = {"current": 0, "complete": 0, "graph": 0}
        
        if context:
            # User preferences
            if context.get("user_preference") == "fast":
                context_weights["current"] += 0.3
            elif context.get("user_preference") == "comprehensive":
                context_weights["complete"] += 0.3
            
            # Previous query context
            if context.get("previous_query_tier"):
                previous_tier = context["previous_query_tier"]
                context_weights[previous_tier] += 0.1  # Slight preference for consistency
            
            # Time sensitivity
            if context.get("time_sensitive", False):
                context_weights["current"] += 0.2
        
        return context_weights
    
    def _calculate_tier_scores(self, intent_analysis: Dict, complexity: str, context_weight: Dict) -> Dict:
        """Calculate final scores for each tier"""
        
        tier_scores = {}
        
        for tier in ["current", "complete", "graph"]:
            intent_score = intent_analysis.get(tier, {}).get("weighted_score", 0)
            
            # Complexity adjustments
            complexity_adjustment = {
                "current": {"simple": 0.3, "medium": 0.1, "complex": -0.2},
                "complete": {"simple": 0.0, "medium": 0.2, "complex": 0.3}, 
                "graph": {"simple": -0.1, "medium": 0.1, "complex": 0.4}
            }
            
            complexity_bonus = complexity_adjustment[tier].get(complexity, 0)
            context_bonus = context_weight.get(tier, 0)
            
            # Calculate total score
            total_score = intent_score + complexity_bonus + context_bonus
            
            # Calculate confidence (0-1 scale)
            confidence = min(0.95, max(0.1, total_score / 5.0))
            
            # Generate reasoning
            reasoning_parts = []
            if intent_score > 0:
                reasoning_parts.append(f"Intent match: {intent_score:.1f}")
            if complexity_bonus != 0:
                reasoning_parts.append(f"Complexity fit: {complexity_bonus:+.1f}")
            if context_bonus != 0:
                reasoning_parts.append(f"Context bonus: {context_bonus:+.1f}")
            
            reasoning = f"{tier.title()} tier selected. " + ", ".join(reasoning_parts)
            
            tier_scores[tier] = {
                "total_score": total_score,
                "confidence": confidence,
                "reasoning": reasoning,
                "intent_score": intent_score,
                "complexity_bonus": complexity_bonus,
                "context_bonus": context_bonus
            }
        
        return tier_scores
    
    def _generate_fallback_strategy(self, primary_tier: str, tier_scores: Dict) -> List[str]:
        """Generate intelligent fallback tier sequence"""
        
        # Sort tiers by score (excluding primary)
        other_tiers = [(tier, scores["total_score"]) for tier, scores in tier_scores.items() if tier != primary_tier]
        other_tiers.sort(key=lambda x: x[1], reverse=True)
        
        fallback_sequence = [primary_tier] + [tier for tier, _ in other_tiers]
        
        return fallback_sequence
    
    def _estimate_response_time(self, tier: str, complexity: str) -> int:
        """Estimate response time based on tier and complexity"""
        
        base_times = {
            "current": {"simple": 50, "medium": 75, "complex": 100},
            "complete": {"simple": 200, "medium": 300, "complex": 400},
            "graph": {"simple": 100, "medium": 200, "complex": 300}
        }
        
        return base_times[tier][complexity]
    
    def analyze_routing_performance(self, routing_history: List[Dict]) -> Dict:
        """Analyze routing performance and accuracy"""
        
        if not routing_history:
            return {"error": "No routing history provided"}
        
        # Calculate accuracy metrics
        total_queries = len(routing_history)
        tier_distribution = {"current": 0, "complete": 0, "graph": 0}
        confidence_scores = []
        response_times = []
        fallback_usage = 0
        
        for routing in routing_history:
            primary_tier = routing.get("primary_tier")
            if primary_tier:
                tier_distribution[primary_tier] += 1
            
            confidence = routing.get("confidence", 0)
            confidence_scores.append(confidence)
            
            actual_response_time = routing.get("actual_response_time")
            if actual_response_time:
                response_times.append(actual_response_time)
            
            if routing.get("fallback_used"):
                fallback_usage += 1
        
        # Calculate statistics
        avg_confidence = sum(confidence_scores) / len(confidence_scores) if confidence_scores else 0
        avg_response_time = sum(response_times) / len(response_times) if response_times else 0
        fallback_rate = fallback_usage / total_queries if total_queries > 0 else 0
        
        tier_percentages = {tier: (count/total_queries)*100 for tier, count in tier_distribution.items()}
        
        performance_analysis = {
            "total_queries_analyzed": total_queries,
            "tier_distribution": tier_percentages,
            "average_confidence": round(avg_confidence, 3),
            "average_response_time": f"{avg_response_time:.1f}ms",
            "fallback_usage_rate": f"{fallback_rate*100:.1f}%",
            "routing_quality": "EXCELLENT" if avg_confidence > 0.8 else "GOOD" if avg_confidence > 0.6 else "NEEDS_IMPROVEMENT"
        }
        
        return performance_analysis

    def analyze_query_intent(self, query: str) -> Dict:
        """
        Public method to analyze query intent
        Returns tier selection with confidence score
        """
        intent_analysis = self._analyze_query_intent(query)
        complexity = self._detect_query_complexity(query)
        
        # Calculate tier scores
        tier_scores = self._calculate_tier_scores(intent_analysis, complexity, {})
        
        # Select best tier
        primary_tier = max(tier_scores.items(), key=lambda x: x[1]["total_score"])[0]
        confidence = tier_scores[primary_tier]["confidence"]
        
        return {
            "tier": primary_tier,
            "confidence": confidence,
            "intent_analysis": intent_analysis,
            "complexity": complexity
        }

def test_query_router():
    """Test function for SmartQueryRouter"""
    
    router = SmartQueryRouter()
    
    test_queries = [
        "Hvad siger ligningslovens §16 om aktieafkast?",  # Expected: current
        "Sammenlign §16 version 2020 med version 2024",   # Expected: complete
        "Find alle paragraffer der henviser til §33A",     # Expected: graph
        "Gældende regler for aktieavancebeskatning",       # Expected: current
        "Historik for ændringer i kildeskatteloven"        # Expected: complete
    ]
    
    print("🧪 Testing SmartQueryRouter...")
    print("=" * 60)
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n{i}. Query: {query}")
        result = router.route_query(query)
        
        print(f"   → Primary Tier: {result['primary_tier'].upper()}")
        print(f"   → Confidence: {result['confidence']:.2f}")
        print(f"   → Estimated Time: {result['estimated_response_time']}")
        print(f"   → Complexity: {result['query_complexity']}")
        print(f"   → Fallback: {' → '.join(result['fallback_tiers'])}")

if __name__ == "__main__":
    test_query_router() 