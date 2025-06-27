#!/usr/bin/env python3
"""
Phase 9 Step 3: Integrated Phase 9 System
Combines Dynamic Query Rewriting & Advanced Conflict Detection for comprehensive query optimization
"""

import time
import logging
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime

# Import Phase 9 components
from .dynamic_query_rewriter import (
    DynamicQueryRewriter, 
    QueryRewriteResult, 
    QueryAnalysis,
    QueryComplexity,
    RewriteCandidate
)
from .advanced_conflict_detector import (
    AdvancedConflictDetector,
    ConflictAnalysisResult,
    LegalConflict,
    ConflictSeverity
)

logger = logging.getLogger(__name__)

class Phase9ProcessingMode(Enum):
    """Processing modes for Phase 9 system"""
    STANDARD = "standard"           # Normal processing
    CONFLICT_AWARE = "conflict_aware"  # Enhanced conflict detection
    REWRITE_FOCUSED = "rewrite_focused"  # Focus on query optimization
    COMPREHENSIVE = "comprehensive"  # Full analysis with all features

class Phase9Priority(Enum):
    """Priority levels for Phase 9 processing"""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

@dataclass
class Phase9ProcessingContext:
    """Context for Phase 9 processing"""
    user_expertise: str = "intermediate"  # beginner, intermediate, expert
    domain_preference: Optional[str] = None
    conflict_sensitivity: str = "medium"  # low, medium, high
    rewrite_aggressiveness: str = "balanced"  # conservative, balanced, aggressive
    time_budget: float = 5.0  # seconds
    quality_threshold: float = 0.7

@dataclass
class Phase9Result:
    """Comprehensive result from Phase 9 processing"""
    original_query: str
    query_analysis: QueryAnalysis
    rewrite_result: QueryRewriteResult
    conflict_result: ConflictAnalysisResult
    final_query: str
    processing_recommendations: List[str]
    quality_score: float
    confidence_score: float
    processing_time: float
    processing_mode: Phase9ProcessingMode
    warnings: List[str]
    metadata: Dict[str, Any]

class Phase9IntegratedSystem:
    """
    Phase 9 Step 3: Integrated System
    
    Combines Dynamic Query Rewriting and Advanced Conflict Detection
    to provide comprehensive query optimization with conflict awareness.
    
    Features:
    - Intelligent query rewriting based on multi-domain feedback
    - Advanced conflict detection and resolution
    - Adaptive processing based on query complexity
    - Quality-aware result optimization
    - Performance monitoring and optimization
    """
    
    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        
        # Initialize Phase 9 components
        self.query_rewriter = DynamicQueryRewriter(verbose=False)
        self.conflict_detector = AdvancedConflictDetector(verbose=False)
        
        # Processing statistics
        self.processing_stats = {
            "total_queries": 0,
            "successful_rewrites": 0,
            "conflicts_detected": 0,
            "conflicts_resolved": 0,
            "average_processing_time": 0.0,
            "average_quality_score": 0.0
        }
        
        # Quality thresholds
        self.quality_thresholds = {
            Phase9Priority.CRITICAL: 0.9,
            Phase9Priority.HIGH: 0.8,
            Phase9Priority.MEDIUM: 0.7,
            Phase9Priority.LOW: 0.6
        }
        
        if self.verbose:
            logger.info("🚀 Phase 9 Integrated System initialized")
            logger.info("   🔄 Dynamic Query Rewriter: Ready")
            logger.info("   ⚖️ Advanced Conflict Detector: Ready")
    
    def process_query(self, 
                     query: str, 
                     context: Optional[Phase9ProcessingContext] = None,
                     mode: Phase9ProcessingMode = Phase9ProcessingMode.STANDARD,
                     priority: Phase9Priority = Phase9Priority.MEDIUM) -> Phase9Result:
        """
        Main processing method that combines query rewriting and conflict detection
        
        Args:
            query: Original user query
            context: Processing context and preferences
            mode: Processing mode (standard, conflict_aware, etc.)
            priority: Processing priority level
            
        Returns:
            Phase9Result with comprehensive analysis and optimized query
        """
        if self.verbose:
            logger.info(f"🚀 Phase 9 Processing: '{query}' (mode: {mode.value}, priority: {priority.value})")
        
        start_time = time.time()
        
        # Initialize context if not provided
        if context is None:
            context = Phase9ProcessingContext()
        
        try:
            # Step 1: Initial query analysis and rewriting
            rewrite_result = self._perform_query_rewriting(query, context, mode)
            
            # Step 2: Conflict detection and analysis
            conflict_result = self._perform_conflict_detection(query, rewrite_result.analysis, context, mode)
            
            # Step 3: Integrate results and optimize
            integrated_result = self._integrate_results(
                query, rewrite_result, conflict_result, context, mode, priority
            )
            
            # Step 4: Quality assessment and final optimization
            final_result = self._finalize_result(integrated_result, context, priority)
            
            processing_time = time.time() - start_time
            final_result.processing_time = processing_time
            
            # Update statistics
            self._update_statistics(final_result)
            
            if self.verbose:
                logger.info(f"✅ Phase 9 Processing completed in {processing_time:.2f}s")
                logger.info(f"   🎯 Final query: '{final_result.final_query}'")
                logger.info(f"   📊 Quality score: {final_result.quality_score:.2f}")
                logger.info(f"   ⚖️ Conflicts: {len(final_result.conflict_result.detected_conflicts)}")
            
            return final_result
            
        except Exception as e:
            logger.error(f"❌ Phase 9 Processing failed: {e}")
            
            # Return fallback result
            processing_time = time.time() - start_time
            return Phase9Result(
                original_query=query,
                query_analysis=QueryAnalysis(
                    original_query=query,
                    detected_entities=[],
                    detected_domains=[],
                    complexity=QueryComplexity.SIMPLE,
                    legal_concepts=[],
                    relation_types=[],
                    confidence_score=0.0
                ),
                rewrite_result=QueryRewriteResult(
                    original_query=query,
                    best_rewrite=None,
                    all_candidates=[],
                    analysis=QueryAnalysis(
                        original_query=query,
                        detected_entities=[],
                        detected_domains=[],
                        complexity=QueryComplexity.SIMPLE,
                        legal_concepts=[],
                        relation_types=[],
                        confidence_score=0.0
                    ),
                    rewrite_time=0.0,
                    improvement_score=0.0,
                    fallback_used=True
                ),
                conflict_result=ConflictAnalysisResult(
                    query=query,
                    analysis=QueryAnalysis(
                        original_query=query,
                        detected_entities=[],
                        detected_domains=[],
                        complexity=QueryComplexity.SIMPLE,
                        legal_concepts=[],
                        relation_types=[],
                        confidence_score=0.0
                    ),
                    detected_conflicts=[],
                    conflict_statistics={},
                    resolution_recommendations=[],
                    execution_time=0.0
                ),
                final_query=query,
                processing_recommendations=["Fallback to original query due to processing error"],
                quality_score=0.0,
                confidence_score=0.0,
                processing_time=processing_time,
                processing_mode=mode,
                warnings=[f"Processing error: {str(e)}"],
                metadata={"error": True, "fallback": True}
            )
    
    def _perform_query_rewriting(self, 
                                query: str, 
                                context: Phase9ProcessingContext,
                                mode: Phase9ProcessingMode) -> QueryRewriteResult:
        """Step 1: Perform query rewriting"""
        if mode == Phase9ProcessingMode.CONFLICT_AWARE:
            # In conflict-aware mode, be more conservative with rewriting
            rewrite_context = {"conservative": True, "conflict_sensitive": True}
        elif mode == Phase9ProcessingMode.REWRITE_FOCUSED:
            # In rewrite-focused mode, be more aggressive
            rewrite_context = {"aggressive": True, "optimization_focused": True}
        else:
            rewrite_context = {"balanced": True}
        
        # Add user context
        rewrite_context.update({
            "user_expertise": context.user_expertise,
            "domain_preference": context.domain_preference,
            "aggressiveness": context.rewrite_aggressiveness
        })
        
        return self.query_rewriter.rewrite_query(query, rewrite_context)
    
    def _perform_conflict_detection(self, 
                                   query: str,
                                   analysis: QueryAnalysis,
                                   context: Phase9ProcessingContext,
                                   mode: Phase9ProcessingMode) -> ConflictAnalysisResult:
        """Step 2: Perform conflict detection"""
        if mode in [Phase9ProcessingMode.CONFLICT_AWARE, Phase9ProcessingMode.COMPREHENSIVE]:
            # Enhanced conflict detection
            return self.conflict_detector.detect_conflicts(query, analysis)
        elif mode == Phase9ProcessingMode.REWRITE_FOCUSED:
            # Minimal conflict detection
            return ConflictAnalysisResult(
                query=query,
                analysis=analysis,
                detected_conflicts=[],
                conflict_statistics={"total_conflicts": 0},
                resolution_recommendations=["Conflict detection skipped in rewrite-focused mode"],
                execution_time=0.0
            )
        else:
            # Standard conflict detection
            return self.conflict_detector.detect_conflicts(query, analysis)
    
    def _integrate_results(self, 
                          query: str,
                          rewrite_result: QueryRewriteResult,
                          conflict_result: ConflictAnalysisResult,
                          context: Phase9ProcessingContext,
                          mode: Phase9ProcessingMode,
                          priority: Phase9Priority) -> Phase9Result:
        """Step 3: Integrate rewriting and conflict detection results"""
        
        # Determine final query based on conflicts and rewrites
        final_query = self._determine_final_query(rewrite_result, conflict_result, context)
        
        # Generate processing recommendations
        recommendations = self._generate_processing_recommendations(
            rewrite_result, conflict_result, context, mode
        )
        
        # Calculate quality and confidence scores
        quality_score = self._calculate_quality_score(rewrite_result, conflict_result, context)
        confidence_score = self._calculate_confidence_score(rewrite_result, conflict_result)
        
        # Generate warnings
        warnings = self._generate_warnings(rewrite_result, conflict_result, quality_score, priority)
        
        # Create metadata
        metadata = {
            "rewrite_used": rewrite_result.best_rewrite is not None,
            "conflicts_found": len(conflict_result.detected_conflicts) > 0,
            "mode": mode.value,
            "priority": priority.value,
            "context": {
                "user_expertise": context.user_expertise,
                "conflict_sensitivity": context.conflict_sensitivity,
                "rewrite_aggressiveness": context.rewrite_aggressiveness
            }
        }
        
        return Phase9Result(
            original_query=query,
            query_analysis=rewrite_result.analysis,
            rewrite_result=rewrite_result,
            conflict_result=conflict_result,
            final_query=final_query,
            processing_recommendations=recommendations,
            quality_score=quality_score,
            confidence_score=confidence_score,
            processing_time=0.0,  # Will be set later
            processing_mode=mode,
            warnings=warnings,
            metadata=metadata
        )
    
    def _determine_final_query(self, 
                              rewrite_result: QueryRewriteResult,
                              conflict_result: ConflictAnalysisResult,
                              context: Phase9ProcessingContext) -> str:
        """Determine the final optimized query"""
        
        # Check for critical conflicts that might affect rewriting
        critical_conflicts = [
            c for c in conflict_result.detected_conflicts 
            if c.severity == ConflictSeverity.CRITICAL
        ]
        
        if critical_conflicts and rewrite_result.best_rewrite:
            # Critical conflicts detected - be conservative
            if context.conflict_sensitivity == "high":
                return rewrite_result.original_query  # Use original
            else:
                return rewrite_result.best_rewrite.rewritten_query  # Use rewrite but warn
        
        # No critical conflicts - use best available query
        if rewrite_result.best_rewrite and rewrite_result.improvement_score > 0.1:
            return rewrite_result.best_rewrite.rewritten_query
        else:
            return rewrite_result.original_query
    
    def _generate_processing_recommendations(self, 
                                           rewrite_result: QueryRewriteResult,
                                           conflict_result: ConflictAnalysisResult,
                                           context: Phase9ProcessingContext,
                                           mode: Phase9ProcessingMode) -> List[str]:
        """Generate processing recommendations"""
        recommendations = []
        
        # Rewriting recommendations
        if rewrite_result.best_rewrite:
            recommendations.append(f"✅ Query optimized using {rewrite_result.best_rewrite.strategy.value}")
            if rewrite_result.improvement_score > 0.3:
                recommendations.append("🚀 Significant improvement expected from rewrite")
        else:
            recommendations.append("ℹ️ Original query is already well-optimized")
        
        # Conflict recommendations
        if conflict_result.detected_conflicts:
            high_severity_conflicts = [
                c for c in conflict_result.detected_conflicts 
                if c.severity in [ConflictSeverity.CRITICAL, ConflictSeverity.HIGH]
            ]
            if high_severity_conflicts:
                recommendations.append(f"⚠️ {len(high_severity_conflicts)} high-priority conflicts require attention")
            
            recommendations.extend(conflict_result.resolution_recommendations)
        
        # Mode-specific recommendations
        if mode == Phase9ProcessingMode.COMPREHENSIVE:
            recommendations.append("🔍 Comprehensive analysis completed - all aspects considered")
        elif mode == Phase9ProcessingMode.CONFLICT_AWARE:
            recommendations.append("⚖️ Conflict-aware processing - legal consistency prioritized")
        elif mode == Phase9ProcessingMode.REWRITE_FOCUSED:
            recommendations.append("🎯 Rewrite-focused processing - query optimization prioritized")
        
        # Context-specific recommendations
        if context.user_expertise == "beginner":
            recommendations.append("📚 Consider consulting legal expertise for complex queries")
        elif context.user_expertise == "expert":
            recommendations.append("🎓 Advanced analysis available - all features utilized")
        
        return recommendations
    
    def _calculate_quality_score(self, 
                                rewrite_result: QueryRewriteResult,
                                conflict_result: ConflictAnalysisResult,
                                context: Phase9ProcessingContext) -> float:
        """Calculate overall quality score"""
        quality = 0.0
        
        # Base quality from query analysis
        quality += rewrite_result.analysis.confidence_score * 0.3
        
        # Improvement from rewriting
        if rewrite_result.best_rewrite:
            quality += rewrite_result.improvement_score * 0.3
        else:
            quality += 0.2  # Bonus for not needing rewrite
        
        # Conflict impact
        if conflict_result.detected_conflicts:
            critical_conflicts = sum(
                1 for c in conflict_result.detected_conflicts 
                if c.severity == ConflictSeverity.CRITICAL
            )
            high_conflicts = sum(
                1 for c in conflict_result.detected_conflicts 
                if c.severity == ConflictSeverity.HIGH
            )
            
            # Penalty for unresolved conflicts
            conflict_penalty = (critical_conflicts * 0.2 + high_conflicts * 0.1)
            quality -= min(conflict_penalty, 0.3)
            
            # Bonus for resolved conflicts
            resolution_rate = conflict_result.conflict_statistics.get("resolution_rate", 0.0)
            quality += resolution_rate * 0.2
        else:
            quality += 0.2  # Bonus for no conflicts
        
        return max(0.0, min(quality, 1.0))
    
    def _calculate_confidence_score(self, 
                                   rewrite_result: QueryRewriteResult,
                                   conflict_result: ConflictAnalysisResult) -> float:
        """Calculate overall confidence score"""
        confidence = 0.0
        
        # Query analysis confidence
        confidence += rewrite_result.analysis.confidence_score * 0.4
        
        # Rewriting confidence
        if rewrite_result.best_rewrite:
            confidence += rewrite_result.best_rewrite.confidence_score * 0.3
        else:
            confidence += 0.3  # High confidence in original query
        
        # Conflict detection confidence
        if conflict_result.detected_conflicts:
            avg_conflict_confidence = sum(
                c.confidence_score for c in conflict_result.detected_conflicts
            ) / len(conflict_result.detected_conflicts)
            confidence += avg_conflict_confidence * 0.3
        else:
            confidence += 0.3  # High confidence in no conflicts
        
        return max(0.0, min(confidence, 1.0))
    
    def _generate_warnings(self, 
                          rewrite_result: QueryRewriteResult,
                          conflict_result: ConflictAnalysisResult,
                          quality_score: float,
                          priority: Phase9Priority) -> List[str]:
        """Generate warnings based on analysis"""
        warnings = []
        
        # Quality warnings
        required_quality = self.quality_thresholds.get(priority, 0.7)
        if quality_score < required_quality:
            warnings.append(f"⚠️ Quality score {quality_score:.2f} below required {required_quality:.2f} for {priority.value} priority")
        
        # Conflict warnings
        critical_conflicts = [
            c for c in conflict_result.detected_conflicts 
            if c.severity == ConflictSeverity.CRITICAL
        ]
        if critical_conflicts:
            warnings.append(f"🚨 {len(critical_conflicts)} critical conflicts detected")
        
        # Rewriting warnings
        if rewrite_result.fallback_used:
            warnings.append("⚠️ Query rewriting failed - using original query")
        
        # Analysis warnings
        if rewrite_result.analysis.confidence_score < 0.5:
            warnings.append("⚠️ Low confidence in query analysis")
        
        return warnings
    
    def _finalize_result(self, 
                        result: Phase9Result,
                        context: Phase9ProcessingContext,
                        priority: Phase9Priority) -> Phase9Result:
        """Step 4: Finalize and optimize result"""
        
        # Check if result meets quality requirements
        required_quality = self.quality_thresholds.get(priority, 0.7)
        
        if result.quality_score < required_quality:
            # Try to improve result
            if result.rewrite_result.best_rewrite is None and result.rewrite_result.all_candidates:
                # Use a lower-ranked rewrite candidate
                for candidate in result.rewrite_result.all_candidates:
                    if candidate.confidence_score > 0.5:
                        result.final_query = candidate.rewritten_query
                        result.processing_recommendations.append(
                            f"🔄 Used alternative rewrite to meet quality requirements"
                        )
                        break
        
        # Add final recommendations
        if result.quality_score >= 0.8:
            result.processing_recommendations.append("🏆 High-quality result achieved")
        elif result.quality_score >= 0.6:
            result.processing_recommendations.append("✅ Acceptable quality result")
        else:
            result.processing_recommendations.append("⚠️ Consider manual review of result")
        
        return result
    
    def _update_statistics(self, result: Phase9Result):
        """Update processing statistics"""
        self.processing_stats["total_queries"] += 1
        
        if result.rewrite_result.best_rewrite:
            self.processing_stats["successful_rewrites"] += 1
        
        conflicts_detected = len(result.conflict_result.detected_conflicts)
        self.processing_stats["conflicts_detected"] += conflicts_detected
        
        resolved_conflicts = result.conflict_result.conflict_statistics.get("resolved_conflicts", 0)
        self.processing_stats["conflicts_resolved"] += resolved_conflicts
        
        # Update averages
        total = self.processing_stats["total_queries"]
        self.processing_stats["average_processing_time"] = (
            (self.processing_stats["average_processing_time"] * (total - 1) + result.processing_time) / total
        )
        self.processing_stats["average_quality_score"] = (
            (self.processing_stats["average_quality_score"] * (total - 1) + result.quality_score) / total
        )
    
    def get_system_stats(self) -> Dict[str, Any]:
        """Get comprehensive system statistics"""
        rewriter_stats = self.query_rewriter.get_rewriter_stats()
        detector_stats = self.conflict_detector.get_conflict_detector_stats()
        
        return {
            "phase9_stats": self.processing_stats,
            "rewriter_stats": rewriter_stats,
            "detector_stats": detector_stats,
            "system_health": {
                "rewrite_success_rate": (
                    self.processing_stats["successful_rewrites"] / 
                    max(self.processing_stats["total_queries"], 1)
                ),
                "conflict_resolution_rate": (
                    self.processing_stats["conflicts_resolved"] / 
                    max(self.processing_stats["conflicts_detected"], 1)
                ),
                "average_quality": self.processing_stats["average_quality_score"],
                "average_processing_time": self.processing_stats["average_processing_time"]
            }
        }
    
    def optimize_for_context(self, context: Phase9ProcessingContext) -> Dict[str, Any]:
        """Optimize system settings for specific context"""
        optimizations = {}
        
        # Optimize based on user expertise
        if context.user_expertise == "beginner":
            optimizations["rewrite_aggressiveness"] = "conservative"
            optimizations["conflict_sensitivity"] = "high"
            optimizations["recommended_mode"] = Phase9ProcessingMode.CONFLICT_AWARE
        elif context.user_expertise == "expert":
            optimizations["rewrite_aggressiveness"] = "aggressive"
            optimizations["conflict_sensitivity"] = "medium"
            optimizations["recommended_mode"] = Phase9ProcessingMode.COMPREHENSIVE
        
        # Optimize based on time budget
        if context.time_budget < 2.0:
            optimizations["recommended_mode"] = Phase9ProcessingMode.STANDARD
        elif context.time_budget > 10.0:
            optimizations["recommended_mode"] = Phase9ProcessingMode.COMPREHENSIVE
        
        return optimizations