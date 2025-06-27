#!/usr/bin/env python3
"""
JAILA RAG - Integration Manager
Seamless integration of hybrid database system into main.py
"""

import json
import logging
import time
from typing import Dict, List, Optional, Any
from pathlib import Path

# Import eksisterende JAILA komponenter
try:
    from core.rag_system.retrieval.temporal_retriever import TemporalRetriever
    from core.rag_system.retrieval.multi_domain_graph_retriever import MultiDomainGraphRetriever
    from core.rag_system.retrieval.dynamic_query_rewriter import DynamicQueryRewriter
    from core.rag_system.retrieval.advanced_conflict_detector import AdvancedConflictDetector
except ImportError:
    print("⚠️  JAILA core modules not found. Integration will be limited.")

# Import nye hybrid komponenter
from core.rag_system.database.hybrid_database_architecture import HybridDatabaseManager, HybridVersionManager
from core.rag_system.routing.smart_query_router import SmartQueryRouter

logger = logging.getLogger(__name__)

class HybridIntegrationManager:
    """
    Manages seamless integration of hybrid database system
    with existing JAILA RAG components
    """
    
    def __init__(self, config: Dict = None):
        self.config = config or {}
        
        # Initialize hybrid components
        self.db_manager = HybridDatabaseManager()
        self.version_manager = None
        self.query_router = SmartQueryRouter()
        
        # Initialize existing JAILA components
        self.temporal_retriever = None
        self.graph_retriever = None
        self.query_rewriter = None
        self.conflict_detector = None
        
        # Performance tracking
        self.performance_stats = {
            "tier_usage": {"current": 0, "complete": 0, "graph": 0},
            "response_times": [],
            "fallback_events": 0,
            "total_queries": 0,
            "routing_accuracy": []
        }
        
        # Integration status
        self.integration_status = {
            "database_connected": False,
            "schemas_created": False,
            "retrievers_initialized": False,
            "routing_active": False
        }
    
    def initialize_system(self) -> bool:
        """Initialize complete hybrid system"""
        
        logger.info("🚀 Initializing JAILA Hybrid System...")
        
        try:
            # Step 1: Connect to database
            if self.db_manager.connect_to_database():
                self.integration_status["database_connected"] = True
                logger.info("✅ Database connection established")
            else:
                logger.error("❌ Failed to connect to database")
                return False
            
            # Step 2: Create/validate schemas
            if self.db_manager.create_tier_schemas():
                self.integration_status["schemas_created"] = True
                logger.info("✅ Tier schemas ready")
            else:
                logger.error("❌ Failed to create tier schemas")
                return False
            
            # Step 3: Initialize version manager
            self.version_manager = HybridVersionManager(self.db_manager)
            logger.info("✅ Version manager initialized")
            
            # Step 4: Initialize existing retrievers with hybrid awareness
            self._initialize_retrievers()
            
            # Step 5: Activate routing
            self.integration_status["routing_active"] = True
            
            logger.info("🎉 JAILA Hybrid System successfully initialized!")
            return True
            
        except Exception as e:
            logger.error(f"❌ System initialization failed: {e}")
            return False
    
    def _initialize_retrievers(self):
        """Initialize retriever components with hybrid awareness"""
        
        # Initialize core components first (always try these)
        try:
            # Initialize TemporalRetriever (handles Complete tier) with client
            import weaviate
            client = weaviate.Client("http://localhost:8080")
            self.temporal_retriever = TemporalRetriever(client)
            logger.info("✅ TemporalRetriever initialized")
        except Exception as e:
            logger.warning(f"⚠️  TemporalRetriever failed: {e}")
            
        try:
            # Initialize MultiDomainGraphRetriever (handles Graph tier) 
            self.graph_retriever = MultiDomainGraphRetriever(verbose=False)
            logger.info("✅ Graph retriever initialized separately")
        except Exception as e:
            logger.warning(f"⚠️  Graph retriever failed: {e}")
            self.graph_retriever = None
        
        # Initialize optional query processing components (fallback safe)
        try:
            self.query_rewriter = DynamicQueryRewriter()
            logger.info("✅ Query rewriter initialized")
        except Exception as e:
            logger.warning(f"⚠️  Query rewriter not available: {e}")
            self.query_rewriter = None
            
        try:
            self.conflict_detector = AdvancedConflictDetector()
            logger.info("✅ Conflict detector initialized")
        except Exception as e:
            logger.warning(f"⚠️  Conflict detector not available: {e}")
            self.conflict_detector = None
        
        # Mark as initialized if at least core components work
        if self.temporal_retriever or self.graph_retriever:
            self.integration_status["retrievers_initialized"] = True
            logger.info("✅ Core retrievers initialized successfully")
        else:
            logger.error("❌ No retrievers could be initialized")
    
    def process_hybrid_query(self, query: str, context: Dict = None) -> Dict:
        """
        Process query using hybrid routing and retrieval
        
        Returns complete response with tier information and performance metrics
        """
        
        start_time = time.time()
        self.performance_stats["total_queries"] += 1
        
        try:
            # Step 1: Route query to optimal tier
            routing_decision = self.query_router.route_query(query, context)
            primary_tier = routing_decision["primary_tier"]
            fallback_tiers = routing_decision["fallback_tiers"]
            
            logger.info(f"🎯 Query routed to {primary_tier} tier")
            
            # Step 2: Attempt retrieval with primary tier
            response = self._attempt_retrieval(query, primary_tier, routing_decision)
            
            # Step 3: Fallback if needed
            if not response["success"] and len(fallback_tiers) > 1:
                logger.info(f"🔄 Attempting fallback to {fallback_tiers[1]} tier")
                response = self._attempt_retrieval(query, fallback_tiers[1], routing_decision)
                self.performance_stats["fallback_events"] += 1
            
            # Step 4: Process and enhance response
            if response["success"]:
                enhanced_response = self._enhance_response(response, routing_decision)
            else:
                enhanced_response = self._create_error_response(query, routing_decision)
            
            # Step 5: Update performance statistics
            processing_time = (time.time() - start_time) * 1000
            self._update_performance_stats(primary_tier, processing_time, response["success"])
            
            # Add metadata to response
            enhanced_response.update({
                "routing_info": routing_decision,
                "processing_time_ms": round(processing_time, 2),
                "tier_used": response.get("tier_used", primary_tier),
                "fallback_used": response.get("fallback_used", False)
            })
            
            return enhanced_response
            
        except Exception as e:
            logger.error(f"❌ Query processing failed: {e}")
            return self._create_error_response(query, {"error": str(e)})
    
    def _attempt_retrieval(self, query: str, tier: str, routing_decision: Dict) -> Dict:
        """Attempt retrieval from specified tier"""
        
        try:
            if tier == "current":
                return self._retrieve_from_current_tier(query)
            elif tier == "complete":
                return self._retrieve_from_complete_tier(query)
            elif tier == "graph":
                return self._retrieve_from_graph_tier(query)
            else:
                raise ValueError(f"Unknown tier: {tier}")
                
        except Exception as e:
            logger.error(f"❌ Retrieval from {tier} tier failed: {e}")
            return {"success": False, "error": str(e), "tier_used": tier}
    
    def _retrieve_from_current_tier(self, query: str) -> Dict:
        """Retrieve from Current tier (performance-optimized)"""
        
        # Use TemporalRetriever with current-only filter
        if self.temporal_retriever:
            # Modify query to force current version selection
            current_query = f"{query} --current-only"
            
            try:
                results = self.temporal_retriever.search_legal_documents(
                    query=current_query,
                    limit=10,
                    include_metadata=False  # Performance optimization
                )
                
                return {
                    "success": True,
                    "results": results,
                    "tier_used": "current",
                    "result_count": len(results),
                    "fallback_used": False
                }
                
            except Exception as e:
                return {"success": False, "error": str(e), "tier_used": "current"}
        
        return {"success": False, "error": "TemporalRetriever not available", "tier_used": "current"}
    
    def _retrieve_from_complete_tier(self, query: str) -> Dict:
        """Retrieve from Complete tier (temporal-aware)"""
        
        if self.temporal_retriever:
            try:
                results = self.temporal_retriever.search_legal_documents(
                    query=query,
                    limit=15,
                    include_metadata=True,
                    temporal_aware=True
                )
                
                return {
                    "success": True,
                    "results": results,
                    "tier_used": "complete", 
                    "result_count": len(results),
                    "fallback_used": False,
                    "temporal_context": True
                }
                
            except Exception as e:
                return {"success": False, "error": str(e), "tier_used": "complete"}
        
        return {"success": False, "error": "TemporalRetriever not available", "tier_used": "complete"}
    
    def _retrieve_from_graph_tier(self, query: str) -> Dict:
        """Retrieve from Graph tier (relationship-focused)"""
        
        if self.graph_retriever:
            try:
                # Use graph retriever for relationship queries with correct method name and parameters
                graph_results = self.graph_retriever.multi_domain_search(
                    query,  # positional parameter
                    max_results=5,
                    enable_cross_law=True
                )
                
                return {
                    "success": True,
                    "results": graph_results,
                    "tier_used": "graph",
                    "result_count": len(graph_results),
                    "fallback_used": False,
                    "graph_metadata": {
                        "entities_found": len([r for r in graph_results if hasattr(r, 'primary_result')]),
                        "relations_explored": sum(len(r.cross_law_relations) for r in graph_results if hasattr(r, 'cross_law_relations')),
                        "cross_law_detected": any(r.cross_law_relations for r in graph_results if hasattr(r, 'cross_law_relations'))
                    }
                }
                
            except Exception as e:
                return {"success": False, "error": str(e), "tier_used": "graph"}
        
        return {"success": False, "error": "GraphRetriever not available", "tier_used": "graph"}
    
    def _enhance_response(self, response: Dict, routing_decision: Dict) -> Dict:
        """Enhance response with additional processing"""
        
        enhanced = response.copy()
        
        # Add query rewriting if available
        if self.query_rewriter and response["success"]:
            try:
                rewrite_suggestions = self.query_rewriter.generate_rewrite_suggestions(
                    response.get("original_query", ""),
                    complexity_level="dynamic"
                )
                enhanced["rewrite_suggestions"] = rewrite_suggestions
            except Exception as e:
                logger.warning(f"⚠️  Query rewriting failed: {e}")
        
        # Add conflict detection if available
        if self.conflict_detector and response["success"]:
            try:
                conflicts = self.conflict_detector.detect_conflicts(
                    response.get("results", [])
                )
                enhanced["conflict_analysis"] = conflicts
            except Exception as e:
                logger.warning(f"⚠️  Conflict detection failed: {e}")
        
        return enhanced
    
    def _create_error_response(self, query: str, routing_info: Dict) -> Dict:
        """Create standardized error response"""
        
        return {
            "success": False,
            "error": "Query processing failed",
            "query": query,
            "routing_info": routing_info,
            "fallback_attempted": True,
            "suggestions": [
                "Try rephrasing the query",
                "Check if the requested law/paragraph exists",
                "Use more specific terminology"
            ]
        }
    
    def _update_performance_stats(self, tier: str, processing_time: float, success: bool):
        """Update performance tracking statistics"""
        
        if success:
            self.performance_stats["tier_usage"][tier] += 1
            self.performance_stats["response_times"].append(processing_time)
            self.performance_stats["routing_accuracy"].append(1.0)
        else:
            self.performance_stats["routing_accuracy"].append(0.0)
    
    def upload_new_version(self, jsonl_file_path: str, law_domain: str) -> Dict:
        """Upload new law version using hybrid workflow"""
        
        if not self.version_manager:
            return {"error": "Version manager not initialized"}
        
        logger.info(f"📤 Uploading new version for {law_domain}")
        
        try:
            upload_stats = self.version_manager.upload_new_version(jsonl_file_path, law_domain)
            
            # Update domain tracking
            if upload_stats.get("version_info"):
                self._update_domain_tracking(law_domain, upload_stats["version_info"])
            
            return upload_stats
            
        except Exception as e:
            logger.error(f"❌ Upload failed: {e}")
            return {"error": str(e)}
    
    def get_system_status(self) -> Dict:
        """Get comprehensive system status"""
        
        # Calculate performance metrics
        avg_response_time = 0
        if self.performance_stats["response_times"]:
            avg_response_time = sum(self.performance_stats["response_times"]) / len(self.performance_stats["response_times"])
        
        routing_accuracy = 0
        if self.performance_stats["routing_accuracy"]:
            routing_accuracy = sum(self.performance_stats["routing_accuracy"]) / len(self.performance_stats["routing_accuracy"])
        
        # Tier usage percentages
        total_tier_usage = sum(self.performance_stats["tier_usage"].values())
        tier_percentages = {}
        if total_tier_usage > 0:
            tier_percentages = {
                tier: (count / total_tier_usage) * 100 
                for tier, count in self.performance_stats["tier_usage"].items()
            }
        
        return {
            "integration_status": self.integration_status,
            "performance_metrics": {
                "total_queries_processed": self.performance_stats["total_queries"],
                "average_response_time_ms": round(avg_response_time, 2),
                "routing_accuracy_percent": round(routing_accuracy * 100, 1),
                "fallback_usage_percent": round((self.performance_stats["fallback_events"] / max(1, self.performance_stats["total_queries"])) * 100, 1),
                "tier_usage_distribution": tier_percentages
            },
            "database_info": {
                "connected": self.integration_status["database_connected"],
                "schemas_ready": self.integration_status["schemas_created"],
                "active_domains": list(self.db_manager.law_domains.keys())
            },
            "components_status": {
                "temporal_retriever": self.temporal_retriever is not None,
                "graph_retriever": self.graph_retriever is not None,
                "query_rewriter": self.query_rewriter is not None,
                "conflict_detector": self.conflict_detector is not None,
                "version_manager": self.version_manager is not None
            }
        }
    
    def benchmark_tiers(self, test_query: str, iterations: int = 5) -> Dict:
        """Benchmark performance across all tiers"""
        
        benchmark_results = {"current": [], "complete": [], "graph": []}
        
        for tier in benchmark_results.keys():
            logger.info(f"🔍 Benchmarking {tier} tier...")
            
            for i in range(iterations):
                start_time = time.time()
                
                try:
                    response = self._attempt_retrieval(test_query, tier, {})
                    processing_time = (time.time() - start_time) * 1000
                    
                    benchmark_results[tier].append({
                        "iteration": i + 1,
                        "response_time_ms": round(processing_time, 2),
                        "success": response["success"],
                        "result_count": response.get("result_count", 0)
                    })
                    
                except Exception as e:
                    benchmark_results[tier].append({
                        "iteration": i + 1,
                        "response_time_ms": -1,
                        "success": False,
                        "error": str(e)
                    })
        
        # Calculate statistics
        benchmark_stats = {}
        for tier, results in benchmark_results.items():
            successful_results = [r for r in results if r["success"]]
            
            if successful_results:
                response_times = [r["response_time_ms"] for r in successful_results]
                benchmark_stats[tier] = {
                    "avg_response_time_ms": round(sum(response_times) / len(response_times), 2),
                    "min_response_time_ms": min(response_times),
                    "max_response_time_ms": max(response_times),
                    "success_rate_percent": round((len(successful_results) / iterations) * 100, 1),
                    "total_iterations": iterations
                }
            else:
                benchmark_stats[tier] = {
                    "avg_response_time_ms": -1,
                    "success_rate_percent": 0,
                    "total_iterations": iterations,
                    "error": "All iterations failed"
                }
        
        return {
            "test_query": test_query,
            "benchmark_stats": benchmark_stats,
            "raw_results": benchmark_results
        }
    
    def _update_domain_tracking(self, law_domain: str, version_info: Dict):
        """Update domain version tracking"""
        
        if law_domain in self.db_manager.law_domains:
            self.db_manager.law_domains[law_domain]["current_version"] = version_info.get("law_version")
            self.db_manager.law_domains[law_domain]["last_updated"] = version_info.get("upload_timestamp")

def create_integration_manager() -> HybridIntegrationManager:
    """Factory function to create and initialize integration manager"""
    
    manager = HybridIntegrationManager()
    
    if manager.initialize_system():
        return manager
    else:
        raise RuntimeError("Failed to initialize hybrid integration manager")

if __name__ == "__main__":
    # Test integration manager
    try:
        manager = create_integration_manager()
        
        # Test query processing
        test_queries = [
            "Hvad siger ligningslovens §16?",
            "Sammenlign §16 version 2020 med 2024",
            "Find paragraffer relateret til §33A"
        ]
        
        print("🧪 Testing Hybrid Integration Manager...")
        print("=" * 60)
        
        for query in test_queries:
            print(f"\n🔍 Query: {query}")
            response = manager.process_hybrid_query(query)
            
            print(f"   ✅ Success: {response['success']}")
            print(f"   🎯 Tier Used: {response.get('tier_used', 'unknown')}")
            print(f"   ⏱️  Time: {response.get('processing_time_ms', 0)}ms")
            
        # Show system status
        print("\n" + "=" * 60)
        print("📊 System Status:")
        status = manager.get_system_status()
        print(f"   Total Queries: {status['performance_metrics']['total_queries_processed']}")
        print(f"   Avg Response: {status['performance_metrics']['average_response_time_ms']}ms")
        print(f"   Routing Accuracy: {status['performance_metrics']['routing_accuracy_percent']}%")
        
    except Exception as e:
        print(f"❌ Integration test failed: {e}") 