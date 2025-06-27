#!/usr/bin/env python3
"""
Strategy Planner - Plan execution strategy for decomposed queries
Coordinates search strategies and resource allocation for sub-queries
"""

from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum

from .subquery_generator import SubQuery, DecompositionResult, SubqueryType

class ExecutionStrategy(Enum):
    """Query execution strategies"""
    SEQUENTIAL = "sequential"        # Execute sub-queries one by one
    PARALLEL = "parallel"           # Execute independent sub-queries in parallel
    DEPENDENCY_AWARE = "dependency_aware"  # Respect dependencies between sub-queries
    ADAPTIVE = "adaptive"           # Adapt based on intermediate results

class ResourcePriority(Enum):
    """Resource allocation priorities"""
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"

@dataclass
class ExecutionPlan:
    """Plan for executing a decomposed query"""
    original_query: str
    execution_strategy: ExecutionStrategy
    execution_order: List[List[int]]  # Groups of sub-query IDs to execute together
    resource_allocation: Dict[int, ResourcePriority]
    estimated_time: float
    estimated_tokens: int
    risk_assessment: str
    fallback_strategy: str
    metadata: Dict

@dataclass
class SubqueryExecution:
    """Execution details for a single sub-query"""
    subquery: SubQuery
    search_limit: int
    timeout_seconds: float
    retry_count: int
    fallback_strategies: List[str]
    resource_priority: ResourcePriority

class StrategyPlanner:
    """
    Plan optimal execution strategy for decomposed queries
    """
    
    def __init__(self, verbose: bool = False):
        """
        Initialize strategy planner
        
        Args:
            verbose: Print debug information
        """
        self.verbose = verbose
        
        # Time estimates per search type (seconds)
        self.time_estimates = {
            "paragraph_first": 1.5,
            "semantic": 2.0,
            "semantic_with_paragraph_backup": 2.5,
            "keyword": 1.0,
            "auto": 2.0
        }
        
        # Token estimates per search type
        self.token_estimates = {
            "paragraph_first": 0,      # No LLM usage
            "semantic": 1000,          # Embedding only
            "semantic_with_paragraph_backup": 1000,
            "keyword": 0,              # No LLM usage
            "auto": 1000
        }
        
        if verbose:
            print("✅ Strategy Planner initialized")
    
    def plan_execution(self, decomposition: DecompositionResult) -> ExecutionPlan:
        """
        Create optimal execution plan for decomposed query
        
        Args:
            decomposition: Decomposition result to plan for
            
        Returns:
            ExecutionPlan with detailed execution strategy
        """
        if self.verbose:
            print(f"📋 Planning execution for {len(decomposition.sub_queries)} sub-queries")
        
        # If no decomposition needed, use direct strategy
        if not decomposition.needs_decomposition:
            return self._create_direct_plan(decomposition)
        
        # Analyze dependencies between sub-queries
        dependency_graph = self._build_dependency_graph(decomposition.sub_queries)
        
        # Choose execution strategy
        execution_strategy = self._choose_execution_strategy(
            decomposition.sub_queries, dependency_graph
        )
        
        # Create execution order based on dependencies
        execution_order = self._create_execution_order(
            decomposition.sub_queries, dependency_graph, execution_strategy
        )
        
        # Allocate resources based on priority
        resource_allocation = self._allocate_resources(decomposition.sub_queries)
        
        # Estimate time and tokens
        estimated_time = self._estimate_total_time(
            decomposition.sub_queries, execution_strategy
        )
        estimated_tokens = self._estimate_total_tokens(decomposition.sub_queries)
        
        # Assess risks and create fallback strategy
        risk_assessment = self._assess_risks(decomposition.sub_queries, execution_strategy)
        fallback_strategy = self._create_fallback_strategy(decomposition)
        
        plan = ExecutionPlan(
            original_query=decomposition.original_query,
            execution_strategy=execution_strategy,
            execution_order=execution_order,
            resource_allocation=resource_allocation,
            estimated_time=estimated_time,
            estimated_tokens=estimated_tokens,
            risk_assessment=risk_assessment,
            fallback_strategy=fallback_strategy,
            metadata={
                "subquery_count": len(decomposition.sub_queries),
                "has_dependencies": len(dependency_graph) > 0,
                "complexity_score": decomposition.complexity_score,
                "synthesis_strategy": decomposition.synthesis_strategy
            }
        )
        
        if self.verbose:
            print(f"   ✅ Created {execution_strategy.value} execution plan")
            print(f"   ⏱️ Estimated time: {estimated_time:.1f}s")
            print(f"   🔢 Estimated tokens: {estimated_tokens}")
        
        return plan
    
    def create_subquery_executions(self, plan: ExecutionPlan, sub_queries: List[SubQuery]) -> List[SubqueryExecution]:
        """
        Create detailed execution specifications for each sub-query
        
        Args:
            plan: Execution plan
            sub_queries: List of sub-queries to execute
            
        Returns:
            List of SubqueryExecution objects
        """
        executions = []
        
        for subquery in sub_queries:
            # Get resource priority
            resource_priority = plan.resource_allocation.get(
                subquery.id, ResourcePriority.MEDIUM
            )
            
            # Determine search limit based on priority and type
            search_limit = self._determine_search_limit(subquery, resource_priority)
            
            # Set timeout based on priority
            timeout_seconds = self._determine_timeout(subquery, resource_priority)
            
            # Determine retry count
            retry_count = 2 if resource_priority == ResourcePriority.HIGH else 1
            
            # Create fallback strategies
            fallback_strategies = self._create_subquery_fallbacks(subquery)
            
            execution = SubqueryExecution(
                subquery=subquery,
                search_limit=search_limit,
                timeout_seconds=timeout_seconds,
                retry_count=retry_count,
                fallback_strategies=fallback_strategies,
                resource_priority=resource_priority
            )
            
            executions.append(execution)
        
        return executions
    
    def _create_direct_plan(self, decomposition: DecompositionResult) -> ExecutionPlan:
        """Create plan for direct (non-decomposed) execution"""
        return ExecutionPlan(
            original_query=decomposition.original_query,
            execution_strategy=ExecutionStrategy.SEQUENTIAL,
            execution_order=[],
            resource_allocation={},
            estimated_time=2.0,
            estimated_tokens=1000,
            risk_assessment="low",
            fallback_strategy="direct_search",
            metadata={
                "subquery_count": 0,
                "has_dependencies": False,
                "complexity_score": decomposition.complexity_score,
                "direct_execution": True
            }
        )
    
    def _build_dependency_graph(self, sub_queries: List[SubQuery]) -> Dict[int, List[int]]:
        """Build dependency graph between sub-queries"""
        dependency_graph = {}
        
        for subquery in sub_queries:
            if subquery.dependencies:
                dependency_graph[subquery.id] = subquery.dependencies
        
        return dependency_graph
    
    def _choose_execution_strategy(self, sub_queries: List[SubQuery], dependency_graph: Dict[int, List[int]]) -> ExecutionStrategy:
        """Choose optimal execution strategy"""
        
        # If no dependencies, can execute in parallel
        if not dependency_graph:
            if len(sub_queries) <= 2:
                return ExecutionStrategy.PARALLEL
            else:
                return ExecutionStrategy.SEQUENTIAL
        
        # If there are dependencies, use dependency-aware strategy
        return ExecutionStrategy.DEPENDENCY_AWARE
    
    def _create_execution_order(self, sub_queries: List[SubQuery], dependency_graph: Dict[int, List[int]], strategy: ExecutionStrategy) -> List[List[int]]:
        """Create execution order based on strategy and dependencies"""
        
        if strategy == ExecutionStrategy.SEQUENTIAL:
            # Execute one by one in order
            return [[sq.id] for sq in sub_queries]
        
        elif strategy == ExecutionStrategy.PARALLEL:
            # Execute all together
            return [[sq.id for sq in sub_queries]]
        
        elif strategy == ExecutionStrategy.DEPENDENCY_AWARE:
            # Topological sort considering dependencies
            return self._topological_sort(sub_queries, dependency_graph)
        
        else:  # ADAPTIVE
            # Start with high priority, then adapt
            high_priority = [sq.id for sq in sub_queries if sq.priority == "high"]
            medium_priority = [sq.id for sq in sub_queries if sq.priority == "medium"]
            low_priority = [sq.id for sq in sub_queries if sq.priority == "low"]
            
            execution_order = []
            if high_priority:
                execution_order.append(high_priority)
            if medium_priority:
                execution_order.append(medium_priority)
            if low_priority:
                execution_order.append(low_priority)
            
            return execution_order
    
    def _topological_sort(self, sub_queries: List[SubQuery], dependency_graph: Dict[int, List[int]]) -> List[List[int]]:
        """Perform topological sort to respect dependencies"""
        
        # Simple implementation: group by dependency level
        all_ids = {sq.id for sq in sub_queries}
        execution_order = []
        processed = set()
        
        while len(processed) < len(all_ids):
            # Find sub-queries with no unprocessed dependencies
            ready = []
            for sq_id in all_ids - processed:
                dependencies = dependency_graph.get(sq_id, [])
                if all(dep_id in processed for dep_id in dependencies):
                    ready.append(sq_id)
            
            if not ready:
                # Break circular dependencies - add remaining
                ready = list(all_ids - processed)
            
            execution_order.append(ready)
            processed.update(ready)
        
        return execution_order
    
    def _allocate_resources(self, sub_queries: List[SubQuery]) -> Dict[int, ResourcePriority]:
        """Allocate resource priorities to sub-queries"""
        allocation = {}
        
        for subquery in sub_queries:
            if subquery.priority == "high":
                allocation[subquery.id] = ResourcePriority.HIGH
            elif subquery.priority == "medium":
                allocation[subquery.id] = ResourcePriority.MEDIUM
            else:
                allocation[subquery.id] = ResourcePriority.LOW
        
        return allocation
    
    def _estimate_total_time(self, sub_queries: List[SubQuery], strategy: ExecutionStrategy) -> float:
        """Estimate total execution time"""
        
        individual_times = []
        for subquery in sub_queries:
            base_time = self.time_estimates.get(subquery.search_strategy, 2.0)
            # Add complexity modifier
            adjusted_time = base_time * (1 + subquery.estimated_complexity)
            individual_times.append(adjusted_time)
        
        if strategy == ExecutionStrategy.PARALLEL:
            # Time is max of parallel executions
            return max(individual_times) if individual_times else 2.0
        else:
            # Time is sum for sequential execution
            return sum(individual_times)
    
    def _estimate_total_tokens(self, sub_queries: List[SubQuery]) -> int:
        """Estimate total token usage"""
        total_tokens = 0
        
        for subquery in sub_queries:
            base_tokens = self.token_estimates.get(subquery.search_strategy, 1000)
            total_tokens += base_tokens
        
        # Add synthesis overhead
        total_tokens += 500 * len(sub_queries)
        
        return total_tokens
    
    def _assess_risks(self, sub_queries: List[SubQuery], strategy: ExecutionStrategy) -> str:
        """Assess execution risks"""
        
        risk_factors = []
        
        # High complexity risk
        high_complexity_count = sum(1 for sq in sub_queries if sq.estimated_complexity > 0.7)
        if high_complexity_count > len(sub_queries) * 0.5:
            risk_factors.append("high_complexity")
        
        # Dependency risk
        dependent_count = sum(1 for sq in sub_queries if sq.dependencies)
        if dependent_count > 0:
            risk_factors.append("dependencies")
        
        # LLM dependency risk
        llm_dependent_count = sum(1 for sq in sub_queries if sq.search_strategy in ["semantic", "semantic_with_paragraph_backup"])
        if llm_dependent_count > len(sub_queries) * 0.7:
            risk_factors.append("llm_dependent")
        
        if not risk_factors:
            return "low"
        elif len(risk_factors) == 1:
            return "medium"
        else:
            return "high"
    
    def _create_fallback_strategy(self, decomposition: DecompositionResult) -> str:
        """Create fallback strategy if decomposition fails"""
        
        if decomposition.complexity_score > 0.7:
            return "semantic_search_with_expansion"
        else:
            return "direct_search"
    
    def _determine_search_limit(self, subquery: SubQuery, priority: ResourcePriority) -> int:
        """Determine search limit based on priority and type"""
        
        base_limits = {
            ResourcePriority.HIGH: 5,
            ResourcePriority.MEDIUM: 3,
            ResourcePriority.LOW: 2
        }
        
        base_limit = base_limits[priority]
        
        # Adjust based on sub-query type
        if subquery.type == SubqueryType.DEFINITION:
            return base_limit + 1
        elif subquery.type == SubqueryType.COMPARISON:
            return base_limit + 2
        else:
            return base_limit
    
    def _determine_timeout(self, subquery: SubQuery, priority: ResourcePriority) -> float:
        """Determine timeout based on priority"""
        
        base_timeouts = {
            ResourcePriority.HIGH: 10.0,
            ResourcePriority.MEDIUM: 7.0,
            ResourcePriority.LOW: 5.0
        }
        
        return base_timeouts[priority]
    
    def _create_subquery_fallbacks(self, subquery: SubQuery) -> List[str]:
        """Create fallback strategies for a sub-query"""
        
        fallbacks = []
        
        # Primary strategy fallbacks
        if subquery.search_strategy == "semantic_with_paragraph_backup":
            fallbacks = ["semantic", "paragraph_first", "keyword"]
        elif subquery.search_strategy == "semantic":
            fallbacks = ["keyword", "paragraph_first"]
        elif subquery.search_strategy == "paragraph_first":
            fallbacks = ["semantic", "keyword"]
        else:
            fallbacks = ["semantic", "keyword"]
        
        return fallbacks 
"""
Strategy Planner - Plan execution strategy for decomposed queries
Coordinates search strategies and resource allocation for sub-queries
"""

from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum

from .subquery_generator import SubQuery, DecompositionResult, SubqueryType

class ExecutionStrategy(Enum):
    """Query execution strategies"""
    SEQUENTIAL = "sequential"        # Execute sub-queries one by one
    PARALLEL = "parallel"           # Execute independent sub-queries in parallel
    DEPENDENCY_AWARE = "dependency_aware"  # Respect dependencies between sub-queries
    ADAPTIVE = "adaptive"           # Adapt based on intermediate results

class ResourcePriority(Enum):
    """Resource allocation priorities"""
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"

@dataclass
class ExecutionPlan:
    """Plan for executing a decomposed query"""
    original_query: str
    execution_strategy: ExecutionStrategy
    execution_order: List[List[int]]  # Groups of sub-query IDs to execute together
    resource_allocation: Dict[int, ResourcePriority]
    estimated_time: float
    estimated_tokens: int
    risk_assessment: str
    fallback_strategy: str
    metadata: Dict

@dataclass
class SubqueryExecution:
    """Execution details for a single sub-query"""
    subquery: SubQuery
    search_limit: int
    timeout_seconds: float
    retry_count: int
    fallback_strategies: List[str]
    resource_priority: ResourcePriority

class StrategyPlanner:
    """
    Plan optimal execution strategy for decomposed queries
    """
    
    def __init__(self, verbose: bool = False):
        """
        Initialize strategy planner
        
        Args:
            verbose: Print debug information
        """
        self.verbose = verbose
        
        # Time estimates per search type (seconds)
        self.time_estimates = {
            "paragraph_first": 1.5,
            "semantic": 2.0,
            "semantic_with_paragraph_backup": 2.5,
            "keyword": 1.0,
            "auto": 2.0
        }
        
        # Token estimates per search type
        self.token_estimates = {
            "paragraph_first": 0,      # No LLM usage
            "semantic": 1000,          # Embedding only
            "semantic_with_paragraph_backup": 1000,
            "keyword": 0,              # No LLM usage
            "auto": 1000
        }
        
        if verbose:
            print("✅ Strategy Planner initialized")
    
    def plan_execution(self, decomposition: DecompositionResult) -> ExecutionPlan:
        """
        Create optimal execution plan for decomposed query
        
        Args:
            decomposition: Decomposition result to plan for
            
        Returns:
            ExecutionPlan with detailed execution strategy
        """
        if self.verbose:
            print(f"📋 Planning execution for {len(decomposition.sub_queries)} sub-queries")
        
        # If no decomposition needed, use direct strategy
        if not decomposition.needs_decomposition:
            return self._create_direct_plan(decomposition)
        
        # Analyze dependencies between sub-queries
        dependency_graph = self._build_dependency_graph(decomposition.sub_queries)
        
        # Choose execution strategy
        execution_strategy = self._choose_execution_strategy(
            decomposition.sub_queries, dependency_graph
        )
        
        # Create execution order based on dependencies
        execution_order = self._create_execution_order(
            decomposition.sub_queries, dependency_graph, execution_strategy
        )
        
        # Allocate resources based on priority
        resource_allocation = self._allocate_resources(decomposition.sub_queries)
        
        # Estimate time and tokens
        estimated_time = self._estimate_total_time(
            decomposition.sub_queries, execution_strategy
        )
        estimated_tokens = self._estimate_total_tokens(decomposition.sub_queries)
        
        # Assess risks and create fallback strategy
        risk_assessment = self._assess_risks(decomposition.sub_queries, execution_strategy)
        fallback_strategy = self._create_fallback_strategy(decomposition)
        
        plan = ExecutionPlan(
            original_query=decomposition.original_query,
            execution_strategy=execution_strategy,
            execution_order=execution_order,
            resource_allocation=resource_allocation,
            estimated_time=estimated_time,
            estimated_tokens=estimated_tokens,
            risk_assessment=risk_assessment,
            fallback_strategy=fallback_strategy,
            metadata={
                "subquery_count": len(decomposition.sub_queries),
                "has_dependencies": len(dependency_graph) > 0,
                "complexity_score": decomposition.complexity_score,
                "synthesis_strategy": decomposition.synthesis_strategy
            }
        )
        
        if self.verbose:
            print(f"   ✅ Created {execution_strategy.value} execution plan")
            print(f"   ⏱️ Estimated time: {estimated_time:.1f}s")
            print(f"   🔢 Estimated tokens: {estimated_tokens}")
        
        return plan
    
    def create_subquery_executions(self, plan: ExecutionPlan, sub_queries: List[SubQuery]) -> List[SubqueryExecution]:
        """
        Create detailed execution specifications for each sub-query
        
        Args:
            plan: Execution plan
            sub_queries: List of sub-queries to execute
            
        Returns:
            List of SubqueryExecution objects
        """
        executions = []
        
        for subquery in sub_queries:
            # Get resource priority
            resource_priority = plan.resource_allocation.get(
                subquery.id, ResourcePriority.MEDIUM
            )
            
            # Determine search limit based on priority and type
            search_limit = self._determine_search_limit(subquery, resource_priority)
            
            # Set timeout based on priority
            timeout_seconds = self._determine_timeout(subquery, resource_priority)
            
            # Determine retry count
            retry_count = 2 if resource_priority == ResourcePriority.HIGH else 1
            
            # Create fallback strategies
            fallback_strategies = self._create_subquery_fallbacks(subquery)
            
            execution = SubqueryExecution(
                subquery=subquery,
                search_limit=search_limit,
                timeout_seconds=timeout_seconds,
                retry_count=retry_count,
                fallback_strategies=fallback_strategies,
                resource_priority=resource_priority
            )
            
            executions.append(execution)
        
        return executions
    
    def _create_direct_plan(self, decomposition: DecompositionResult) -> ExecutionPlan:
        """Create plan for direct (non-decomposed) execution"""
        return ExecutionPlan(
            original_query=decomposition.original_query,
            execution_strategy=ExecutionStrategy.SEQUENTIAL,
            execution_order=[],
            resource_allocation={},
            estimated_time=2.0,
            estimated_tokens=1000,
            risk_assessment="low",
            fallback_strategy="direct_search",
            metadata={
                "subquery_count": 0,
                "has_dependencies": False,
                "complexity_score": decomposition.complexity_score,
                "direct_execution": True
            }
        )
    
    def _build_dependency_graph(self, sub_queries: List[SubQuery]) -> Dict[int, List[int]]:
        """Build dependency graph between sub-queries"""
        dependency_graph = {}
        
        for subquery in sub_queries:
            if subquery.dependencies:
                dependency_graph[subquery.id] = subquery.dependencies
        
        return dependency_graph
    
    def _choose_execution_strategy(self, sub_queries: List[SubQuery], dependency_graph: Dict[int, List[int]]) -> ExecutionStrategy:
        """Choose optimal execution strategy"""
        
        # If no dependencies, can execute in parallel
        if not dependency_graph:
            if len(sub_queries) <= 2:
                return ExecutionStrategy.PARALLEL
            else:
                return ExecutionStrategy.SEQUENTIAL
        
        # If there are dependencies, use dependency-aware strategy
        return ExecutionStrategy.DEPENDENCY_AWARE
    
    def _create_execution_order(self, sub_queries: List[SubQuery], dependency_graph: Dict[int, List[int]], strategy: ExecutionStrategy) -> List[List[int]]:
        """Create execution order based on strategy and dependencies"""
        
        if strategy == ExecutionStrategy.SEQUENTIAL:
            # Execute one by one in order
            return [[sq.id] for sq in sub_queries]
        
        elif strategy == ExecutionStrategy.PARALLEL:
            # Execute all together
            return [[sq.id for sq in sub_queries]]
        
        elif strategy == ExecutionStrategy.DEPENDENCY_AWARE:
            # Topological sort considering dependencies
            return self._topological_sort(sub_queries, dependency_graph)
        
        else:  # ADAPTIVE
            # Start with high priority, then adapt
            high_priority = [sq.id for sq in sub_queries if sq.priority == "high"]
            medium_priority = [sq.id for sq in sub_queries if sq.priority == "medium"]
            low_priority = [sq.id for sq in sub_queries if sq.priority == "low"]
            
            execution_order = []
            if high_priority:
                execution_order.append(high_priority)
            if medium_priority:
                execution_order.append(medium_priority)
            if low_priority:
                execution_order.append(low_priority)
            
            return execution_order
    
    def _topological_sort(self, sub_queries: List[SubQuery], dependency_graph: Dict[int, List[int]]) -> List[List[int]]:
        """Perform topological sort to respect dependencies"""
        
        # Simple implementation: group by dependency level
        all_ids = {sq.id for sq in sub_queries}
        execution_order = []
        processed = set()
        
        while len(processed) < len(all_ids):
            # Find sub-queries with no unprocessed dependencies
            ready = []
            for sq_id in all_ids - processed:
                dependencies = dependency_graph.get(sq_id, [])
                if all(dep_id in processed for dep_id in dependencies):
                    ready.append(sq_id)
            
            if not ready:
                # Break circular dependencies - add remaining
                ready = list(all_ids - processed)
            
            execution_order.append(ready)
            processed.update(ready)
        
        return execution_order
    
    def _allocate_resources(self, sub_queries: List[SubQuery]) -> Dict[int, ResourcePriority]:
        """Allocate resource priorities to sub-queries"""
        allocation = {}
        
        for subquery in sub_queries:
            if subquery.priority == "high":
                allocation[subquery.id] = ResourcePriority.HIGH
            elif subquery.priority == "medium":
                allocation[subquery.id] = ResourcePriority.MEDIUM
            else:
                allocation[subquery.id] = ResourcePriority.LOW
        
        return allocation
    
    def _estimate_total_time(self, sub_queries: List[SubQuery], strategy: ExecutionStrategy) -> float:
        """Estimate total execution time"""
        
        individual_times = []
        for subquery in sub_queries:
            base_time = self.time_estimates.get(subquery.search_strategy, 2.0)
            # Add complexity modifier
            adjusted_time = base_time * (1 + subquery.estimated_complexity)
            individual_times.append(adjusted_time)
        
        if strategy == ExecutionStrategy.PARALLEL:
            # Time is max of parallel executions
            return max(individual_times) if individual_times else 2.0
        else:
            # Time is sum for sequential execution
            return sum(individual_times)
    
    def _estimate_total_tokens(self, sub_queries: List[SubQuery]) -> int:
        """Estimate total token usage"""
        total_tokens = 0
        
        for subquery in sub_queries:
            base_tokens = self.token_estimates.get(subquery.search_strategy, 1000)
            total_tokens += base_tokens
        
        # Add synthesis overhead
        total_tokens += 500 * len(sub_queries)
        
        return total_tokens
    
    def _assess_risks(self, sub_queries: List[SubQuery], strategy: ExecutionStrategy) -> str:
        """Assess execution risks"""
        
        risk_factors = []
        
        # High complexity risk
        high_complexity_count = sum(1 for sq in sub_queries if sq.estimated_complexity > 0.7)
        if high_complexity_count > len(sub_queries) * 0.5:
            risk_factors.append("high_complexity")
        
        # Dependency risk
        dependent_count = sum(1 for sq in sub_queries if sq.dependencies)
        if dependent_count > 0:
            risk_factors.append("dependencies")
        
        # LLM dependency risk
        llm_dependent_count = sum(1 for sq in sub_queries if sq.search_strategy in ["semantic", "semantic_with_paragraph_backup"])
        if llm_dependent_count > len(sub_queries) * 0.7:
            risk_factors.append("llm_dependent")
        
        if not risk_factors:
            return "low"
        elif len(risk_factors) == 1:
            return "medium"
        else:
            return "high"
    
    def _create_fallback_strategy(self, decomposition: DecompositionResult) -> str:
        """Create fallback strategy if decomposition fails"""
        
        if decomposition.complexity_score > 0.7:
            return "semantic_search_with_expansion"
        else:
            return "direct_search"
    
    def _determine_search_limit(self, subquery: SubQuery, priority: ResourcePriority) -> int:
        """Determine search limit based on priority and type"""
        
        base_limits = {
            ResourcePriority.HIGH: 5,
            ResourcePriority.MEDIUM: 3,
            ResourcePriority.LOW: 2
        }
        
        base_limit = base_limits[priority]
        
        # Adjust based on sub-query type
        if subquery.type == SubqueryType.DEFINITION:
            return base_limit + 1
        elif subquery.type == SubqueryType.COMPARISON:
            return base_limit + 2
        else:
            return base_limit
    
    def _determine_timeout(self, subquery: SubQuery, priority: ResourcePriority) -> float:
        """Determine timeout based on priority"""
        
        base_timeouts = {
            ResourcePriority.HIGH: 10.0,
            ResourcePriority.MEDIUM: 7.0,
            ResourcePriority.LOW: 5.0
        }
        
        return base_timeouts[priority]
    
    def _create_subquery_fallbacks(self, subquery: SubQuery) -> List[str]:
        """Create fallback strategies for a sub-query"""
        
        fallbacks = []
        
        # Primary strategy fallbacks
        if subquery.search_strategy == "semantic_with_paragraph_backup":
            fallbacks = ["semantic", "paragraph_first", "keyword"]
        elif subquery.search_strategy == "semantic":
            fallbacks = ["keyword", "paragraph_first"]
        elif subquery.search_strategy == "paragraph_first":
            fallbacks = ["semantic", "keyword"]
        else:
            fallbacks = ["semantic", "keyword"]
        
        return fallbacks 