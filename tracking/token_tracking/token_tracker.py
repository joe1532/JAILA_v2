#!/usr/bin/env python3
"""
TOKEN TRACKER - Comprehensive token usage tracking for RAG system
Tracker OpenAI API forbrug på tværs af alle processer med detaljeret rapportering
"""

import time
import json
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from datetime import datetime
import threading

@dataclass
class TokenUsage:
    """Token usage for a single API call"""
    timestamp: datetime
    process_name: str
    operation_type: str  # 'embedding', 'completion', 'chat'
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0 
    total_tokens: int = 0
    cost_estimate: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass 
class ProcessStats:
    """Statistics for a specific process"""
    process_name: str
    total_calls: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    total_cost: float = 0.0
    operations: List[TokenUsage] = field(default_factory=list)

class TokenTracker:
    """
    Global token tracker for multihop RAG system
    
    Features:
    - Track tokens across all OpenAI API calls
    - Per-process statistics
    - Cost estimation based on current OpenAI pricing
    - Thread-safe operations
    - Export capabilities
    """
    
    # OpenAI Pricing (USD per 1K tokens) - November 2024
    PRICING = {
        'gpt-4o-2024-08-06': {
            'input': 0.0025,
            'output': 0.01
        },
        'gpt-4o': {
            'input': 0.0025,   # Updated: $2.50 per 1K tokens
            'output': 0.01     # Updated: $10.00 per 1K tokens
        },
        'gpt-4o-mini': {
            'input': 0.00015,
            'output': 0.0006
        },
        'text-embedding-3-large': {
            'input': 0.00013,
            'output': 0.0  # Embeddings have no output tokens
        },
        'text-embedding-3-small': {
            'input': 0.00002,
            'output': 0.0
        }
    }
    
    def __init__(self, session_name: str = None):
        """
        Initialize token tracker
        
        Args:
            session_name: Optional session identifier
        """
        self.session_name = session_name or f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.session_start = datetime.now()
        
        # Thread-safe storage
        self._lock = threading.Lock()
        self._process_stats: Dict[str, ProcessStats] = {}
        self._all_operations: List[TokenUsage] = []
        
        print(f"🎯 TokenTracker inicializeret - Session: {self.session_name}")
    
    def track_embedding(self, process_name: str, query: str, response: Any, 
                       model: str = "text-embedding-3-large", metadata: Dict = None) -> TokenUsage:
        """
        Track an embedding API call
        
        Args:
            process_name: Name of the calling process (e.g., "search_engine", "multihop_reasoning")
            query: The input text that was embedded
            response: OpenAI API response object
            model: Model name used
            metadata: Additional metadata (query type, etc.)
            
        Returns:
            TokenUsage object
        """
        usage = response.usage if hasattr(response, 'usage') else None
        
        prompt_tokens = usage.prompt_tokens if usage else len(query.split()) * 1.3  # Estimate
        total_tokens = usage.total_tokens if usage else prompt_tokens
        
        cost = self._calculate_cost(model, prompt_tokens, 0)
        
        token_usage = TokenUsage(
            timestamp=datetime.now(),
            process_name=process_name,
            operation_type="embedding",
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=0,
            total_tokens=total_tokens,
            cost_estimate=cost,
            metadata=metadata or {}
        )
        
        self._record_usage(token_usage)
        return token_usage
    
    def track_completion(self, process_name: str, messages: List, response: Any,
                        model: str = "gpt-4o-2024-08-06", metadata: Dict = None) -> TokenUsage:
        """
        Track a chat completion API call
        
        Args:
            process_name: Name of the calling process  
            messages: Input messages sent to the API
            response: OpenAI API response object or LangChain response
            model: Model name used
            metadata: Additional metadata (hop number, reasoning step, etc.)
            
        Returns:
            TokenUsage object
        """
        # Handle different response formats (OpenAI direct vs LangChain)
        usage = None
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        
        # Try LangChain format first (.usage_metadata)
        if hasattr(response, 'usage_metadata'):
            usage_meta = response.usage_metadata
            prompt_tokens = usage_meta.get('input_tokens', 0)
            completion_tokens = usage_meta.get('output_tokens', 0) 
            total_tokens = usage_meta.get('total_tokens', prompt_tokens + completion_tokens)
            
        # Try LangChain response_metadata.token_usage 
        elif hasattr(response, 'response_metadata') and 'token_usage' in response.response_metadata:
            token_usage = response.response_metadata['token_usage']
            prompt_tokens = token_usage.get('prompt_tokens', 0)
            completion_tokens = token_usage.get('completion_tokens', 0)
            total_tokens = token_usage.get('total_tokens', prompt_tokens + completion_tokens)
        
        # Try OpenAI direct format (.usage)
        elif hasattr(response, 'usage'):
            usage = response.usage
            prompt_tokens = getattr(usage, 'prompt_tokens', 0)
            completion_tokens = getattr(usage, 'completion_tokens', 0)
            total_tokens = getattr(usage, 'total_tokens', prompt_tokens + completion_tokens)
        
        # Fallback: estimate from messages if no usage data
        else:
            print(f"⚠️ WARNING: No usage data found in response for {process_name}")
            print(f"   Response type: {type(response)}")
            print(f"   Response attributes: {[attr for attr in dir(response) if 'usage' in attr.lower()]}")
            
            # Simple estimation
            message_text = " ".join([str(msg) for msg in messages])
            estimated_prompt = len(message_text.split()) * 1.3  # Rough tokens estimate
            estimated_completion = 100  # Default assumption
            
            prompt_tokens = int(estimated_prompt)
            completion_tokens = int(estimated_completion)
            total_tokens = prompt_tokens + completion_tokens
        
        cost = self._calculate_cost(model, prompt_tokens, completion_tokens)
        
        # Debug logging for cost calculation
        if cost == 0.0 and total_tokens > 0:
            print(f"🐛 DEBUG: Cost calculation failed")
            print(f"   Model: {model}")
            print(f"   Prompt tokens: {prompt_tokens}")
            print(f"   Completion tokens: {completion_tokens}")
            print(f"   Available pricing models: {list(self.PRICING.keys())}")
        
        token_usage = TokenUsage(
            timestamp=datetime.now(),
            process_name=process_name,
            operation_type="completion",
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            cost_estimate=cost,
            metadata=metadata or {}
        )
        
        self._record_usage(token_usage)
        return token_usage
    
    def _calculate_cost(self, model: str, prompt_tokens: int, completion_tokens: int) -> float:
        """Calculate estimated cost based on OpenAI pricing"""
        if model not in self.PRICING:
            return 0.0
        
        pricing = self.PRICING[model]
        input_cost = (prompt_tokens / 1000) * pricing['input']
        output_cost = (completion_tokens / 1000) * pricing['output']
        
        return input_cost + output_cost
    
    def _record_usage(self, usage: TokenUsage):
        """Thread-safe recording of token usage"""
        with self._lock:
            # Add to all operations
            self._all_operations.append(usage)
            
            # Update process stats
            if usage.process_name not in self._process_stats:
                self._process_stats[usage.process_name] = ProcessStats(usage.process_name)
            
            stats = self._process_stats[usage.process_name]
            stats.total_calls += 1
            stats.total_prompt_tokens += usage.prompt_tokens
            stats.total_completion_tokens += usage.completion_tokens
            stats.total_tokens += usage.total_tokens
            stats.total_cost += usage.cost_estimate
            stats.operations.append(usage)
    
    def get_process_stats(self, process_name: str) -> Optional[ProcessStats]:
        """Get statistics for a specific process"""
        with self._lock:
            return self._process_stats.get(process_name)
    
    def get_total_stats(self) -> Dict[str, Any]:
        """Get total statistics across all processes"""
        with self._lock:
            total_calls = len(self._all_operations)
            total_prompt_tokens = sum(op.prompt_tokens for op in self._all_operations)
            total_completion_tokens = sum(op.completion_tokens for op in self._all_operations)
            total_tokens = sum(op.total_tokens for op in self._all_operations)
            total_cost = sum(op.cost_estimate for op in self._all_operations)
            
            # Breakdown by model
            model_breakdown = {}
            for op in self._all_operations:
                if op.model not in model_breakdown:
                    model_breakdown[op.model] = {
                        'calls': 0, 'tokens': 0, 'cost': 0.0
                    }
                model_breakdown[op.model]['calls'] += 1
                model_breakdown[op.model]['tokens'] += op.total_tokens
                model_breakdown[op.model]['cost'] += op.cost_estimate
            
            # Breakdown by operation type
            operation_breakdown = {}
            for op in self._all_operations:
                if op.operation_type not in operation_breakdown:
                    operation_breakdown[op.operation_type] = {
                        'calls': 0, 'tokens': 0, 'cost': 0.0
                    }
                operation_breakdown[op.operation_type]['calls'] += 1
                operation_breakdown[op.operation_type]['tokens'] += op.total_tokens
                operation_breakdown[op.operation_type]['cost'] += op.cost_estimate
            
            session_duration = (datetime.now() - self.session_start).total_seconds()
            
            return {
                'session_name': self.session_name,
                'session_duration_seconds': session_duration,
                'total_calls': total_calls,
                'total_prompt_tokens': total_prompt_tokens,
                'total_completion_tokens': total_completion_tokens,
                'total_tokens': total_tokens,
                'total_cost_usd': total_cost,
                'average_tokens_per_call': total_tokens / total_calls if total_calls > 0 else 0,
                'model_breakdown': model_breakdown,
                'operation_breakdown': operation_breakdown,
                'process_count': len(self._process_stats)
            }
    
    def print_summary(self, detailed: bool = False):
        """Print a formatted summary of token usage"""
        stats = self.get_total_stats()
        
        print("\n" + "="*60)
        print(f"📊 TOKEN USAGE SUMMARY - {stats['session_name']}")
        print("="*60)
        
        print(f"\n🎯 OVERALL STATISTICS:")
        print(f"   Session duration: {stats['session_duration_seconds']:.1f}s")
        print(f"   Total API calls: {stats['total_calls']:,}")
        print(f"   Total tokens: {stats['total_tokens']:,}")
        print(f"   - Prompt tokens: {stats['total_prompt_tokens']:,}")
        print(f"   - Completion tokens: {stats['total_completion_tokens']:,}")
        print(f"   Average tokens/call: {stats['average_tokens_per_call']:.1f}")
        print(f"   💰 Estimated cost: ${stats['total_cost_usd']:.4f} USD")
        
        print(f"\n🤖 MODEL BREAKDOWN:")
        for model, data in stats['model_breakdown'].items():
            print(f"   {model}:")
            print(f"      Calls: {data['calls']:,}")
            print(f"      Tokens: {data['tokens']:,}")
            print(f"      Cost: ${data['cost']:.4f}")
        
        print(f"\n🔧 OPERATION BREAKDOWN:")
        for op_type, data in stats['operation_breakdown'].items():
            print(f"   {op_type}:")
            print(f"      Calls: {data['calls']:,}")
            print(f"      Tokens: {data['tokens']:,}")
            print(f"      Cost: ${data['cost']:.4f}")
        
        if detailed:
            print(f"\n📋 PROCESS BREAKDOWN:")
            with self._lock:
                for process_name, process_stats in self._process_stats.items():
                    print(f"   {process_name}:")
                    print(f"      Calls: {process_stats.total_calls:,}")
                    print(f"      Tokens: {process_stats.total_tokens:,}")
                    print(f"      Cost: ${process_stats.total_cost:.4f}")
        
        print("="*60)
    
    def export_to_json(self, filename: str = None) -> str:
        """Export all token usage data to JSON"""
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"token_usage_{self.session_name}_{timestamp}.json"
        
        data = {
            'session_info': {
                'session_name': self.session_name,
                'session_start': self.session_start.isoformat(),
                'export_time': datetime.now().isoformat()
            },
            'summary': self.get_total_stats(),
            'process_details': {},
            'all_operations': []
        }
        
        with self._lock:
            # Process details
            for process_name, stats in self._process_stats.items():
                data['process_details'][process_name] = {
                    'total_calls': stats.total_calls,
                    'total_tokens': stats.total_tokens,
                    'total_cost': stats.total_cost,
                    'operations': [
                        {
                            'timestamp': op.timestamp.isoformat(),
                            'operation_type': op.operation_type,
                            'model': op.model,
                            'prompt_tokens': op.prompt_tokens,
                            'completion_tokens': op.completion_tokens,
                            'total_tokens': op.total_tokens,
                            'cost_estimate': op.cost_estimate,
                            'metadata': op.metadata
                        }
                        for op in stats.operations
                    ]
                }
            
            # All operations chronologically
            data['all_operations'] = [
                {
                    'timestamp': op.timestamp.isoformat(),
                    'process_name': op.process_name,
                    'operation_type': op.operation_type,
                    'model': op.model,
                    'prompt_tokens': op.prompt_tokens,
                    'completion_tokens': op.completion_tokens,
                    'total_tokens': op.total_tokens,
                    'cost_estimate': op.cost_estimate,
                    'metadata': op.metadata
                }
                for op in self._all_operations
            ]
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        print(f"📄 Token usage exported to: {filename}")
        return filename

# Global tracker instance
_global_tracker: Optional[TokenTracker] = None

def get_global_tracker() -> Optional[TokenTracker]:
    """Get the global token tracker instance"""
    return _global_tracker

def initialize_global_tracker(session_name: str = None) -> TokenTracker:
    """Initialize global token tracker"""
    global _global_tracker
    _global_tracker = TokenTracker(session_name)
    return _global_tracker

def track_embedding_global(process_name: str, query: str, response: Any, 
                          model: str = "text-embedding-3-large", metadata: Dict = None) -> Optional[TokenUsage]:
    """Global convenience function for tracking embeddings"""
    if _global_tracker:
        return _global_tracker.track_embedding(process_name, query, response, model, metadata)
    return None

def track_completion_global(process_name: str, messages: List, response: Any,
                           model: str = "gpt-4o-2024-08-06", metadata: Dict = None) -> Optional[TokenUsage]:
    """Global convenience function for tracking completions"""
    if _global_tracker:
        return _global_tracker.track_completion(process_name, messages, response, model, metadata)
    return None

def print_global_summary(detailed: bool = False):
    """Print summary of global token usage"""
    if _global_tracker:
        _global_tracker.print_summary(detailed)
    else:
        print("⚠️ Global token tracker not initialized")

def export_global_usage(filename: str = None) -> Optional[str]:
    """Export global token usage to JSON"""
    if _global_tracker:
        return _global_tracker.export_to_json(filename)
    else:
        print("⚠️ Global token tracker not initialized")
        return None 