#!/usr/bin/env python3
"""
Native LLM Manager - Drop-in replacement for LangChain-based LLM Manager
Eliminates hanging issues by using direct API calls with proper timeout handling
"""

import os
import time
import requests
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from .llm_config import LLMConfig, LLMModel, LLMProvider

@dataclass
class LLMResponse:
    """Standardized response from any LLM - compatible with existing code"""
    content: str
    model: str
    tokens_used: int
    cost: float
    response_time: float
    metadata: Dict[str, Any]

class NativeLLMManager:
    """
    Native LLM Manager - Direct replacement for the LangChain-based version
    
    Key improvements:
    - NO LangChain dependency
    - Proper timeout handling
    - Direct HTTP requests
    - Eliminates hanging issues
    - 100% compatible with existing JAILA code
    """
    
    def __init__(self, config: LLMConfig, verbose: bool = False):
        """
        Initialize Native LLM Manager
        
        Args:
            config: LLM configuration (same as original)
            verbose: Print debug information
        """
        self.config = config
        self.verbose = verbose
        
        # Validate configuration
        self.config.validate()
        
        # Cost tracking (same as original)
        self.total_cost = 0.0
        self.query_count = 0
        
        # Initialize native interfaces
        self.primary_interface = None
        self.analysis_interface = None
        
        self._initialize_interfaces()
        
        if verbose:
            print(f"✅ Native LLM Manager initialized (NO LangChain)")
            print(f"   Primary model: {self.config.model.value}")
            if self.analysis_interface and self.analysis_interface != self.primary_interface:
                print(f"   Analysis model: {self.config.analysis_model.value}")
    
    def _initialize_interfaces(self):
        """Initialize native interfaces for primary and analysis models"""
        # Initialize primary model interface
        primary_config = self.config.get_model_config(self.config.model)
        self.primary_interface = self._create_native_interface(
            self.config.model, primary_config
        )
        
        # Initialize analysis model if different
        if (self.config.use_claude_for_analysis and 
            self.config.analysis_model != self.config.model):
            analysis_config = self.config.get_model_config(self.config.analysis_model)
            self.analysis_interface = self._create_native_interface(
                self.config.analysis_model, analysis_config
            )
        else:
            self.analysis_interface = self.primary_interface
    
    def _create_native_interface(self, model: LLMModel, model_config: Dict[str, Any]):
        """Create native interface for specific model"""
        if model_config["provider"] == LLMProvider.OPENAI:
            return NativeOpenAIInterface(
                api_key=model_config["api_key"],
                model=model.value,
                timeout=model_config["timeout"],
                verbose=self.verbose
            )
        elif model_config["provider"] == LLMProvider.ANTHROPIC:
            return NativeAnthropicInterface(
                api_key=model_config["api_key"],
                model=model.value,
                timeout=model_config["timeout"],
                verbose=self.verbose
            )
        else:
            raise ValueError(f"Unsupported provider: {model_config['provider']}")
    
    def generate(self, prompt: str, system_prompt: Optional[str] = None, 
                use_analysis_model: bool = False) -> LLMResponse:
        """
        Generate response using appropriate model
        COMPATIBLE WITH EXISTING CODE - same interface as original LLMManager
        """
        # Select appropriate interface
        if use_analysis_model and self.analysis_interface:
            interface = self.analysis_interface
        else:
            interface = self.primary_interface
        
        # Check cost limits (same as original)
        estimated_cost = self._estimate_cost(prompt)
        if self._would_exceed_cost_limit(estimated_cost):
            raise ValueError(f"Query would exceed cost limit: ${estimated_cost:.4f}")
        
        try:
            # Generate response using native interface
            response = interface.generate_text(
                prompt=prompt,
                system_prompt=system_prompt,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens
            )
            
            # Track costs (same as original)
            self.total_cost += response.cost
            self.query_count += 1
            
            if self.verbose:
                print(f"💰 Query cost: ${response.cost:.4f} (Total: ${self.total_cost:.4f})")
            
            return response
            
        except Exception as e:
            if self.verbose:
                print(f"❌ Generation failed: {e}")
            raise
    
    def generate_text(self, prompt: str, system_prompt: Optional[str] = None) -> LLMResponse:
        """
        Generate text using LLM - WRAPPER METHOD for compatibility
        This ensures existing MultihopRAG code continues to work
        """
        return self.generate(prompt, system_prompt)
    
    def generate_response(self, prompt: str, system_prompt: Optional[str] = None, 
                         use_analysis_model: bool = False, max_tokens: Optional[int] = None) -> str:
        """
        Generate text response (simplified interface) - COMPATIBLE WITH EXISTING CODE
        """
        # Override max_tokens temporarily if specified
        if max_tokens:
            original_max_tokens = self.config.max_tokens
            self.config.max_tokens = max_tokens
            try:
                response = self.generate(prompt, system_prompt, use_analysis_model)
                return response.content
            finally:
                self.config.max_tokens = original_max_tokens
        else:
            response = self.generate(prompt, system_prompt, use_analysis_model)
            return response.content
    
    def analyze_query(self, query: str) -> LLMResponse:
        """
        Analyze query using analysis model - COMPATIBLE WITH EXISTING CODE
        """
        system_prompt = """Du er en ekspert i juridisk analyse. Analyser den givne forespørgsel og identificer:

1. Hovedemne og juridisk område
2. Specifikke juridiske begreber eller paragraffer
3. Kompleksitet (simpel/medium/kompleks)
4. Søgestrategi anbefaling

Svar i JSON format med følgende struktur:
{
    "hovedemne": "...",
    "juridisk_område": "...",
    "paragraffer": [...],
    "kompleksitet": "...",
    "søgestrategi": "...",
    "nøgleord": [...]
}"""
        
        return self.generate(query, system_prompt, use_analysis_model=True)
    
    def _estimate_cost(self, prompt: str) -> float:
        """Estimate cost for prompt"""
        # Use primary interface for estimation
        if hasattr(self.primary_interface, 'estimate_cost'):
            return self.primary_interface.estimate_cost(prompt)
        
        # Fallback estimation
        estimated_tokens = len(prompt.split()) * 1.3
        return estimated_tokens / 1000 * 0.01  # Rough estimate
    
    def _would_exceed_cost_limit(self, estimated_cost: float) -> bool:
        """Check if query would exceed cost limits"""
        return estimated_cost > self.config.max_cost_per_query
    
    def get_cost_stats(self) -> Dict:
        """Get cost and usage statistics - COMPATIBLE WITH EXISTING CODE"""
        avg_cost = self.total_cost / max(self.query_count, 1)
        
        return {
            "total_cost": self.total_cost,
            "query_count": self.query_count,
            "average_cost_per_query": avg_cost,
            "cost_limit_per_query": self.config.max_cost_per_query,
            "primary_model": self.config.model.value,
            "analysis_model": self.config.analysis_model.value,
            "native_implementation": True,  # NEW: Indicates this is native
            "langchain_dependency": False   # NEW: No LangChain!
        }
    
    def reset_cost_tracking(self):
        """Reset cost tracking counters - COMPATIBLE WITH EXISTING CODE"""
        self.total_cost = 0.0
        self.query_count = 0
        
        if self.verbose:
            print("🔄 Cost tracking reset")
    
    def test_connection(self) -> Dict[str, bool]:
        """Test connections to all configured models - COMPATIBLE WITH EXISTING CODE"""
        results = {}
        
        # Test primary model
        try:
            test_response = self.primary_interface.generate_text(
                "Test", "Respond with 'OK'", max_tokens=10
            )
            results[self.config.model.value] = "OK" in test_response.content.upper()
        except Exception as e:
            results[self.config.model.value] = False
            if self.verbose:
                print(f"❌ Primary model test failed: {e}")
        
        # Test analysis model if different
        if self.analysis_interface and self.analysis_interface != self.primary_interface:
            try:
                test_response = self.analysis_interface.generate_text(
                    "Test", "Respond with 'OK'", max_tokens=10
                )
                results[self.config.analysis_model.value] = "OK" in test_response.content.upper()
            except Exception as e:
                results[self.config.analysis_model.value] = False
                if self.verbose:
                    print(f"❌ Analysis model test failed: {e}")
        
        return results

class NativeOpenAIInterface:
    """Native OpenAI interface without LangChain"""
    
    def __init__(self, api_key: str, model: str = "gpt-4o-2024-08-06", 
                 timeout: int = 30, verbose: bool = False):
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.verbose = verbose
        self.base_url = "https://api.openai.com/v1"
        
        # Token pricing (per 1K tokens)
        self.pricing = {
            "gpt-4o-2024-08-06": {"input": 0.0025, "output": 0.01},
            "gpt-4o-mini": {"input": 0.00015, "output": 0.0006},
            "gpt-4-turbo": {"input": 0.01, "output": 0.03},
            "gpt-3.5-turbo": {"input": 0.0005, "output": 0.0015}
        }
    
    def generate_text(self, prompt: str, system_prompt: Optional[str] = None,
                     temperature: float = 0.1, max_tokens: int = 2000) -> LLMResponse:
        """Generate text using native OpenAI API calls with proper timeout"""
        start_time = time.time()
        
        # Build messages
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        # Prepare request
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        data = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens
        }
        
        try:
            # Make request with PROPER timeout
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=data,
                timeout=self.timeout  # CRITICAL: This prevents hanging!
            )
            
            response.raise_for_status()
            result = response.json()
            
            response_time = time.time() - start_time
            
            # Extract content and usage
            content = result["choices"][0]["message"]["content"]
            usage = result.get("usage", {})
            
            prompt_tokens = usage.get("prompt_tokens", 0)
            completion_tokens = usage.get("completion_tokens", 0)
            total_tokens = usage.get("total_tokens", prompt_tokens + completion_tokens)
            
            # Calculate cost
            cost = self._calculate_cost(prompt_tokens, completion_tokens)
            
            return LLMResponse(
                content=content,
                model=self.model,
                tokens_used=total_tokens,
                cost=cost,
                response_time=response_time,
                metadata={
                    "provider": "openai_native",
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "langchain": False
                }
            )
            
        except requests.exceptions.Timeout:
            raise TimeoutError(f"OpenAI API call timed out after {self.timeout} seconds")
        except requests.exceptions.RequestException as e:
            raise
    
    def _calculate_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        """Calculate cost based on actual token usage"""
        if self.model in self.pricing:
            pricing = self.pricing[self.model]
            input_cost = (prompt_tokens / 1000) * pricing["input"]
            output_cost = (completion_tokens / 1000) * pricing["output"]
            return input_cost + output_cost
        return 0.01

class NativeAnthropicInterface:
    """Native Anthropic interface without LangChain"""
    
    def __init__(self, api_key: str, model: str = "claude-3-5-sonnet-20241022",
                 timeout: int = 30, verbose: bool = False):
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.verbose = verbose
        self.base_url = "https://api.anthropic.com/v1"
    
    def generate_text(self, prompt: str, system_prompt: Optional[str] = None,
                     temperature: float = 0.1, max_tokens: int = 2000) -> LLMResponse:
        """Generate text using native Anthropic API calls with proper timeout"""
        start_time = time.time()
        
        headers = {
            "x-api-key": self.api_key,
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01"
        }
        
        data = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [{"role": "user", "content": prompt}]
        }
        
        if system_prompt:
            data["system"] = system_prompt
        
        try:
            response = requests.post(
                f"{self.base_url}/messages",
                headers=headers,
                json=data,
                timeout=self.timeout
            )
            
            response.raise_for_status()
            result = response.json()
            
            response_time = time.time() - start_time
            
            content = result["content"][0]["text"]
            usage = result.get("usage", {})
            
            input_tokens = usage.get("input_tokens", 0)
            output_tokens = usage.get("output_tokens", 0)
            total_tokens = input_tokens + output_tokens
            
            return LLMResponse(
                content=content,
                model=self.model,
                tokens_used=total_tokens,
                cost=0.01,  # Simplified for now
                response_time=response_time,
                metadata={
                    "provider": "anthropic_native",
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "langchain": False
                }
            )
            
        except requests.exceptions.Timeout:
            raise TimeoutError(f"Anthropic API call timed out after {self.timeout} seconds")
        except requests.exceptions.RequestException as e:
            raise 