#!/usr/bin/env python3
"""
Native Model Interfaces - NO LangChain dependency!
Direct API calls to eliminate hanging issues
"""

import time
import requests
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional, Any

# Native message classes (no LangChain!)
class BaseMessage:
    def __init__(self, content: str):
        self.content = content

class HumanMessage(BaseMessage):
    def __init__(self, content: str):
        super().__init__(content)
        self.role = "user"

class SystemMessage(BaseMessage):
    def __init__(self, content: str):
        super().__init__(content)
        self.role = "system"

class AssistantMessage(BaseMessage):
    def __init__(self, content: str):
        super().__init__(content)
        self.role = "assistant"

from .llm_config import LLMConfig, LLMModel

@dataclass
class LLMResponse:
    """Standardized response from any LLM"""
    content: str
    model: str
    tokens_used: int
    cost: float
    response_time: float
    metadata: Dict[str, Any]

class BaseLLMInterface(ABC):
    """Base interface for all LLM models"""
    
    def __init__(self, config: LLMConfig, model: LLMModel, verbose: bool = False):
        self.config = config
        self.model = model
        self.verbose = verbose
        self.model_config = config.get_model_config(model)
    
    @abstractmethod
    def generate(self, messages: List[BaseMessage]) -> LLMResponse:
        """Generate response from messages"""
        pass
    
    @abstractmethod
    def generate_text(self, prompt: str, system_prompt: Optional[str] = None) -> LLMResponse:
        """Generate response from text prompt"""
        pass
    
    @abstractmethod
    def estimate_cost(self, prompt: str) -> float:
        """Estimate cost for prompt"""
        pass

# Safe token tracking function
def safe_track_completion(**kwargs):
    """Safe wrapper for token tracking"""
    try:
        # Try to import and use real tracker
        import sys
        import os
        current_dir = os.path.dirname(__file__)
        parent_dir = os.path.dirname(os.path.dirname(current_dir))
        tracking_dir = os.path.join(parent_dir, 'tracking')
        
        if os.path.exists(tracking_dir):
            sys.path.insert(0, parent_dir)
            from tracking.token_tracking import track_completion_global
            track_completion_global(**kwargs)
    except:
        # Silently ignore tracking failures
        pass

class OpenAIInterface(BaseLLMInterface):
    """Native OpenAI interface - NO LangChain dependency!"""
    
    def __init__(self, config: LLMConfig, model: LLMModel, verbose: bool = False):
        super().__init__(config, model, verbose)
        
        if not self.model_config.get("api_key"):
            raise ValueError(f"OpenAI API key not available for model: {model}")
        
        self.api_key = self.model_config["api_key"]
        self.base_url = "https://api.openai.com/v1/chat/completions"
        
        # Token pricing (per 1K tokens)
        self.pricing = {
            "gpt-4o-2024-08-06": {"input": 0.0025, "output": 0.01},
            "gpt-4o-mini": {"input": 0.00015, "output": 0.0006},
            "gpt-4-turbo": {"input": 0.01, "output": 0.03},
            "gpt-3.5-turbo": {"input": 0.0005, "output": 0.0015}
        }
        
        if verbose:
            print(f"✅ Native OpenAI {model.value} interface initialized (NO LangChain)")
    
    def generate(self, messages: List[BaseMessage]) -> LLMResponse:
        """Generate response using native OpenAI API (NO LangChain!)"""
        start_time = time.time()
        
        try:
            # Convert messages to OpenAI format
            api_messages = []
            for msg in messages:
                if hasattr(msg, 'role'):
                    api_messages.append({"role": msg.role, "content": msg.content})
                elif isinstance(msg, SystemMessage):
                    api_messages.append({"role": "system", "content": msg.content})
                elif isinstance(msg, HumanMessage):
                    api_messages.append({"role": "user", "content": msg.content})
                else:
                    api_messages.append({"role": "user", "content": msg.content})
            
            # Prepare request
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            
            payload = {
                "model": self.model.value,
                "messages": api_messages,
                "temperature": self.model_config["temperature"],
                "max_tokens": self.model_config["max_tokens"]
            }
            
            # Make API call with timeout (CRITICAL: No hanging!)
            response = requests.post(
                self.base_url,
                headers=headers,
                json=payload,
                timeout=self.model_config["timeout"]  # Proper timeout!
            )
            
            response.raise_for_status()
            response_time = time.time() - start_time
            
            # Parse response
            data = response.json()
            content = data["choices"][0]["message"]["content"]
            
            # Extract usage info
            usage = data.get("usage", {})
            prompt_tokens = usage.get("prompt_tokens", 0)
            completion_tokens = usage.get("completion_tokens", 0)
            total_tokens = usage.get("total_tokens", prompt_tokens + completion_tokens)
            
            # Calculate actual cost
            actual_cost = self.calculate_actual_cost(prompt_tokens, completion_tokens)
            
            # Track with safe wrapper
            safe_track_completion(
                model=self.model.value,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                cost=actual_cost
            )
            
            return LLMResponse(
                content=content,
                model=self.model.value,
                tokens_used=total_tokens,
                cost=actual_cost,
                response_time=response_time,
                metadata={"provider": "openai", "langchain": False}  # NO LangChain!
            )
            
        except Exception as e:
            if self.verbose:
                print(f"❌ Native OpenAI API error: {e}")
            raise
    
    def calculate_actual_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        """Calculate actual cost from token usage"""
        model_key = self.model.value
        if model_key in self.pricing:
            input_cost = (prompt_tokens / 1000) * self.pricing[model_key]["input"]
            output_cost = (completion_tokens / 1000) * self.pricing[model_key]["output"]
            return input_cost + output_cost
        return 0.01  # Default estimate
    
    def generate_text(self, prompt: str, system_prompt: Optional[str] = None) -> LLMResponse:
        """Generate response from text prompt"""
        messages = []
        
        if system_prompt:
            messages.append(SystemMessage(content=system_prompt))
        
        messages.append(HumanMessage(content=prompt))
        
        return self.generate(messages)
    
    def estimate_cost(self, prompt: str) -> float:
        """Estimate cost for prompt"""
        # Rough token estimation
        estimated_tokens = len(prompt.split()) * 1.3
        return self.estimate_cost_from_tokens(estimated_tokens)
    
    def estimate_cost_from_tokens(self, tokens: int) -> float:
        """Estimate cost from token count"""
        model_key = self.model.value
        if model_key in self.pricing:
            # Assume 70% input, 30% output tokens
            input_tokens = tokens * 0.7
            output_tokens = tokens * 0.3
            
            input_cost = (input_tokens / 1000) * self.pricing[model_key]["input"]
            output_cost = (output_tokens / 1000) * self.pricing[model_key]["output"]
            
            return input_cost + output_cost
        
        return 0.01  # Default estimate

class ClaudeInterface(BaseLLMInterface):
    """Native Claude interface - NO LangChain dependency!"""
    
    def __init__(self, config: LLMConfig, model: LLMModel, verbose: bool = False):
        super().__init__(config, model, verbose)
        
        if not self.model_config.get("api_key"):
            raise ValueError(f"Anthropic API key not available for model: {model}")
        
        self.api_key = self.model_config["api_key"]
        self.base_url = "https://api.anthropic.com/v1/messages"
        
        # Token pricing (per 1K tokens)
        self.pricing = {
            "claude-sonnet-4-20250514": {"input": 0.003, "output": 0.015},
            "claude-3-5-sonnet-20241022": {"input": 0.003, "output": 0.015},
            "claude-3-haiku-20240307": {"input": 0.00025, "output": 0.00125},
            "claude-3-5-haiku-20241022": {"input": 0.001, "output": 0.005}
        }
        
        if verbose:
            print(f"✅ Native Claude {model.value} interface initialized (NO LangChain)")
    
    def generate(self, messages: List[BaseMessage]) -> LLMResponse:
        """Generate response using native Anthropic API (NO LangChain!)"""
        start_time = time.time()
        
        try:
            # Convert messages to Anthropic format
            system_message = None
            user_messages = []
            
            for msg in messages:
                if isinstance(msg, SystemMessage) or (hasattr(msg, 'role') and msg.role == 'system'):
                    system_message = msg.content
                else:
                    user_messages.append(msg.content)
            
            # Prepare request
            headers = {
                "x-api-key": self.api_key,
                "Content-Type": "application/json",
                "anthropic-version": "2023-06-01"
            }
            
            payload = {
                "model": self.model.value,
                "max_tokens": self.model_config["max_tokens"],
                "temperature": self.model_config["temperature"],
                "messages": [{"role": "user", "content": " ".join(user_messages)}]
            }
            
            if system_message:
                payload["system"] = system_message
            
            # Make API call with timeout (CRITICAL: No hanging!)
            response = requests.post(
                self.base_url,
                headers=headers,
                json=payload,
                timeout=self.model_config["timeout"]  # Proper timeout!
            )
            
            response.raise_for_status()
            response_time = time.time() - start_time
            
            # Parse response
            data = response.json()
            content = data["content"][0]["text"]
            
            # Extract usage info
            usage = data.get("usage", {})
            input_tokens = usage.get("input_tokens", 0)
            output_tokens = usage.get("output_tokens", 0)
            total_tokens = input_tokens + output_tokens
            
            # Calculate actual cost
            actual_cost = self.calculate_actual_cost(input_tokens, output_tokens)
            
            # Track with safe wrapper
            safe_track_completion(
                model=self.model.value,
                prompt_tokens=input_tokens,
                completion_tokens=output_tokens,
                total_tokens=total_tokens,
                cost=actual_cost
            )
            
            return LLMResponse(
                content=content,
                model=self.model.value,
                tokens_used=total_tokens,
                cost=actual_cost,
                response_time=response_time,
                metadata={"provider": "anthropic", "langchain": False}  # NO LangChain!
            )
            
        except Exception as e:
            if self.verbose:
                print(f"❌ Native Anthropic API error: {e}")
            raise
    
    def calculate_actual_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Calculate actual cost from token usage"""
        model_key = self.model.value
        if model_key in self.pricing:
            input_cost = (input_tokens / 1000) * self.pricing[model_key]["input"]
            output_cost = (output_tokens / 1000) * self.pricing[model_key]["output"]
            return input_cost + output_cost
        return 0.01  # Default estimate
    
    def generate_text(self, prompt: str, system_prompt: Optional[str] = None) -> LLMResponse:
        """Generate response from text prompt"""
        messages = []
        
        if system_prompt:
            messages.append(SystemMessage(content=system_prompt))
        
        messages.append(HumanMessage(content=prompt))
        
        return self.generate(messages)
    
    def estimate_cost(self, prompt: str) -> float:
        """Estimate cost for prompt"""
        # Rough token estimation
        estimated_tokens = len(prompt.split()) * 1.3
        return self.estimate_cost_from_tokens(estimated_tokens)
    
    def estimate_cost_from_tokens(self, tokens: int) -> float:
        """Estimate cost from token count"""
        model_key = self.model.value
        if model_key in self.pricing:
            # Assume 70% input, 30% output tokens
            input_tokens = tokens * 0.7
            output_tokens = tokens * 0.3
            
            input_cost = (input_tokens / 1000) * self.pricing[model_key]["input"]
            output_cost = (output_tokens / 1000) * self.pricing[model_key]["output"]
            
            return input_cost + output_cost
        
        return 0.01  # Default estimate 