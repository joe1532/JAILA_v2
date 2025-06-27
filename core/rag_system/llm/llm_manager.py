#!/usr/bin/env python3
"""
LLM Manager - PATCHED to use Native implementation (NO LangChain)
FIXES hanging issues by eliminating LangChain dependency
"""

# Import native implementation 
from .native_llm_manager import NativeLLMManager as _NativeLLMManager, LLMResponse
from .llm_config import LLMConfig, LLMModel, LLMProvider

# Export native manager as LLMManager for compatibility
LLMManager = _NativeLLMManager

# Export other components
__all__ = ['LLMManager', 'LLMResponse', 'LLMConfig', 'LLMModel', 'LLMProvider']

print("🎉 JAILA now using Native LLM Manager - NO LangChain hanging issues!")