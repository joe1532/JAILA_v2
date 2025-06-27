#!/usr/bin/env python3
"""
LLM Configuration - Centralized configuration for all LLM models
Extracted from juridisk_rag_langchain.py for modular architecture
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Dict, Any
import os

class LLMProvider(Enum):
    """Supported LLM providers"""
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    
class LLMModel(Enum):
    """Supported LLM models"""
    # OpenAI models
    GPT4O = "gpt-4o-2024-08-06"  # Updated to official model name
    GPT4O_MINI = "gpt-4o-mini"
    GPT4_TURBO = "gpt-4-turbo"
    GPT35_TURBO = "gpt-3.5-turbo"
    
    # Anthropic models  
    CLAUDE_SONNET_4 = "claude-sonnet-4-20250514"
    CLAUDE_SONNET_35 = "claude-3-5-sonnet-20241022"
    CLAUDE_HAIKU = "claude-3-haiku-20240307"
    CLAUDE_3_5_HAIKU = "claude-3-5-haiku-20241022"

@dataclass
class LLMConfig:
    """
    Configuration for LLM models - extracted from LangChainRAGConfig
    """
    # Primary model settings
    model: LLMModel = LLMModel.GPT4O  # Changed to GPT-4o-2024-08-06 as requested
    primary_model: LLMModel = LLMModel.GPT4O  # For backwards compatibility
    fallback_model: LLMModel = LLMModel.GPT4O_MINI  # Use mini as fallback
    analysis_model: LLMModel = LLMModel.GPT4O  # Use same as primary
    temperature: float = 0.1
    max_tokens: int = 2000
    
    # Fallback settings
    enable_fallback: bool = True
    max_retries: int = 3
    retry_delay: float = 1.0
    
    # Provider settings
    openai_api_key: Optional[str] = None
    anthropic_api_key: Optional[str] = None
    
    # Model behavior
    use_claude_for_analysis: bool = False  # DISABLED: Claude causing hangs on Windows
    enable_streaming: bool = False
    enable_function_calling: bool = True
    
    # Performance settings
    timeout_seconds: int = 60
    
    # Cost management
    max_cost_per_query: float = 0.10  # Max $0.10 per query
    enable_cost_tracking: bool = True
    
    def __post_init__(self):
        """Initialize API keys from environment if not provided"""
        if self.openai_api_key is None:
            self.openai_api_key = os.getenv("OPENAI_API_KEY")
        
        if self.anthropic_api_key is None:
            self.anthropic_api_key = os.getenv("ANTHROPIC_API_KEY")
        
        # Set primary_model to model for consistency if not explicitly set
        if hasattr(self, '_initial_primary_model') and self._initial_primary_model is None:
            self.primary_model = self.model
    
    def get_model_config(self, model: LLMModel) -> Dict[str, Any]:
        """Get configuration for specific model"""
        base_config = {
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "timeout": self.timeout_seconds
        }
        
        if model in [LLMModel.GPT4O, LLMModel.GPT4O_MINI, LLMModel.GPT4_TURBO, LLMModel.GPT35_TURBO]:
            base_config.update({
                "api_key": self.openai_api_key,
                "provider": LLMProvider.OPENAI
            })
        elif model in [LLMModel.CLAUDE_SONNET_4, LLMModel.CLAUDE_SONNET_35, LLMModel.CLAUDE_HAIKU, LLMModel.CLAUDE_3_5_HAIKU]:
            base_config.update({
                "api_key": self.anthropic_api_key,
                "provider": LLMProvider.ANTHROPIC
            })
        
        return base_config
    
    def validate(self) -> bool:
        """Validate configuration with better error handling"""
        # Check if at least one API key is available
        has_openai = bool(self.openai_api_key and self.openai_api_key.strip())
        has_anthropic = bool(self.anthropic_api_key and self.anthropic_api_key.strip())
        
        if not has_openai and not has_anthropic:
            print("⚠️ No API keys found. Set OPENAI_API_KEY or ANTHROPIC_API_KEY environment variables")
            return False
        
        # Check primary model availability
        primary_config = self.get_model_config(self.model)
        if not primary_config.get("api_key"):
            print(f"⚠️ API key not available for primary model: {self.model.value}")
            # Try to use an available model
            if has_openai:
                print("   🔄 Switching to GPT-4o-mini")
                self.model = LLMModel.GPT4O_MINI
                self.primary_model = LLMModel.GPT4O_MINI
            elif has_anthropic:
                print("   🔄 Switching to Claude 3.5 Haiku")
                self.model = LLMModel.CLAUDE_3_5_HAIKU
                self.primary_model = LLMModel.CLAUDE_3_5_HAIKU
            else:
                return False
        
        return True

# Default configurations for different use cases
DEFAULT_CONFIG = LLMConfig()

FAST_CONFIG = LLMConfig(
    model=LLMModel.GPT35_TURBO,
    analysis_model=LLMModel.CLAUDE_HAIKU,
    temperature=0.0,
    max_tokens=1000
)

QUALITY_CONFIG = LLMConfig(
    model=LLMModel.GPT4O,
    analysis_model=LLMModel.CLAUDE_SONNET_4,
    temperature=0.1,
    max_tokens=3000,
    use_claude_for_analysis=True
)

COST_OPTIMIZED_CONFIG = LLMConfig(
    model=LLMModel.GPT35_TURBO,
    analysis_model=LLMModel.GPT35_TURBO,
    temperature=0.0,
    max_tokens=1500,
    max_cost_per_query=0.02
) 