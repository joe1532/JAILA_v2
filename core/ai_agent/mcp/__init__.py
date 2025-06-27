"""
MCP (Model Context Protocol) Integration for JAILA AI-Agent
All Phases Complete: Bidirectional Memory + Danish Legal Hierarchy + Feedback Loop

This module implements the complete next-generation MCP system with:
- Phase 1: Bidirectional Memory & Agent Guidance
- Phase 2: Danish Legal Hierarchy & Cross-source Reasoning (Opdateret)
- Phase 3: Feedback Loop & Adaptive Optimization

Implementerer dansk juridisk metode:
1. Dimensionsanalyse (National vs International)
2. National ret klarlægning (Lov → Retspraksis → DJV)
3. International koordination (hvis relevant)
4. Intelligent AI guidance og læring

Revolutionary intelligent legal AI that learns and improves over time.
"""

from .mcp_interface import MCPInterface, MCPGuidedResult, AgentGuidance
from .conversation_memory import ConversationMemoryEngine
from .agent_guidance import MCPAgentGuidanceGenerator
from .cross_source_reasoning import (
    CrossSourceReasoningEngine, 
    CrossSourceAnalysis,
    NationalLegalAnalysis,
    CaseDimensionAnalysis,
    DJVValidation,
    LegalSourceType,
    LegalDomain,
    CaseDimension,
    DJVStatus
)
from .feedback_engine import MCPFeedbackEngine
from .adaptive_optimizer import AdaptiveMCPQueryOptimizer
from .mcp_data_models import *

__all__ = [
    'MCPInterface',
    'MCPGuidedResult', 
    'AgentGuidance',
    'ConversationMemoryEngine',
    'MCPAgentGuidanceGenerator',
    'CrossSourceReasoningEngine',
    'CrossSourceAnalysis',
    'NationalLegalAnalysis',
    'CaseDimensionAnalysis',
    'DJVValidation',
    'LegalSourceType',
    'LegalDomain',
    'CaseDimension',
    'DJVStatus',
    'MCPFeedbackEngine',
    'AdaptiveMCPQueryOptimizer'
]

__version__ = "3.1.0"
__phase__ = "Danish Legal Methodology: Revolutionary Intelligent Legal AI" 