"""
Document retrieval module for JAILA RAG system
Includes document retrieval and enhanced graph retrieval (custom models, no LangChain dependencies)
"""

from .document_retriever import DocumentRetriever
from .enhanced_graph_retriever_v2 import EnhancedGraphRetrieverV2, GraphSearchResult, MultihopChain
from .unified_graph_retriever import UnifiedGraphRetriever, RelationChain
from .graph_enhanced_retriever import GraphEnhancedRetriever, EnhancedRetrievalResult
from .graph_relations_retriever import GraphRelationsRetriever, RelationsContext, LegalSearchResult
from .enhanced_graph_retriever import (
    EnhancedGraphRetriever,
    create_enhanced_graph_retriever,
    EnhancedLegalGraph,
    LegalEntity,
    LegalRelation,
    RelationType,
    GranularityLevel,
    GranularityExtractor,
    RelationDetector
)

# Optional LangChain adapter (only import if LangChain is available)
try:
    from .langchain_adapter import LangChainDocumentAdapter, RetrievalConfig
    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False
    LangChainDocumentAdapter = None
    RetrievalConfig = None

__all__ = [
    'DocumentRetriever',
    'EnhancedGraphRetrieverV2',  # Legacy custom retriever
    'UnifiedGraphRetriever',     # New graph retriever for uploaded classes
    'GraphEnhancedRetriever',    # Graph-First, Chunk-Second retriever (DEPRECATED)
    'GraphRelationsRetriever',   # NEW: CORRECT architecture - graph for relations only
    'GraphSearchResult',
    'MultihopChain',
    'RelationChain',
    'EnhancedRetrievalResult',
    'RelationsContext',          # NEW: Relations context from graph
    'LegalSearchResult',         # NEW: Legal documents search result
    'EnhancedGraphRetriever',
    'create_enhanced_graph_retriever',
    'EnhancedLegalGraph',
    'LegalEntity',
    'LegalRelation', 
    'RelationType',
    'GranularityLevel',
    'GranularityExtractor',
    'RelationDetector'
]

# Add LangChain components only if available
if LANGCHAIN_AVAILABLE:
    __all__.extend(['LangChainDocumentAdapter', 'RetrievalConfig']) 