"""
JAILA RAG Core Package - Dual system architecture for legal RAG and AI Agent systems

RAG System: Self-contained retrieval-augmented generation 
AI Agent: Self-contained case analysis system
Integration: Clean separation with adapter pattern
"""

# Import from RAG system - preserve backward compatibility where possible
try:
    from .rag_system.search import SearchEngine, WeaviateClient, EmbeddingManager, SearchStrategies
except ImportError:
    # Fallback if rag_system structure is different
    SearchEngine = None
    WeaviateClient = None
    EmbeddingManager = None
    SearchStrategies = None

try:
    from .rag_system.llm import LLMManager, LLMConfig, OpenAIInterface, ClaudeInterface
except ImportError:
    LLMManager = None
    LLMConfig = None
    OpenAIInterface = None
    ClaudeInterface = None

try:
    from .rag_system.retrieval import DocumentRetriever, EnhancedGraphRetrieverV2, GraphSearchResult, MultihopChain
except ImportError:
    DocumentRetriever = None
    EnhancedGraphRetrieverV2 = None
    GraphSearchResult = None
    MultihopChain = None

try:
    from .rag_system.analysis import QueryAnalyzer, AnalysisConfig, ComplexityDetector, QueryComplexity
except ImportError:
    QueryAnalyzer = None
    AnalysisConfig = None
    ComplexityDetector = None
    QueryComplexity = None

try:
    from .rag_system.generation import AnswerGenerator, GenerationConfig, PromptTemplateManager, ResponseFormatter
except ImportError:
    AnswerGenerator = None
    GenerationConfig = None
    PromptTemplateManager = None
    ResponseFormatter = None

try:
    from .rag_system.session import SessionManager, SessionConfig, Session, ConversationHistory
except ImportError:
    SessionManager = None
    SessionConfig = None
    Session = None
    ConversationHistory = None

try:
    from .rag_system.orchestrator import RAGOrchestrator, RAGConfig, RAGResponse
except ImportError:
    RAGOrchestrator = None
    RAGConfig = None
    RAGResponse = None

# Optional LangChain support (if available)
try:
    from .rag_system.retrieval import LangChainDocumentAdapter, RetrievalConfig
    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False
    LangChainDocumentAdapter = None
    RetrievalConfig = None

__all__ = [
    # Search Infrastructure
    'SearchEngine',
    'WeaviateClient', 
    'EmbeddingManager',
    'SearchStrategies',
    
    # LLM Interface
    'LLMManager',
    'LLMConfig',
    'OpenAIInterface',
    'ClaudeInterface',
    
    # Document Retrieval (Custom Models)
    'DocumentRetriever',
    'EnhancedGraphRetrieverV2',
    'GraphSearchResult',
    'MultihopChain',
    
    # Query Analysis
    'QueryAnalyzer',
    'AnalysisConfig',
    'ComplexityDetector',
    'QueryComplexity',
    
    # Answer Generation
    'AnswerGenerator',
    'GenerationConfig',
    'PromptTemplateManager',
    'ResponseFormatter',
    
    # Session Management & Orchestration
    'SessionManager',
    'SessionConfig',
    'Session', 
    'ConversationHistory',
    'RAGOrchestrator',
    'RAGConfig',
    'RAGResponse'
]

# Add LangChain components only if available
if LANGCHAIN_AVAILABLE:
    __all__.extend(['LangChainDocumentAdapter', 'RetrievalConfig']) 