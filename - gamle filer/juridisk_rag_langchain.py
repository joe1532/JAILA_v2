#!/usr/bin/env python3
"""
JURIDISK RAG MODEL - LangChain Implementation with Multihop Reasoning (Cross-reference removed)
Bygget på search_engine.py med LangChain framework og GPT-4o-2024-08-06

🎯 CLEAN VERSION: Cross-reference functionality removed as requested by user
"""

from langchain_openai import ChatOpenAI
from langchain.schema import Document
from langchain.schema.messages import HumanMessage, SystemMessage
from langchain.prompts import PromptTemplate
import os
import sys
from dotenv import load_dotenv
from typing import List, Dict, Optional, Tuple, Any
import time
import json
from dataclasses import dataclass
from enum import Enum

# Import vores eksisterende søgemaskine
from search_engine import SearchEngine

# Import token tracking
from token_tracker import (
    initialize_global_tracker, track_completion_global, 
    print_global_summary, get_global_tracker
)

# Import output handler
from output_handler import save_rag_output, get_output_handler

# 🎯 ADVANCED FEATURES - Import query decomposition system
try:
    # Import from parent directory
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
    from simple_query_decomposition import SimpleQueryDecomposer, SimpleRAGIntegration
    QUERY_DECOMPOSITION_AVAILABLE = True
    print("✅ Query Decomposition system loaded")
except ImportError as e:
    print(f"⚠️ Query Decomposition not available: {e}")
    QUERY_DECOMPOSITION_AVAILABLE = False

# 🎯 ADVANCED FEATURES - Import tracking system
try:
    from query_decomposition_tracker import QueryDecompositionTracker
    TRACKING_AVAILABLE = True
    print("✅ Query Decomposition Tracking system loaded")
except ImportError as e:
    print(f"⚠️ Query Decomposition Tracking not available: {e}")
    TRACKING_AVAILABLE = False

# 🎯 ADVANCED FEATURES - Import visualization system  
try:
    from visualization_pipeline import create_visualization_rag, VisualizationRAG
    VISUALIZATION_AVAILABLE = True
    print("✅ Visualization system loaded")
except ImportError as e:
    print(f"⚠️ Visualization not available: {e}")
    VISUALIZATION_AVAILABLE = False

# Import LLM-enhanced decomposition
try:
    from llm_enhanced_decomposition import LLMEnhancedDecomposer, LLMDecompositionConfig
    LLM_DECOMPOSER_AVAILABLE = True
except ImportError:
    LLM_DECOMPOSER_AVAILABLE = False
    if QUERY_DECOMPOSITION_AVAILABLE:
        print("⚠️ LLM Enhanced Decomposer not available - using rule-based only")

# Import Interactive Clarification
try:
    from interactive_clarification import InteractiveClarificationEngine, InformationGap
    INTERACTIVE_CLARIFICATION_AVAILABLE = True
    print("✅ Interactive Clarification system loaded")
except ImportError as e:
    print(f"⚠️ Interactive Clarification not available: {e}")
    INTERACTIVE_CLARIFICATION_AVAILABLE = False

# Indlæs miljøvariabler
load_dotenv()

class SearchStrategy(Enum):
    """Søgestrategi enumeration"""
    AUTO = "auto"
    PARAGRAPH_FIRST = "paragraph_first"
    SEMANTIC_FIRST = "semantic_first"
    HYBRID = "hybrid"
    MULTIHOP = "multihop"

@dataclass
class LangChainRAGConfig:
    """Konfiguration for LangChain RAG modellen"""
    # LLM settings - Hybrid approach: Claude for analysis, GPT-4o for final answer
    model: str = "gpt-4o-2024-08-06"  # Final answer model
    analysis_model: str = "claude-sonnet-4-20250514"  # Analysis tasks model - Claude Sonnet 4  
    temperature: float = 0.1
    max_tokens: int = 2000
    
    # Retrieval settings
    max_documents_per_hop: int = 5
    max_hops: int = 3
    search_strategy: SearchStrategy = SearchStrategy.MULTIHOP
    include_related_notes: bool = True
    
    # Context settings
    max_context_length: int = 12000
    context_overlap: int = 300
    
    # Multihop settings
    enable_multihop: bool = True
    hop_confidence_threshold: float = 0.4
    max_reasoning_depth: int = 3
    
    # Citation settings
    include_citations: bool = True
    citation_format: str = "detailed"
    
    # 🎯 ADVANCED FEATURES
    # Query Decomposition settings
    enable_query_decomposition: bool = True
    auto_decompose_complex_queries: bool = True
    decomposition_complexity_threshold: str = "medium"  # simple, medium, complex
    
    # 🆕 LLM-Enhanced Decomposition settings
    enable_llm_decomposition: bool = True  # Use LLM for complex decomposition
    llm_decomposition_for_complex_only: bool = False  # Use LLM for both medium and complex cases
    llm_decomposition_quality_threshold: float = 0.7  # Trigger LLM on low rule quality
    llm_decomposition_max_cost: float = 0.05  # Max $0.05 per query
    
    # 🤝 Interactive Clarification settings
    enable_interactive_clarification: bool = True  # Enable clarifying questions
    clarification_gap_threshold: str = "medium"  # Trigger on medium/high gaps
    max_clarifying_questions: int = 3  # Max questions per session
    clarification_timeout_minutes: int = 10  # Session timeout
    
    # 🧠 Hybrid Model Configuration
    use_claude_for_analysis: bool = False  # DISABLED: Claude causing hangs on Windows
    
    # Visualization settings
    enable_visualization: bool = False  # Disabled by default for performance
    visualization_tracing_level: str = "basic"  # basic, detailed, comprehensive
    export_visualization_traces: bool = False
    
    # Performance monitoring
    enable_performance_monitoring: bool = True
    track_decomposition_usage: bool = True
    
    # Cross-reference functionality has been removed
    
    # 🎯 TRACKING SETTINGS
    # Query Decomposition Tracking - Fixed to use absolute path
    enable_tracking: bool = True
    tracking_output_dir: str = os.path.join(os.path.dirname(__file__), "output_svar")  # Always use JAILA/output_svar
    auto_generate_tracking_files: bool = True

class WeaviateRetriever:
    """
    LangChain-kompatibel retriever der bruger vores SearchEngine
    """
    
    def __init__(self, search_engine: SearchEngine, search_strategy: str = "auto", max_docs: int = 5):
        self.search_engine = search_engine
        self.search_strategy = search_strategy
        self.max_docs = max_docs
    
    def get_relevant_documents(self, query: str) -> List[Document]:
        """Hent relevante dokumenter og konverter til LangChain Documents"""
        
        # Brug vores SearchEngine til at finde dokumenter
        search_results = self.search_engine.search(
            query=query,
            limit=self.max_docs,
            search_type=self.search_strategy
        )
        
        # Konverter til LangChain Document format
        documents = []
        for result in search_results:
            # Byg metadata
            metadata = {
                "chunk_id": result.get('chunk_id', ''),
                "title": result.get('title', ''),
                "paragraph": result.get('paragraph', ''),
                "stk": result.get('stk', ''),
                "nr": result.get('nr', ''),
                "type": result.get('type', ''),
                "law_number": result.get('law_number', ''),
                "reference": self._build_reference_string(result)
            }
            
            # Byg page_content
            page_content = result.get('text', '')
            
            # Tilføj kontekst information til content
            if result.get('paragraph'):
                page_content = f"[{self._build_reference_string(result)}]\n\n{page_content}"
            
            doc = Document(
                page_content=page_content,
                metadata=metadata
            )
            documents.append(doc)
        
        return documents
    
    def _build_reference_string(self, result: Dict) -> str:
        """Byg reference string for dokument"""
        parts = []
        if result.get('title'):
            parts.append(result.get('title'))
        if result.get('paragraph'):
            parts.append(result.get('paragraph'))
        if result.get('stk'):
            parts.append(f"stk. {result.get('stk')}")
        if result.get('nr'):
            parts.append(f"nr. {result.get('nr')}")
        
        return ", ".join(parts) if parts else "N/A"

class MultihopJuridiskRAG:
    """
    LangChain-baseret Juridisk RAG med Multihop Reasoning
    
    Kombinerer præcis dokumentsøgning med intelligent multi-step reasoning
    for at besvare komplekse juridiske spørgsmål.
    """
    
    def __init__(self, config: LangChainRAGConfig = None, weaviate_url: str = "http://localhost:8080", verbose: bool = True):
        """
        Initialize LangChain RAG system
        
        Args:
            config: RAG konfiguration
            weaviate_url: Weaviate database URL
            verbose: Print progress og debug info
        """
        self.config = config or LangChainRAGConfig()
        self.verbose = verbose
        
        # Initialize token tracking
        session_name = f"multihop_rag_{time.strftime('%Y%m%d_%H%M%S')}"
        self.token_tracker = initialize_global_tracker(session_name)
        
        # Initialize OpenAI LLM via LangChain (for final answers)
        self.llm = ChatOpenAI(
            model=self.config.model,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            openai_api_key=os.getenv("OPENAI_API_KEY")
        )
        
        # Initialize Claude LLM for analysis tasks if enabled
        if self.config.use_claude_for_analysis:
            try:
                from langchain_anthropic import ChatAnthropic
                self.analysis_llm = ChatAnthropic(
                    model=self.config.analysis_model,
                    temperature=self.config.temperature,
                    max_tokens=self.config.max_tokens,
                    anthropic_api_key=os.getenv("ANTHROPIC_API_KEY")
                )
                if self.verbose:
                    print(f"✅ Claude {self.config.analysis_model} initialized for analysis tasks")
            except ImportError:
                if self.verbose:
                    print("⚠️ langchain_anthropic not available, falling back to OpenAI for analysis")
                self.analysis_llm = self.llm
            except Exception as e:
                if self.verbose:
                    print(f"⚠️ Claude initialization failed: {e}, using OpenAI for analysis")
                self.analysis_llm = self.llm
        else:
            self.analysis_llm = self.llm
        
        # Initialize søgemaskinen
        self.search_engine = SearchEngine(weaviate_url=weaviate_url, verbose=verbose)
        
        # Initialize retriever
        self.retriever = WeaviateRetriever(
            search_engine=self.search_engine,
            search_strategy="auto",
            max_docs=self.config.max_documents_per_hop
        )
        
        # Setup multihop reasoning chain
        self._setup_multihop_chain()
        
        # 🎯 ADVANCED FEATURES - Query Decomposition Integration
        self.decomposition_enabled = QUERY_DECOMPOSITION_AVAILABLE and self.config.enable_query_decomposition
        self.decomposition_integration = None
        self.query_decomposer = None
        
        if self.decomposition_enabled:
            try:
                # 🆕 Try LLM-enhanced decomposer first if available and enabled
                if (LLM_DECOMPOSER_AVAILABLE and 
                    self.config.enable_llm_decomposition and 
                    os.getenv("OPENAI_API_KEY")):
                    
                    llm_config = LLMDecompositionConfig(
                        enable_llm_for_complex_only=self.config.llm_decomposition_for_complex_only,
                        enable_llm_fallback=True,
                        quality_threshold=self.config.llm_decomposition_quality_threshold,
                        max_llm_cost_per_query=self.config.llm_decomposition_max_cost,
                        llm_model=self.config.model,  # Use same model as RAG
                        llm_temperature=self.config.temperature,
                        max_tokens=500  # Smaller for decomposition
                    )
                    
                    self.query_decomposer = LLMEnhancedDecomposer(
                        config=llm_config, 
                        verbose=self.verbose
                    )
                    
                    if self.verbose:
                        print("✅ LLM-Enhanced Query Decomposition enabled")
                
                # Fallback to rule-based decomposer
                elif QUERY_DECOMPOSITION_AVAILABLE:
                    self.decomposition_integration = SimpleRAGIntegration(self)
                    if self.verbose:
                        print("✅ Rule-based Query Decomposition enabled")
                
                else:
                    self.decomposition_enabled = False
                    if self.verbose:
                        print("⚠️ No decomposition system available")
                        
            except Exception as e:
                if self.verbose:
                    print(f"⚠️ Decomposition initialization failed: {e}")
                self.decomposition_enabled = False
        
        # 🎯 ADVANCED FEATURES - Initialize Visualization
        if self.config.enable_visualization and VISUALIZATION_AVAILABLE:
            try:
                self.viz_rag = create_visualization_rag(
                    model_name=self.config.model,
                    tracing_level=self.config.visualization_tracing_level
                )
                self.visualization_enabled = True
                if self.verbose:
                    print("✅ Visualization & Tracing enabled")
            except Exception as e:
                self.visualization_enabled = False
                if self.verbose:
                    print(f"⚠️ Visualization setup failed: {e}")
        else:
            self.visualization_enabled = False
        
        # 🎯 ADVANCED FEATURES - Initialize Performance Monitoring
        if self.config.enable_performance_monitoring:
            self.performance_stats = {
                'total_queries': 0,
                'decomposition_used': 0,
                'direct_queries': 0,
                'avg_response_time': 0.0,
                'complexity_distribution': {'simple': 0, 'medium': 0, 'complex': 0},
                'response_times': []
            }
            self.monitoring_enabled = True
            if self.verbose:
                print("✅ Performance Monitoring enabled")
        else:
            self.monitoring_enabled = False
        
        # 🎯 ADVANCED FEATURES - Initialize Query Decomposition Tracking
        if self.config.enable_tracking and TRACKING_AVAILABLE:
            try:
                self.tracker = QueryDecompositionTracker(self.config.tracking_output_dir)
                self.tracking_enabled = True
                if self.verbose:
                    print("✅ Query Decomposition Tracking enabled")
                    print(f"   Output directory: {self.config.tracking_output_dir}")
            except Exception as e:
                self.tracking_enabled = False
                if self.verbose:
                    print(f"⚠️ Tracking setup failed: {e}")
        else:
            self.tracking_enabled = False
            if self.verbose and self.config.enable_tracking:
                print("⚠️ Tracking requested but not available")
        
        # 🤝 ADVANCED FEATURES - Initialize Interactive Clarification
        if self.config.enable_interactive_clarification and INTERACTIVE_CLARIFICATION_AVAILABLE:
            try:
                self.clarification_engine = InteractiveClarificationEngine(
                    llm_model=self.config.analysis_model,  # Use Claude for clarification
                    verbose=self.verbose
                )
                self.clarification_enabled = True
                if self.verbose:
                    print("✅ Interactive Clarification enabled")
                    print(f"   Max questions per session: {self.config.max_clarifying_questions}")
            except Exception as e:
                self.clarification_enabled = False
                if self.verbose:
                    print(f"⚠️ Interactive Clarification setup failed: {e}")
        else:
            self.clarification_enabled = False
            if self.verbose and self.config.enable_interactive_clarification:
                print("⚠️ Interactive Clarification requested but not available")
        
        # Cross-reference functionality has been removed
        self.cross_reference_enabled = False
        
        # Test forbindelser
        self._validate_connections()
        
        if self.verbose:
            print("🚀 LANGCHAIN MULTIHOP RAG SYSTEM KLAR")
            print(f"   Model: {self.config.model}")
            print(f"   Max hops: {self.config.max_hops}")
            print(f"   Max docs per hop: {self.config.max_documents_per_hop}")
            print(f"   Multihop enabled: {self.config.enable_multihop}")
            print(f"   Query Decomposition: {'✅' if self.decomposition_enabled else '❌'}")
            print(f"   Visualization: {'✅' if self.visualization_enabled else '❌'}")
            print(f"   Performance Monitoring: {'✅' if self.monitoring_enabled else '❌'}")
            print(f"   Query Tracking: {'✅' if self.tracking_enabled else '❌'}")
            print(f"   Token tracking: ✅ {session_name}")

    
    def _setup_multihop_chain(self):
        """Setup LangChain chains for multihop reasoning"""
        
        # STEP 1: Query Analysis Chain - AVANCERET KONTEKSTUEL VERSION
        self.query_analysis_template = PromptTemplate.from_template("""
Du er en GPT-4o-baseret juridisk semantik-specialist. Dit mål er at omdanne brugerens spørgsmål til en præcis plan for retrieval baseret på en fagligt velfunderet forståelse af situationens faktiske karakter og juridiske relevans.

Før du løser opgaven nedenfor, skal du:

🔎 LÆSE SPØRGSMÅLET GRUNDIGT OG KONTEKSTBASERET:
- Identificér hvad personen **faktisk gør, ejer, bebor, modtager eller udfører**.
- Tænk i praktiske forhold som varighed, funktion, status, anvendelse, relation eller ophold.
- Undlad at antage forhold, der ikke er nævnt – fx skattepligtstype, bopæl, grænseoverskridende elementer eller ejerstruktur.

⚖️ REGLER SKAL VÆLGES KONTEKSTAFHÆNGIGT:
- Brug kun love og paragraffer, hvis deres anvendelsesområde passer med de faktiske forhold i spørgsmålet.
- Hvis to regelsæt potentielt kunne være relevante, så vælg det, der **mest præcist matcher scenariet**.
- Undlad at foreslå regler, hvis anvendelsesbetingelser ikke fremgår.

📚 SØGNING SKAL STYRES AF FAKTISK ANVENDELSE:
- Dine søgeforespørgsler skal afspejle de faktiske handlinger eller situationer beskrevet i spørgsmålet (ikke blot begreber).
- Eksempel: Hvis nogen udlejer en bolig i en periode, hvor de selv ikke bor der, må du ikke foreslå søgning efter regler, der kræver beboelse samtidig.

---

**OPGAVE:**
1. Afgør om spørgsmålet er simpelt, medium eller komplekst set juridisk (fx komparativ, årsag-virkning, procedure).
2. Identificér alle relevante love og primære §-henvisninger (fokusér på lovvalg, der matcher det faktiske scenarie).
3. Udtræk nøglebegreber og juridiske koncepter (fx "maskeret udbytte", "midlertidig udlejning", "opholdskrav").
4. Beslut om multihop reasoning er påkrævet (true/false). Hvis ja, forklar kort hvorfor og hvor mange hops (højst 3).
5. Formulér 2–4 præcise, korte søgeforespørgsler, der rammer kernespørgsmålet i en dansk lovtekst-stil (dvs. "udlejning af helårsbolig uden bopæl", "opholdskrav skattepligt Danmark").

SPØRGSMÅL: {question}

RETURNÉR ALT I JSON:
{{
  "complexity": "simple"|"medium"|"complex",
  "laws": ["Ligningsloven", "Kildeskatteloven", …],
  "paragraphs": ["LL § 16 A", "KSL § 2", …],
  "concepts": ["midlertidig udlejning", "opholdskrav", …],
  "needs_multihop": true|false,
  "hop_count": 0|1|2|3,
  "reasoning": "Kort faglig forklaring",
  "search_queries": ["udlejning uden bopæl fradrag", "arbejdsudleje mellemlande", …]
}}
""")
        
        # STEP 2: Document Analysis Chain
        self.doc_analysis_template = PromptTemplate.from_template("""
Du er ekspert i juridisk dokumentanalyse.

Analyser følgende dokumenter og identificér:
1. Nøgleinformation der besvarer spørgsmålet
2. Manglende information der kræver yderligere søgning
3. Referencer til andre paragraffer/love
4. Juridiske koncepter der skal uddybes

SPØRGSMÅL: {question}

DOKUMENTER:
{documents}

SVAR I JSON FORMAT:
{{
    "key_findings": ["finding1", "finding2"],
    "missing_info": ["info1", "info2"],
    "references": ["ref1", "ref2"],
    "needs_more_search": true/false,
    "next_queries": ["query1", "query2"]
}}
""")
        
        # STEP 3: Final Answer Chain - AVANCERET STRUKTURERET VERSION
        self.answer_template = PromptTemplate.from_template("""
[ROLLE]
Du er en GPT-4o-baseret juridisk specialist med specialisering i dansk skatteret. Du skal skrive et fokuseret og autoritativt svar baseret på indsamlet dokumentation.

[PRINCIPPER FOR ANALYSE]
1. Vurdér spørgsmålet ud fra gældende dansk lovgivning, praksis og administrative retningslinjer – kombiner disse i din vurdering.
2. Undersøg altid, om den juridiske virkning afhænger af særlige betingelser, undtagelser eller forskydninger i tid. Antag aldrig, at en virkning automatisk gælder alene ud fra hovedreglen.
3. Brug kun regler, begreber og afgørelser, som fremgår af den tilgængelige dokumentation. Undlad at trække på viden udenfor, medmindre du får eksplicit tilladelse.
4. Brug klare og professionelle formuleringer som "Reglerne fastslår…", "Efter gældende praksis…" osv. Undgå talesprog.
5. Hvis nødvendige oplysninger mangler, begynd svaret med:  
   **"JEG HAR BRUG FOR FLERE OPLYSNINGER:"** og angiv klart hvilke oplysninger, du mangler for at kunne konkludere.

[KONKLUSION OG FORM]
6. Din konklusion skal være entydig: "Ja", "Nej", eller "Det afhænger af…" – og begrundes kort og præcist.
7. Brug aldrig ord som "måske", "sandsynligvis" eller lignende, medmindre der faktisk foreligger anerkendt usikkerhed.
8. Opsummer med en take-home-message, der formidler hovedkonklusionen i én til to sætninger.

[INPUT]
SPØRGSMÅL: {question}  
HOP1_DOKUMENTER: {hop1_docs}  
HOP2_DOKUMENTER: {hop2_docs}  
HOP3_DOKUMENTER: {hop3_docs}  
REASONING_PATH: {reasoning_path}

[OPGAVE]
- Saml alle relevante facts fra hvert hop i kronologisk rækkefølge (Hop 1 → Hop 2 → Hop 3).
- Inddrag og citer præcise lovhenvisninger (f.eks. "Ifølge Ligningsloven § 16 A, stk. 3…").
- Forklar eventuelle modstridende informationer eller praksis mellem kilder.
- Marker tydeligt, hvis noget mangler i dokumentationen ("(ukendt)").
- Strukturér svaret i afsnit med overskrifter som:
  - **"1. Juridisk grundlag"**
  - **"2. Analyse af modstridende kilder"**
  - **"3. Konklusion og take-home-message"**

[OUTPUT FORMAT]
```text
1. Juridisk grundlag:
  Ifølge LL § 16 A, stk. 3 …

2. Analyse af modstridende kilder:
  På den ene side siger LL § 16 A … På den anden side ABL § 39 a, stk. 2 siger …

3. Konklusion og take-home-message:
  Den samlede vurdering er, at …
```
""")
    
    def _validate_connections(self) -> None:
        """Validér at alle forbindelser virker"""
        # Test Weaviate
        if not self.search_engine.test_connection():
            raise ConnectionError("Kan ikke forbinde til Weaviate database")
        
        # Test OpenAI via LangChain
        if not os.getenv("OPENAI_API_KEY"):
            raise ValueError("OPENAI_API_KEY environment variable ikke sat")
        
        try:
            # Quick test af LangChain LLM
            test_response = self.llm.invoke([HumanMessage(content="test")])
        except Exception as e:
            raise ConnectionError(f"Kan ikke forbinde til OpenAI API via LangChain: {e}")
    
    def ask(self, question: str, _recursion_depth: int = 0) -> Dict:
        """
        ASK-metoden med multihop reasoning og query decomposition support
        """
        
        # RECURSION PROTECTION
        if _recursion_depth > 0:
            direct_start = time.time()
            answer = self._process_direct_only(question)
            direct_time = time.time() - direct_start
            return {
                "answer": answer, 
                "strategy_used": "direct_forced",
                "sources": [],
                "document_count": 0,
                "confidence": 0.5,
                "response_time": direct_time,
                "model_used": self.config.model,
                "multihop_used": False,
                "hops_performed": 0
            }
        
        # 🚨 SYNTHESIS LOOP PREVENTION - Detect synthesis prompts and force direct processing
        if ("Baseret på disse delsvar" in question or 
            "synthetiser" in question.lower() or
            "DELSPØRGSMÅL OG SVAR:" in question or
            "synthesis" in question.lower() or
            "kombiner" in question.lower()):
            
            if self.verbose:
                print("🚨 SYNTHESIS PROMPT DETECTED - Using direct LLM processing to prevent loops")
            
            synthesis_start = time.time()
            answer = self._process_direct_only(question)
            synthesis_time = time.time() - synthesis_start
            return {
                "answer": answer, 
                "strategy_used": "synthesis_direct",
                "sources": [],
                "document_count": 0,
                "confidence": 0.7,
                "response_time": synthesis_time,
                "model_used": self.config.model,
                "multihop_used": False,
                "hops_performed": 0
            }
        
        start_time = time.time()
        
        # 🎯 ADVANCED FEATURES - Start Query Tracking
        tracking_session_id = None
        if self.tracking_enabled and self.config.auto_generate_tracking_files:
            try:
                tracking_session_id = self.tracker.start_session(question)
                self.tracker.set_processing_method("multihop_rag")
            except Exception as e:
                if self.verbose:
                    print(f"⚠️ Tracking start failed: {e}")
        
        if self.verbose:
            print(f"\n❓ MULTIHOP SPØRGSMÅL: {question}")
            print("=" * 80)
        
        # 🎯 ADVANCED FEATURES - Query Decomposition Analysis
        decomposition_used = False
        complexity_level = "unknown"
        processing_method = "standard"
        
        # 🤝 EARLY CLARIFICATION CHECK - DISABLED TEMPORARILY DUE TO JSON PARSING LOOPS
        # 🐛 QUICK FIX: Disable clarification completely to prevent infinite loops
        if (False and  # DISABLED
            self.clarification_enabled and 
            self.config.enable_interactive_clarification and 
            _recursion_depth == 0):  # Only for main questions
            
            if self.verbose:
                print("🤝 PRE-PROCESSING CLARIFICATION CHECK...")
            
            # Quick initial RAG for gap assessment
            quick_docs = self.retriever.get_relevant_documents(question)[:3]  # Limited docs for speed
            
            if quick_docs:
                # Generate quick preliminary answer for gap detection
                quick_answer = self._generate_quick_answer(question, quick_docs)
                
                # Check for critical gaps (especially legal correctness)
                has_gaps, gaps = self._detect_information_gaps(question, [self._doc_to_source(doc) for doc in quick_docs], quick_answer)
                
                if has_gaps:
                    critical_gaps = [g for g in gaps if g.priority >= 4]  # Only high priority gaps
                    
                    if critical_gaps:
                        if self.verbose:
                            print(f"🚨 CRITICAL GAPS DETECTED - Switching to clarification mode")
                            print(f"   Critical gaps: {len(critical_gaps)}")
                        
                        # Generate clarifying questions
                        enhanced_gaps = self.clarification_engine.generate_clarifying_questions(question, critical_gaps)
                        
                        # 🎯 TRACKING FIX - Finalize tracking session before returning
                        if self.tracking_enabled and tracking_session_id:
                            try:
                                tracking_file = self.tracker.end_session()
                                if self.verbose:
                                    print(f"📋 Tracking file generated: {tracking_file}")
                            except Exception as e:
                                if self.verbose:
                                    print(f"⚠️ Tracking completion failed: {e}")
                        
                        result = {
                            "answer": f"JEG HAR BRUG FOR FLERE OPLYSNINGER for at give et korrekt juridisk svar:\n\n{quick_answer}",
                            "requires_clarification": True,
                            "clarification_questions": self._format_clarification_questions(enhanced_gaps),
                            "preliminary_answer": quick_answer,
                            "information_gaps": [gap.__dict__ for gap in enhanced_gaps],
                            "strategy_used": "early_clarification_intervention",
                            "sources": [self._doc_to_source(doc) for doc in quick_docs],
                            "document_count": len(quick_docs),
                            "confidence": 0.3,  # Low confidence due to gaps
                            "response_time": time.time() - start_time,
                            "model_used": self.config.model,
                            "multihop_used": False,
                            "hops_performed": 0
                        }
                        
                        # Save output to markdown file for clarification cases too
                        try:
                            output_filename = save_rag_output(question, result)
                            if self.verbose:
                                print(f"📄 Output gemt som: {output_filename}")
                        except Exception as e:
                            if self.verbose:
                                print(f"⚠️ FEJL ved gemning af output: {e}")
                        
                        return result
        
        if self.decomposition_enabled and self.config.auto_decompose_complex_queries:
            if self.verbose:
                print("🧠 ANALYZING QUESTION COMPLEXITY...")
            
            # Use LLM-enhanced decomposer if available
            if hasattr(self, 'query_decomposer') and self.query_decomposer:
                # LLM-enhanced decomposer
                decomp_analysis = self.query_decomposer.decompose_question(question)
                complexity_level = decomp_analysis['complexity']
                needs_decomposition = decomp_analysis['needs_decomposition']
                
                if self.verbose:
                    print(f"   Complexity: {complexity_level}")
                    print(f"   Type: {decomp_analysis['question_type']}")
                    print(f"   Decomposition recommended: {needs_decomposition}")
                    print(f"   LLM Enhanced: {decomp_analysis.get('llm_enhanced', False)}")
                    if 'processing_time' in decomp_analysis:
                        print(f"   Analysis time: {decomp_analysis['processing_time']:.2f}s")
            
            # Fallback to rule-based decomposer
            elif hasattr(self, 'decomposition_integration') and self.decomposition_integration:
                decomp_analysis = self.decomposition_integration.decomposer.decompose_question(question)
                complexity_level = decomp_analysis['complexity']
                needs_decomposition = decomp_analysis['needs_decomposition']
                
                if self.verbose:
                    print(f"   Complexity: {complexity_level}")
                    print(f"   Type: {decomp_analysis['question_type']}")
                    print(f"   Decomposition recommended: {needs_decomposition}")
            
            else:
                # No decomposer available, skip analysis
                if self.verbose:
                    print("   ⚠️ No decomposer available, skipping complexity analysis")
                needs_decomposition = False
            
            # Use decomposition for complex questions
            if needs_decomposition and _recursion_depth == 0:  # Only decompose main questions, not sub-questions
                if self.verbose:
                    print("🧠 USING QUERY DECOMPOSITION STRATEGY...")
                
                # 🎯 Track decomposition trigger
                if self.tracking_enabled and tracking_session_id:
                    self.tracker.set_decomposition_triggered(True, f"Complex {complexity_level} question - {decomp_analysis['question_type']}")
                
                decomposition_used = True
                processing_method = "decomposition"
                
                # Process with decomposition
                result = self._process_with_decomposition(question, decomp_analysis, start_time)
                
                # Add decomposition metadata
                result['decomposition_metadata'] = {
                    'complexity': complexity_level,
                    'question_type': decomp_analysis['question_type'],
                    'sub_questions': decomp_analysis.get('sub_questions', []),
                    'processing_method': 'decomposition',
                    'llm_enhanced': decomp_analysis.get('llm_enhanced', False),
                    'decomposition_method': decomp_analysis.get('decomposition_method', 'rule_based')
                }
                
                # 🐛 FIX: Add advanced_metadata for decomposition results
                result['advanced_metadata'] = {
                    'complexity': complexity_level,
                    'processing_method': processing_method,  # This is "decomposition"
                    'decomposition_used': True,  # Definitely True for decomposition path
                    'decomposition_available': self.decomposition_enabled,
                    'visualization_available': self.visualization_enabled
                }
                
                # Track performance if enabled
                if self.monitoring_enabled:
                    self._track_performance(result, complexity_level, True)
                
                # 🐛 FIX: ADD MISSING TRACKING COMPLETION FOR DECOMPOSITION
                # Complete Query Tracking (copied from main ask() method)
                if self.tracking_enabled and tracking_session_id:
                    try:
                        # Set final answer and processing time
                        total_time = time.time() - start_time
                        self.tracker.set_final_answer(result.get('answer', ''), total_time)
                        
                        # Add any evaluation scores if available
                        if 'evaluation_scores' in result:
                            self.tracker.set_evaluation_scores(result['evaluation_scores'])
                        
                        # Generate tracking markdown file
                        tracking_file = self.tracker.end_session()
                        
                        # Add tracking info to result
                        result['tracking'] = {
                            'session_id': tracking_session_id,
                            'markdown_file': tracking_file,
                            'tracking_enabled': True
                        }
                        
                        if self.verbose:
                            print(f"📋 Tracking file generated: {tracking_file}")
                            
                    except Exception as e:
                        if self.verbose:
                            print(f"⚠️ Tracking completion failed: {e}")
                
                # Save output to markdown file (copied from main ask() method)
                try:
                    if self.verbose:
                        print(f"🔍 DEBUG: Attempting to save RAG output...")
                        print(f"   Question: {question[:50]}...")
                        print(f"   Result keys: {list(result.keys())}")
                        print(f"   Document count: {result.get('document_count', 'N/A')}")
                        print(f"   Answer length: {len(result.get('answer', ''))}")
                    
                    output_filename = save_rag_output(question, result)
                    if self.verbose:
                        print(f"📄 Output gemt som: {output_filename}")
                        
                except Exception as e:
                    if self.verbose:
                        print(f"⚠️ FEJL ved gemning af output: {e}")
                        import traceback
                        print(f"   Traceback: {traceback.format_exc()}")
                    # Also print to stderr so it's always visible
                    import sys
                    print(f"❌ RAG OUTPUT SAVE ERROR: {e}", file=sys.stderr)
                    print(f"❌ Question was: {question[:100]}...", file=sys.stderr)
                
                return result
        
        # Standard processing (original behavior)
        if self.verbose and self.decomposition_enabled:
            print("⚡ USING STANDARD MULTIHOP STRATEGY...")
        
        processing_method = "standard_multihop"
        
        # Store token count before processing
        tracker = get_global_tracker()
        initial_tokens = tracker.get_total_stats()['total_tokens'] if tracker else 0
        initial_cost = tracker.get_total_stats()['total_cost_usd'] if tracker else 0.0
        
        # Process the question
        if self.config.enable_multihop:
            result = self._multihop_reasoning(question, start_time)
        else:
            result = self._single_hop_answer(question, start_time)
        
        # Add advanced metadata
        # 🐛 FIX: Check if result came from decomposition processing
        actual_decomposition_used = (
            decomposition_used or 
            result.get('processing_method') == 'advanced_decomposition' or
            'decomposition_results' in result
        )
        
        result['advanced_metadata'] = {
            'complexity': complexity_level,
            'processing_method': processing_method,
            'decomposition_used': actual_decomposition_used,
            'decomposition_available': self.decomposition_enabled,
            'visualization_available': self.visualization_enabled
        }
        
        # Calculate tokens used for this question
        if tracker:
            final_stats = tracker.get_total_stats()
            tokens_used = final_stats['total_tokens'] - initial_tokens
            cost_for_question = final_stats['total_cost_usd'] - initial_cost
            
            # Add token info to result
            result['token_usage'] = {
                'tokens_this_question': tokens_used,
                'cost_this_question': cost_for_question,
                'total_session_tokens': final_stats['total_tokens'],
                'total_session_cost': final_stats['total_cost_usd']
            }
            
            if self.verbose:
                print(f"\n💰 TOKEN USAGE FOR THIS QUESTION:")
                print(f"   Tokens used: {tokens_used:,}")
                print(f"   Cost: ${cost_for_question:.4f} USD ({cost_for_question * 6.7:.3f} DKK)")
                print(f"   Session total: {final_stats['total_tokens']:,} tokens (${final_stats['total_cost_usd']:.4f} USD / {final_stats['total_cost_usd'] * 6.7:.2f} DKK)")
        
        # Track performance if enabled
        if self.monitoring_enabled:
            self._track_performance(result, complexity_level, actual_decomposition_used)
        
        # 🎯 ADVANCED FEATURES - Complete Query Tracking
        if self.tracking_enabled and tracking_session_id:
            try:
                # Set final answer and processing time
                total_time = time.time() - start_time
                self.tracker.set_final_answer(result.get('answer', ''), total_time)
                
                # Add any evaluation scores if available
                if 'evaluation_scores' in result:
                    self.tracker.set_evaluation_scores(result['evaluation_scores'])
                
                # Generate tracking markdown file
                tracking_file = self.tracker.end_session()
                
                # Add tracking info to result
                result['tracking'] = {
                    'session_id': tracking_session_id,
                    'markdown_file': tracking_file,
                    'tracking_enabled': True
                }
                
                if self.verbose:
                    print(f"📋 Tracking file generated: {tracking_file}")
                    
            except Exception as e:
                if self.verbose:
                    print(f"⚠️ Tracking completion failed: {e}")
        
        # Track when decomposition is NOT used
        if self.tracking_enabled and tracking_session_id and not actual_decomposition_used:
            try:
                self.tracker.set_decomposition_triggered(False, f"Standard {processing_method} processing")
            except Exception as e:
                if self.verbose:
                    print(f"⚠️ Tracking update failed: {e}")
        
        # Save output to markdown file
        try:
            if self.verbose:
                print(f"🔍 DEBUG: Attempting to save RAG output...")
                print(f"   Question: {question[:50]}...")
                print(f"   Result keys: {list(result.keys())}")
                print(f"   Document count: {result.get('document_count', 'N/A')}")
                print(f"   Answer length: {len(result.get('answer', ''))}")
            
            output_filename = save_rag_output(question, result)
            if self.verbose:
                print(f"📄 Output gemt som: {output_filename}")
                
        except Exception as e:
            if self.verbose:
                print(f"⚠️ FEJL ved gemning af output: {e}")
                import traceback
                print(f"   Traceback: {traceback.format_exc()}")
            # Also print to stderr so it's always visible
            import sys
            print(f"❌ RAG OUTPUT SAVE ERROR: {e}", file=sys.stderr)
            print(f"❌ Question was: {question[:100]}...", file=sys.stderr)
        
        return result
    
    def get_session_token_stats(self) -> Dict:
        """Get token statistics for the current session"""
        tracker = get_global_tracker()
        if tracker:
            return tracker.get_total_stats()
        return {"error": "Token tracker not available"}
    
    def print_session_token_summary(self, detailed: bool = False):
        """Print a summary of token usage for this session"""
        print_global_summary(detailed)
    
    def _multihop_reasoning(self, question: str, start_time: float) -> Dict:
        """
        MULTIHOP REASONING PIPELINE - FORBEDRET VERSION
        """
        reasoning_path = []
        all_documents = {"hop1": [], "hop2": [], "hop3": []}
        
        # STEP 1: Query Analysis
        if self.verbose:
            print("🔍 STEP 1: Forbedret Query Analysis")
        
        query_analysis = self._analyze_query(question)
        reasoning_path.append({
            "step": "query_analysis",
            "analysis": query_analysis,
            "timestamp": time.time() - start_time
        })
        
        # 🎯 Track query analysis in tracker
        if self.tracking_enabled and hasattr(self, 'tracker') and self.tracker.current_session:
            try:
                self.tracker.set_query_analysis(query_analysis)
                self.tracker.add_reasoning_path_step({
                    "step": "query_analysis",
                    "analysis": query_analysis,
                    "timestamp": time.time() - start_time
                })
            except Exception as e:
                if self.verbose:
                    print(f"⚠️ Query analysis tracking failed: {e}")
        
        # Use planned hop count and search queries from analysis
        planned_hops = min(query_analysis.get("hop_count", 1), self.config.max_hops)
        search_queries = query_analysis.get("search_queries", [question])
        
        if self.verbose:
            print(f"   📋 Planlagt {planned_hops} hops med {len(search_queries)} search queries")
            print(f"   🎯 Complexity: {query_analysis.get('complexity', 'unknown')}")
        
        # STEP 2: Initial Search (HOP 1) - Use first search query
        if self.verbose:
            print("🔍 STEP 2: Initial Search (HOP 1)")
        
        first_query = search_queries[0] if search_queries else question
        hop1_start = time.time()
        initial_docs = self._perform_search(first_query, hop_number=1)
        all_documents["hop1"] = initial_docs
        hop1_time = time.time() - hop1_start
        
        # 🎯 Track HOP 1 in tracker
        if self.tracking_enabled and hasattr(self, 'tracker') and self.tracker.current_session:
            try:
                self.tracker.add_multihop_step(
                    hop_number=1,
                    search_query=first_query,
                    search_type="hybrid_semantic",
                    documents=initial_docs,
                    analysis={},
                    processing_time=hop1_time
                )
            except Exception as e:
                if self.verbose:
                    print(f"⚠️ HOP 1 tracking failed: {e}")
        
        if not initial_docs:
            return self._create_no_results_response(question, reasoning_path, time.time() - start_time)
        
        # STEP 3: Analyze Initial Results (Skip for sub-questions to prevent hanging)
        if getattr(self, '_processing_subquestion', False):
            # For sub-questions, skip document analysis to prevent hanging
            doc_analysis = {"needs_more_search": False, "next_queries": []}
            if self.verbose:
                print("⚡ Skipping document analysis for sub-question (performance optimization)")
        else:
            doc_analysis = self._analyze_documents(question, initial_docs, hop_number=1)
        
        reasoning_path.append({
            "step": "hop1_analysis",
            "analysis": doc_analysis,
            "documents_found": len(initial_docs),
            "timestamp": time.time() - start_time
        })
        
        # STEP 4: Additional hops based on planned strategy
        current_hop = 2
        
        # HOP 2 - Use second search query if available or doc analysis suggestions
        if planned_hops >= 2 and current_hop <= self.config.max_hops:
            if self.verbose:
                print("🔍 STEP 4: Follow-up Search (HOP 2)")
            
            # Prefer second search query from analysis, fallback to doc analysis
            hop2_queries = []
            if len(search_queries) > 1:
                hop2_queries.append(search_queries[1])
            
            # Add queries from document analysis
            if doc_analysis.get("needs_more_search"):
                hop2_queries.extend(doc_analysis.get("next_queries", [])[:2])
            
            # Remove duplicates while preserving order
            seen = set()
            unique_queries = []
            for q in hop2_queries:
                if q not in seen:
                    seen.add(q)
                    unique_queries.append(q)
            
            for next_query in unique_queries[:2]:  # Max 2 follow-up queries
                hop2_start = time.time()
                hop2_docs = self._perform_search(next_query, hop_number=2)
                all_documents["hop2"].extend(hop2_docs)
                hop2_time = time.time() - hop2_start
                
                # 🎯 Track HOP 2 in tracker
                if self.tracking_enabled and hasattr(self, 'tracker') and self.tracker.current_session:
                    try:
                        self.tracker.add_multihop_step(
                            hop_number=2,
                            search_query=next_query,
                            search_type="follow_up_search",
                            documents=hop2_docs,
                            analysis={},
                            processing_time=hop2_time
                        )
                    except Exception as e:
                        if self.verbose:
                            print(f"⚠️ HOP 2 tracking failed: {e}")
            
            if all_documents["hop2"]:
                # Skip HOP 2 analysis for sub-questions to prevent hanging
                if getattr(self, '_processing_subquestion', False):
                    hop2_analysis = {"needs_more_search": False, "next_queries": []}
                    if self.verbose:
                        print("⚡ Skipping HOP 2 document analysis for sub-question")
                else:
                    hop2_analysis = self._analyze_documents(question, all_documents["hop2"], hop_number=2)
                
                reasoning_path.append({
                    "step": "hop2_analysis", 
                    "analysis": hop2_analysis,
                    "documents_found": len(all_documents["hop2"]),
                    "timestamp": time.time() - start_time
                })
                current_hop = 3
                
                # HOP 3 - Use third search query or deep analysis
                if planned_hops >= 3 and current_hop <= self.config.max_hops:
                    if self.verbose:
                        print("🔍 STEP 5: Deep Search (HOP 3)")
                    
                    hop3_queries = []
                    if len(search_queries) > 2:
                        hop3_queries.append(search_queries[2])
                    
                    if hop2_analysis.get("needs_more_search"):
                        hop3_queries.extend(hop2_analysis.get("next_queries", [])[:1])
                    
                    # Remove duplicates
                    seen = set()
                    unique_queries = []
                    for q in hop3_queries:
                        if q not in seen:
                            seen.add(q)
                            unique_queries.append(q)
                    
                    for next_query in unique_queries[:1]:  # Max 1 deep query
                        hop3_start = time.time()
                        hop3_docs = self._perform_search(next_query, hop_number=3)
                        all_documents["hop3"].extend(hop3_docs)
                        hop3_time = time.time() - hop3_start
                        
                        # 🎯 Track HOP 3 in tracker
                        if self.tracking_enabled and hasattr(self, 'tracker') and self.tracker.current_session:
                            try:
                                self.tracker.add_multihop_step(
                                    hop_number=3,
                                    search_query=next_query,
                                    search_type="deep_search",
                                    documents=hop3_docs,
                                    analysis=hop2_analysis,
                                    processing_time=hop3_time
                                )
                            except Exception as e:
                                if self.verbose:
                                    print(f"⚠️ HOP 3 tracking failed: {e}")
        
        # STEP 5: Generate Final Answer
        if self.verbose:
            total_docs = sum(len(docs) for docs in all_documents.values())
            print(f"🤖 STEP 6: Generate Multihop Answer ({total_docs} documents)")
        
        final_answer = self._generate_multihop_answer(question, all_documents, reasoning_path)
        
        # STEP 6: Package Response
        response_time = time.time() - start_time
        return self._package_multihop_response(final_answer, all_documents, reasoning_path, response_time)
    
    def _analyze_query(self, question: str) -> Dict:
        """Analyser spørgsmål for multihop strategi - SIMPLIFIED VERSION (Claude disabled)"""
        try:
            # 🚨 SIMPLIFIED QUERY ANALYSIS: Use rule-based logic instead of Claude to prevent hanging
            if self.verbose:
                print("⚡ Using simplified query analysis (Claude disabled for stability)")
            
            # Simple rule-based analysis
            question_lower = question.lower()
            
            # Detect complexity based on question patterns
            complexity = "simple"
            if any(word in question_lower for word in ['sammenhæng', 'konsekvens', 'påvirker', 'forskellen', 'hvordan påvirker']):
                complexity = "complex"
            elif any(word in question_lower for word in ['hvordan', 'hvilke', 'definition', 'regler']):
                complexity = "medium"
                
            # Detect laws mentioned
            laws = []
            if 'ligningsloven' in question_lower or 'll' in question_lower:
                laws.append("Ligningsloven")
            if 'personskatteloven' in question_lower or 'psl' in question_lower:
                laws.append("Personskatteloven")
            if 'kildeskatteloven' in question_lower or 'ksl' in question_lower:
                laws.append("Kildeskatteloven")
                
            # Simple concept extraction
            concepts = []
            if 'bundfradrag' in question_lower:
                concepts.append("bundfradrag")
            if 'udlejning' in question_lower:
                concepts.append("udlejning")
            if 'helårsbolig' in question_lower:
                concepts.append("helårsbolig")
            if 'lejeindtægt' in question_lower:
                concepts.append("lejeindtægter")
                
            # Determine multihop needs
            needs_multihop = complexity in ["medium", "complex"]
            hop_count = 2 if complexity == "complex" else (1 if complexity == "medium" else 0)
            
            # Generate search queries
            search_queries = [question]
            if complexity == "complex":
                # Add specific searches for complex questions
                search_queries.extend([
                    f"{' '.join(concepts[:2])} definition",
                    f"{' '.join(laws[:1])} {' '.join(concepts[:1])}" if laws and concepts else question,
                    f"{' '.join(concepts[:1])} betingelser" if concepts else question
                ])
            elif complexity == "medium":
                search_queries.append(f"{' '.join(concepts[:2])} {' '.join(laws[:1])}" if concepts and laws else question)
            
            result = {
                "complexity": complexity,
                "laws": laws,
                "paragraphs": [],  # Not extracted in simplified version
                "concepts": concepts,
                "needs_multihop": needs_multihop,
                "hop_count": hop_count,
                "reasoning": f"Simplified rule-based analysis: {complexity}",
                "search_queries": search_queries[:4]  # Limit to 4 queries
            }
            
            # Log simplified analysis if verbose
            if self.verbose:
                print(f"🧠 CLAUDE-FREE SIMPLIFIED QUERY ANALYSIS (v2.0):")
                print(f"   Complexity: {result['complexity']}")
                print(f"   Laws: {', '.join(result['laws'][:3])}{'...' if len(result['laws']) > 3 else ''}")
                print(f"   Concepts: {', '.join(result['concepts'][:3])}{'...' if len(result['concepts']) > 3 else ''}")
                print(f"   Multihop: {result['needs_multihop']} (hops: {result['hop_count']})")
                print(f"   Search queries: {len(result['search_queries'])}")
            
            return result
            
        except Exception as e:
            if self.verbose:
                print(f"⚠️  Query analysis fejl: {e}")
            return {
                "complexity": "medium",
                "laws": [],
                "paragraphs": [],
                "concepts": [],
                "needs_multihop": False,
                "hop_count": 0, 
                "reasoning": f"Error: {str(e)}",
                "search_queries": [question]
            }
    
    def _perform_search(self, query: str, hop_number: int) -> List[Document]:
        """Udfør søgning for et specifikt hop med cross-reference enhancement"""
        if self.verbose:
            print(f"   🔎 Søger (HOP {hop_number}): {query}")
        
        # Initial retrieval
        docs = self.retriever.get_relevant_documents(query)
        initial_count = len(docs)
        
        # Cross-reference functionality has been removed
        
        if self.verbose:
            print(f"   📄 Fandt {len(docs)} dokumenter")
        
        return docs
    
    def _build_reference_from_chunk(self, chunk: Dict) -> str:
        """Build reference string from chunk dict"""
        parts = []
        if chunk.get('title'):
            parts.append(chunk.get('title'))
        if chunk.get('paragraph'):
            parts.append(chunk.get('paragraph'))
        return ", ".join(parts) if parts else "N/A"
    
    def _analyze_documents(self, question: str, documents: List[Document], hop_number: int) -> Dict:
        """Analyser dokumenter for at bestemme næste skridt - SIMPLIFIED VERSION"""
        try:
            # 🚨 TIMEOUT PROTECTION: Skip analysis if running too long or for sub-questions
            if getattr(self, '_processing_subquestion', False):
                if self.verbose:
                    print(f"⚡ Skipping document analysis for sub-question (performance optimization)")
                return {"needs_more_search": False, "next_queries": []}
            
            # 🚨 SIMPLIFIED ANALYSIS: Use rule-based logic instead of Claude to prevent hanging
            if self.verbose:
                print("⚡ Using simplified document analysis (Claude disabled for stability)")
            
            # Simple rule-based analysis instead of Claude to prevent hanging
            if hop_number == 1 and len(documents) < 3:
                return {
                    "needs_more_search": True,
                    "next_queries": [f"{question} details", f"{question} examples"],
                    "reasoning": "Few documents found, searching for more details"
                }
            else:
                return {
                    "needs_more_search": False,
                    "next_queries": [],
                    "reasoning": "Sufficient documents found"
                }
                
        except Exception as e:
            if self.verbose:
                print(f"⚠️  Document analysis fejl: {e}")
            return {"needs_more_search": False, "next_queries": []}
    
    def _generate_multihop_answer(self, question: str, all_documents: Dict, reasoning_path: List) -> str:
        """Generer final answer baseret på alle hops"""
        
        # Format documents fra alle hops
        hop1_text = self._format_documents_for_prompt(all_documents["hop1"])
        hop2_text = self._format_documents_for_prompt(all_documents["hop2"])
        hop3_text = self._format_documents_for_prompt(all_documents["hop3"])
        
        # Format reasoning path
        reasoning_text = "\n".join([
            f"STEP {i+1}: {step['step']} -> {step.get('analysis', {}).get('reasoning', 'N/A')}"
            for i, step in enumerate(reasoning_path)
        ])
        
        prompt = self.answer_template.format(
            question=question,
            hop1_docs=hop1_text,
            hop2_docs=hop2_text,
            hop3_docs=hop3_text,
            reasoning_path=reasoning_text
        )
        
        # Create messages for tracking - Use GPT-4o for final answer generation
        messages = [HumanMessage(content=prompt)]
        response = self.llm.invoke(messages)
        
        # Track token usage
        total_docs = sum(len(docs) for docs in all_documents.values())
        track_completion_global(
            process_name="multihop_rag",
            messages=[{"role": "user", "content": prompt}],
            response=response,
            model=self.config.model,
            metadata={
                "step": "final_answer_generation",
                "total_documents": total_docs,
                "hop1_docs": len(all_documents["hop1"]),
                "hop2_docs": len(all_documents["hop2"]),
                "hop3_docs": len(all_documents["hop3"]),
                "reasoning_steps": len(reasoning_path),
                "question_length": len(question)
            }
        )
        
        return response.content
    
    def _format_documents_for_prompt(self, documents: List[Document]) -> str:
        """Format dokumenter til LLM prompt med faktiske kildehenvisninger"""
        if not documents:
            return "Ingen dokumenter fundet i dette hop."
        
        formatted = []
        for i, doc in enumerate(documents, 1):
            metadata = doc.metadata
            reference = metadata.get('reference', f'Dokument {i}')
            
            # Use actual reference as document identifier instead of generic number
            formatted.append(f"""
KILDE [{reference}]:
Chunk ID: {metadata.get('chunk_id', 'N/A')[:8]}...
Type: {metadata.get('type', 'N/A')}
Titel: {metadata.get('title', 'N/A')}

INDHOLD:
{doc.page_content[:1000]}{'...' if len(doc.page_content) > 1000 else ''}
""")
        
        return "\n".join(formatted)
    
    def _single_hop_answer(self, question: str, start_time: float) -> Dict:
        """Fallback til single-hop hvis multihop er deaktiveret"""
        if self.verbose:
            print("🔍 SINGLE HOP MODE")
        
        # Simpel retrieval
        documents = self.retriever.get_relevant_documents(question)
        
        if not documents:
            return self._create_no_results_response(question, [], time.time() - start_time)
        
        # Simpel generation
        docs_text = self._format_documents_for_prompt(documents)
        
        simple_prompt = f"""
Du er ekspert i dansk skatteret. Besvar følgende spørgsmål baseret på dokumenterne.

VIGTIGE CITATIONSINSTRUKSER:
- CITER FAKTISKE KILDER: Brug faktiske kildehenvisninger (f.eks. "KSL § 2, stk. 1") IKKE generiske henvisninger som "dokument 1"
- Brug formatet: "Ifølge [faktisk kildehenvisning]..." eller "Som anført i [faktisk kildehenvisning]..."

EKSEMPEL PÅ KORREKT CITERING:
✅ "Ifølge KSL § 2, stk. 1..."
✅ "Som anført i LBL § 15 A..."
❌ "Ifølge dokument 1..."

SPØRGSMÅL: {question}

DOKUMENTER:
{docs_text}

SVAR MED FAKTISKE KILDEHENVISNINGER:
"""
        
        # Create messages for tracking
        messages = [HumanMessage(content=simple_prompt)]
        response = self.llm.invoke(messages)
        
        # Track token usage
        track_completion_global(
            process_name="multihop_rag",
            messages=[{"role": "user", "content": simple_prompt}],
            response=response,
            model=self.config.model,
            metadata={
                "step": "single_hop_answer",
                "document_count": len(documents),
                "question_length": len(question)
            }
        )
        
        return {
            "answer": response.content,
            "sources": [self._doc_to_source(doc) for doc in documents],
            "document_count": len(documents),
            "reasoning_path": [{"step": "single_hop", "documents_found": len(documents)}],
            "multihop_used": False,
            "response_time": time.time() - start_time,
            "model_used": self.config.model
        }
    
    def _package_multihop_response(self, answer: str, all_documents: Dict, reasoning_path: List, response_time: float) -> Dict:
        """Package final multihop response"""
        
        # Saml alle dokumenter
        all_docs = all_documents["hop1"] + all_documents["hop2"] + all_documents["hop3"]
        
        # Beregn confidence baseret på antal hops og dokumenter
        confidence = self._calculate_multihop_confidence(all_documents, reasoning_path)
        
        # Extract query analysis from reasoning path if available
        query_analysis = None
        for step in reasoning_path:
            if step.get("step") == "query_analysis" and "analysis" in step:
                query_analysis = step["analysis"]
                break

        return {
            "answer": answer,
            "sources": [self._doc_to_source(doc) for doc in all_docs],
            "document_count": len(all_docs),
            "confidence": confidence,
            "reasoning_path": reasoning_path,
            "multihop_used": True,
            "hops_performed": len([step for step in reasoning_path if "hop" in step["step"]]),
            "documents_per_hop": {
                "hop1": len(all_documents["hop1"]),
                "hop2": len(all_documents["hop2"]),
                "hop3": len(all_documents["hop3"])
            },
            "response_time": response_time,
            "model_used": self.config.model,
            "config": {
                "max_hops": self.config.max_hops,
                "max_docs_per_hop": self.config.max_documents_per_hop,
                "enable_multihop": self.config.enable_multihop
            },
            "query_analysis": query_analysis  # Add query analysis to response for tracking
        }
    
    def _doc_to_source(self, doc: Document) -> Dict:
        """Konverter LangChain Document til source info"""
        return {
            "chunk_id": doc.metadata.get('chunk_id', 'N/A'),
            "title": doc.metadata.get('title', 'N/A'),
            "reference": doc.metadata.get('reference', 'N/A'),
            "type": doc.metadata.get('type', 'N/A'),
            "text_preview": doc.page_content[:200] + "..."
        }
    
    def _calculate_multihop_confidence(self, all_documents: Dict, reasoning_path: List) -> float:
        """Beregn confidence score for multihop answer"""
        base_score = 0.5
        
        # Boost for flere dokumenter
        total_docs = sum(len(docs) for docs in all_documents.values())
        if total_docs >= 5:
            base_score += 0.2
        elif total_docs >= 3:
            base_score += 0.1
        
        # Boost for successful multihop
        successful_hops = len([step for step in reasoning_path if "hop" in step["step"] and step.get("documents_found", 0) > 0])
        base_score += successful_hops * 0.1
        
        # Boost for paragraph documents
        paragraph_docs = sum(1 for docs in all_documents.values() for doc in docs if doc.metadata.get('type') == 'paragraf')
        if paragraph_docs > 0:
            base_score += 0.1
        
        return min(base_score, 1.0)
    
    def _create_no_results_response(self, question: str, reasoning_path: List, response_time: float) -> Dict:
        """Håndter tilfælde hvor ingen dokumenter findes"""
        return {
            "answer": "Beklager, jeg kunne ikke finde relevante juridiske dokumenter for dit spørgsmål gennem multihop søgning. Prøv at omformulere spørgsmålet eller vær mere specifik.",
            "sources": [],
            "document_count": 0,
            "confidence": 0.0,
            "reasoning_path": reasoning_path,
            "multihop_used": True,
            "hops_performed": 0,
            "response_time": response_time,
            "model_used": self.config.model
        }
    
    def interactive_mode(self):
        """Interaktiv multihop RAG session"""
        print("\n🎯 LANGCHAIN MULTIHOP RAG - INTERAKTIV MODE")
        print("=" * 60)
        print("Stil komplekse juridiske spørgsmål - indtast 'quit' for at afslutte")
        print("\n📋 KOMMANDOER:")
        print("  '/hops on|off' - toggle multihop reasoning")
        print("  '/clarify on|off' - toggle interactive clarification")
        print("  '/config' - vis nuværende konfiguration")
        print("  '/outputs' - vis gemte output filer")
        print("  '/help' - vis hjælp")
        print("\n🎯 ADVANCED FEATURES:")
        print("  '/decomp on|off' - toggle query decomposition")
        print("  '/viz on|off' - toggle visualization (hvis tilgængelig)")
        print("  '/performance' - vis performance rapport")
        print("  '/status' - vis advanced system status")
        print("  '/demo' - test advanced features med eksempel spørgsmål")
        
        while True:
            try:
                question = input("\n❓ Spørgsmål: ").strip()
                
                if question.lower() in ['quit', 'q', 'exit']:
                    print("👋 Farvel!")
                    break
                elif question.startswith('/hops'):
                    setting = question.split()[-1] if len(question.split()) > 1 else "on"
                    self.config.enable_multihop = setting.lower() == "on"
                    print(f"✅ Multihop {'aktiveret' if self.config.enable_multihop else 'deaktiveret'}")
                    continue
                elif question.startswith('/decomp'):
                    setting = question.split()[-1] if len(question.split()) > 1 else "on"
                    self.config.enable_query_decomposition = setting.lower() == "on"
                    print(f"🧠 Query Decomposition {'aktiveret' if self.config.enable_query_decomposition else 'deaktiveret'}")
                    if self.config.enable_query_decomposition and not self.decomposition_enabled:
                        print("   ⚠️ Advarsel: Query decomposition er ikke tilgængelig (mangler filer)")
                    continue
                elif question.startswith('/clarify'):
                    setting = question.split()[-1] if len(question.split()) > 1 else "on"
                    enable_clarify = setting.lower() == "on"
                    self.config.enable_interactive_clarification = enable_clarify
                    print(f"🤝 Interactive Clarification {'aktiveret' if enable_clarify else 'deaktiveret'}")
                    if enable_clarify and not self.clarification_enabled:
                        print("   ⚠️ Advarsel: Interactive clarification er ikke tilgængelig")
                    continue
                elif question.startswith('/viz'):
                    setting = question.split()[-1] if len(question.split()) > 1 else "on"
                    if setting.lower() == "on":
                        self.enable_visualization()
                    else:
                        self.disable_visualization()
                    continue
                elif question == '/performance':
                    print(self.get_performance_report())
                    continue
                elif question == '/status':
                    status = self.get_advanced_system_status()
                    print("\n🎯 ADVANCED SYSTEM STATUS:")
                    print("=" * 40)
                    print(f"Query Decomposition: {'✅' if status['decomposition']['enabled'] else '❌'}")
                    print(f"Interactive Clarification: {'✅' if status['clarification']['enabled'] else '❌'} (Config: {'✅' if status['clarification']['config_enabled'] else '❌'})")
                    print(f"Visualization: {'✅' if status['visualization']['enabled'] else '❌'}")
                    print(f"Performance Monitoring: {'✅' if status['monitoring']['enabled'] else '❌'}")
                    print(f"Model: {status['system_info']['model']}")
                    print(f"Multihop: {'✅' if status['system_info']['multihop_enabled'] else '❌'}")
                    continue
                elif question == '/demo':
                    print("\n🧪 TESTING ADVANCED FEATURES...")
                    print("=" * 40)
                    demo_question = "Hvornår beskattes maskeret udbytte efter LL § 16 A, og hvordan adskiller det sig fra løn?"
                    print(f"Demo spørgsmål: {demo_question}")
                    print("\nProcessing...")
                    
                    # Temporarily enable features for demo
                    old_decomp = self.config.enable_query_decomposition
                    old_auto = self.config.auto_decompose_complex_queries
                    self.config.enable_query_decomposition = True
                    self.config.auto_decompose_complex_queries = True
                    
                    try:
                        result = self.ask(demo_question)
                        print(f"\n✅ Demo completed successfully!")
                        print(f"   Processing method: {result.get('advanced_metadata', {}).get('processing_method', 'N/A')}")
                        print(f"   Decomposition used: {result.get('advanced_metadata', {}).get('decomposition_used', False)}")
                        print(f"   Response time: {result.get('response_time', 0):.2f}s")
                    except Exception as e:
                        print(f"❌ Demo fejl: {e}")
                    finally:
                        # Restore settings
                        self.config.enable_query_decomposition = old_decomp
                        self.config.auto_decompose_complex_queries = old_auto
                    continue
                elif question == '/config':
                    print(f"\n📊 NUVÆRENDE KONFIGURATION:")
                    print("=" * 40)
                    print(f"Model: {self.config.model}")
                    print(f"Max hops: {self.config.max_hops}")
                    print(f"Max docs per hop: {self.config.max_documents_per_hop}")
                    print(f"Multihop enabled: {self.config.enable_multihop}")
                    print(f"\n🎯 ADVANCED FEATURES:")
                    print(f"Query Decomposition: {self.config.enable_query_decomposition}")
                    print(f"Auto Decompose: {self.config.auto_decompose_complex_queries}")
                    print(f"Interactive Clarification: {self.config.enable_interactive_clarification}")
                    print(f"Clarification Available: {self.clarification_enabled}")
                    print(f"Visualization: {self.config.enable_visualization}")
                    print(f"Performance Monitoring: {self.config.enable_performance_monitoring}")
                    continue
                elif question == '/outputs':
                    handler = get_output_handler()
                    saved_files = handler.list_saved_outputs()
                    
                    if saved_files:
                        print(f"\n📁 Gemte output filer ({len(saved_files)}):")
                        for i, filename in enumerate(saved_files[:10], 1):  # Show latest 10
                            print(f"   {i}. {filename}")
                        if len(saved_files) > 10:
                            print(f"   ... og {len(saved_files) - 10} flere")
                        print(f"\n📂 Location: {handler.output_dir}")
                    else:
                        print("📭 Ingen output filer fundet endnu")
                    continue
                elif question == '/help':
                    print("\n📖 HJÆLP - KOMPLEKSE JURIDISKE SPØRGSMÅL:")
                    print("=" * 50)
                    print("Eksempler på spørgsmål der automatisk udløser decomposition:")
                    print("  • 'Hvornår beskattes maskeret udbytte efter LL § 16 A, og hvordan adskiller det sig fra løn?'")
                    print("  • 'Sammenhæng mellem KSL § 2 og LSL § 7 i praksis?'")
                    print("  • 'Hvordan påvirker ABL andre skattelove?'")
                    print("  • 'Forskellen mellem kildeskattelovens § 2 og ligningslovens § 7?'")
                    print("\nEnkle spørgsmål (direkte processing):")
                    print("  • 'Hvad siger KSL § 2?")
                    print("  • 'Definition af maskeret udbytte'")
                    print("  • 'Skattepligt efter LSL § 7'")
                    continue
                elif not question:
                    continue
                
                # Process spørgsmål med multihop
                result = self.ask(question)
                
                # 🤝 CHECK FOR CLARIFICATION QUESTIONS FIRST
                if result.get('requires_clarification'):
                    print(f"\n🤝 CLARIFICATION PÅKRÆVET:")
                    print("=" * 50)
                    print(f"💡 Jeg har brug for flere oplysninger for at give et præcist juridisk svar.")
                    
                    questions = result.get('clarification_questions', [])
                    if questions:
                        print(f"\n❓ OPKLARENDE SPØRGSMÅL ({len(questions)}):")
                        for i, q in enumerate(questions, 1):
                            print(f"\n{i}. {q['question']}")
                            print(f"   📝 Type: {q['type']}")
                            print(f"   ⭐ Prioritet: {q['priority']}/5")
                            if q.get('examples'):
                                print(f"   💡 Eksempler: {', '.join(q['examples'][:2])}")
                        
                        print(f"\n📋 For at få et komplet svar, brug:")
                        print(f"   1. Start clarification session")
                        print(f"   2. Besvar spørgsmålene")
                        print(f"   3. Få forbedret juridisk analyse")
                    
                    # Also show preliminary answer
                    prelim_answer = result.get('preliminary_answer', result.get('answer', ''))
                    if prelim_answer and len(prelim_answer) > 50:
                        print(f"\n📝 FORELØBIGT SVAR (baseret på begrænset info):")
                        print("-" * 50)
                        print(prelim_answer)
                else:
                    # Normal answer display
                    print(f"\n💬 MULTIHOP SVAR:")
                    print("-" * 50)
                    print(result['answer'])
                
                print(f"\n📊 MULTIHOP METADATA:")
                print(f"   Kilder: {result['document_count']} dokumenter")
                print(f"   Confidence: {result['confidence']:.1%}")
                print(f"   Hops performed: {result.get('hops_performed', 0)}")
                print(f"   Tid: {result['response_time']:.1f}s")
                print(f"   Model: {result.get('model_used', self.config.model)}")  # Safe access with fallback
                
                # Show strategy used if clarification
                if result.get('strategy_used') == 'early_clarification_intervention':
                    print(f"   🤝 Strategy: Clarification intervention")
                
                # Show advanced metadata if available
                if result.get('advanced_metadata'):
                    adv_meta = result['advanced_metadata']
                    print(f"\n🎯 ADVANCED METADATA:")
                    print(f"   Processing Method: {adv_meta.get('processing_method', 'N/A')}")
                    print(f"   Complexity: {adv_meta.get('complexity', 'N/A')}")
                    print(f"   Decomposition Used: {adv_meta.get('decomposition_used', False)}")
                    
                    if result.get('decomposition_metadata'):
                        decomp_meta = result['decomposition_metadata']
                        print(f"   Sub-questions: {len(decomp_meta.get('sub_questions', []))}")
                        print(f"   Question Type: {decomp_meta.get('question_type', 'N/A')}")
                
                if result.get('reasoning_path'):
                    print(f"\n🧠 REASONING PATH:")
                    for i, step in enumerate(result['reasoning_path'], 1):
                        print(f"   {i}. {step['step']}: {step.get('documents_found', 0)} docs")
                
                if result.get('sources'):
                    print(f"\n📚 KILDER (Top 3):")
                    for i, source in enumerate(result['sources'][:3], 1):
                        print(f"   {i}. {source['reference']} ({source['chunk_id'][:8]}...)")
                
            except KeyboardInterrupt:
                print("\n👋 Afbrudt")
                break
            except EOFError:
                break

    # 🎯 ADVANCED FEATURES - New Methods
    
    def _process_with_decomposition(self, question: str, decomp_analysis: Dict, start_time: float) -> Dict:
        """
        Process question using query decomposition strategy
        
        Args:
            question: Original question
            decomp_analysis: Analysis from query decomposer
            start_time: Start time for tracking
            
        Returns:
            Complete response with decomposition metadata
        """
        if self.verbose:
            sub_questions = decomp_analysis.get('sub_questions', [])
            print(f"   Generated {len(sub_questions)} sub-questions:")
            for i, sq in enumerate(sub_questions, 1):
                print(f"   {i}. {sq}")
        
        # 🚨 FIXED: Determine which decomposer to use
        if hasattr(self, 'query_decomposer') and self.query_decomposer:
            # Use LLM-enhanced decomposer results directly
            decomp_result = {
                'processing_method': 'decomposition',
                'decomposition': {
                    'sub_questions': decomp_analysis.get('sub_questions', []),
                    'synthesis_instructions': decomp_analysis.get('synthesis_instructions', 'Kombiner sub-svarene struktureret')
                }
            }
            
            if self.verbose:
                print(f"   Using LLM-enhanced decomposer results")
                
        elif hasattr(self, 'decomposition_integration') and self.decomposition_integration:
            # Use rule-based decomposition integration
            decomp_result = self.decomposition_integration.process_question(question)
            
            if self.verbose:
                print(f"   Using rule-based decomposition integration")
        else:
            # Fallback: create minimal decomposition structure
            if self.verbose:
                print(f"   ⚠️ No decomposition system available, creating fallback structure")
            
            decomp_result = {
                'processing_method': 'decomposition',
                'decomposition': {
                    'sub_questions': decomp_analysis.get('sub_questions', [question]),
                    'synthesis_instructions': 'Kombiner sub-svarene til sammenhængende svar'
                }
            }
        
        # If we have real decomposition results, use them
        if decomp_result['processing_method'] == 'decomposition':
            sub_questions = decomp_result['decomposition']['sub_questions']
            sub_results = []
            
            if self.verbose:
                print(f"\n📝 Processing {len(sub_questions)} sub-questions with multihop RAG...")
            
            # Process each sub-question using our existing multihop system
            for i, sq in enumerate(sub_questions, 1):
                if self.verbose:
                    print(f"   Processing {i}/{len(sub_questions)}: {sq[:50]}...")
                
                try:
                    # 🚨 NEW FIX: Allow Query Analysis for sub-questions but prevent NEW decomposition
                    # The problem was _recursion_depth=1 skipped Query Analysis → no optimized search queries
                    sub_start_time = time.time()
                    
                    # 🎯 ALLOW QUERY ANALYSIS and MULTIHOP but DISABLE DECOMPOSITION AND CLARIFICATION for sub-questions
                    original_decomp = self.config.enable_query_decomposition
                    original_auto_decomp = self.config.auto_decompose_complex_queries
                    original_clarification = self.config.enable_interactive_clarification
                    
                    try:
                        # Only disable decomposition AND clarification - keep Query Analysis and multihop for better sub-question answers
                        self.config.enable_query_decomposition = False
                        self.config.auto_decompose_complex_queries = False
                        self.config.enable_interactive_clarification = False  # 🐛 FIX: Disable clarification for sub-questions
                        
                        # 🚨 NEW: Set flag to disable document analysis for sub-questions
                        self._processing_subquestion = True
                        
                        # Process sub-question with Query Analysis enabled (recursion_depth=0)
                        # This allows Query Analysis to generate optimized search queries
                        sub_result = self.ask(sq, _recursion_depth=0)
                        
                    finally:
                        # Always restore original settings
                        self.config.enable_query_decomposition = original_decomp
                        self.config.auto_decompose_complex_queries = original_auto_decomp
                        self.config.enable_interactive_clarification = original_clarification  # 🐛 FIX: Restore clarification setting
                        
                        # 🚨 NEW: Clear sub-question flag
                        self._processing_subquestion = False
                    
                    sub_processing_time = time.time() - sub_start_time
                    
                    if self.verbose:
                        print(f"   ✅ Sub-question {i} processed in {sub_processing_time:.2f}s using MULTIHOP (no further decomposition)")
                    
                    # 🎯 Track sub-question details
                    if self.tracking_enabled and hasattr(self, 'tracker') and self.tracker.current_session:
                        try:
                            # Extract actual search queries used by Query Analysis (not just sub-question)
                            # This will show the optimized search terms that were actually used
                            if 'query_analysis' in sub_result and 'search_queries' in sub_result['query_analysis']:
                                search_query = sub_result['query_analysis']['search_queries'][0] if sub_result['query_analysis']['search_queries'] else sq
                            else:
                                # Fallback to sub-question if no query analysis available
                                search_query = sq
                            
                            # Extract chunks from sub_result sources
                            chunks = sub_result.get('sources', [])
                            chunks_found = len(chunks)
                            
                            # Build top chunks for tracking
                            top_chunks = []
                            for chunk in chunks[:3]:  # Top 3 chunks
                                if isinstance(chunk, dict):
                                    top_chunks.append({
                                        'content': chunk.get('text', chunk.get('content', 'No content'))[:200],
                                        'score': chunk.get('relevance', chunk.get('score', 0.0)),
                                        'metadata': chunk.get('metadata', {})
                                    })
                                else:
                                    top_chunks.append({
                                        'content': str(chunk)[:200],
                                        'score': 0.0,
                                        'metadata': {}
                                    })
                            
                            # Classify question type and complexity
                            question_type = "analysis"  # Default, could be more sophisticated
                            if any(word in sq.lower() for word in ['hvad er', 'definer']):
                                question_type = "definition"
                            elif any(word in sq.lower() for word in ['sammenhæng', 'relation']):
                                question_type = "relationship"
                            elif any(word in sq.lower() for word in ['hvordan', 'procedure']):
                                question_type = "procedure"
                            
                            complexity = "medium"  # Default for decomposed questions
                            if len(sq.split()) <= 5:
                                complexity = "simple"
                            elif len(sq.split()) > 10:
                                complexity = "complex"
                            
                            # Add sub-question to tracker
                            self.tracker.add_sub_question(
                                sub_question=sq,
                                question_type=question_type,
                                complexity=complexity,
                                search_query=search_query,
                                search_type="direct",  # Changed from "multihop" to "direct"
                                chunks_found=chunks_found,
                                top_chunks=top_chunks,
                                answer=sub_result.get('answer', ''),
                                processing_time=sub_processing_time
                            )
                            
                        except Exception as e:
                            if self.verbose:
                                print(f"   ⚠️ Sub-question tracking failed: {e}")
                    
                    sub_results.append({
                        'question': sq,
                        'answer': sub_result.get('answer', ''),
                        'sources': sub_result.get('sources', []),
                        'confidence': sub_result.get('confidence', 0.0),
                        'success': True
                    })
                    
                except Exception as e:
                    if self.verbose:
                        print(f"   ⚠️ Error processing sub-question {i}: {e}")
                    sub_results.append({
                        'question': sq,
                        'answer': f"Error processing sub-question: {str(e)}",
                        'success': False
                    })
            
            # Synthesize final answer using our multihop system
            if self.verbose:
                print(f"\n🔄 Synthesizing final answer from {len(sub_results)} sub-results...")
            
            synthesis_prompt = f"""
            Du er en højt specialiseret ekspert i dansk skatteret.
            
            Baseret på svarene fra disse delspørgsmål, giv et komplet og struktureret svar til hovedspørgsmålet.
            
            HOVEDSPØRGSMÅL: {question}
            
            DELSPØRGSMÅL OG SVAR:
            {chr(10).join([f'Q: {sr["question"]}{chr(10)}A: {sr["answer"]}{chr(10)}' for sr in sub_results if sr["success"]])}
            
            Lav en struktureret syntese med klare hovedpunkter, konklusioner og faktiske kildehenvisninger.
            """
            
            try:
                # 🚨 CRITICAL FIX: Use direct LLM to prevent decomposition loops
                # This ensures synthesis NEVER triggers decomposition again
                messages = [HumanMessage(content=synthesis_prompt)]
                synthesis_response = self.llm.invoke(messages)
                
                # Track synthesis token usage
                track_completion_global(
                    process_name="multihop_rag",
                    messages=[{"role": "user", "content": synthesis_prompt}],
                    response=synthesis_response,
                    model=self.config.model,
                    metadata={
                        "step": "decomposition_synthesis",
                        "sub_questions_count": len(sub_questions),
                        "loop_prevention": "direct_llm_synthesis"
                    }
                )
                
                final_answer = synthesis_response.content
                
                if self.verbose:
                    print(f"   ✅ Synthesis completed successfully using direct LLM")
                
            except Exception as e:
                if self.verbose:
                    print(f"   ⚠️ Synthesis error: {e}")
                final_answer = f"Synthesis error: {str(e)}. Sub-questions processed but final synthesis failed."
            
            # Collect all sources from sub-results
            all_sources = []
            for sr in sub_results:
                if sr['success'] and 'sources' in sr:
                    all_sources.extend(sr['sources'])
            
            # Calculate overall confidence
            successful_results = [sr for sr in sub_results if sr['success']]
            if successful_results:
                avg_confidence = sum(sr.get('confidence', 0.0) for sr in successful_results) / len(successful_results)
            else:
                avg_confidence = 0.0
            
            # Build final response
            response_time = time.time() - start_time
            
            # 🐛 FIX: ADD MISSING TRACKING COMPLETION FOR DECOMPOSITION SYNTHESIS
            # Complete Query Tracking (copied from main ask() method)
            if self.tracking_enabled and hasattr(self, 'tracker') and self.tracker.current_session:
                try:
                    # Set final answer and total processing time 
                    total_time = time.time() - start_time
                    self.tracker.set_final_answer(final_answer, total_time)
                    
                    # Complete the tracking session
                    self.tracker.complete_session()
                    
                    if self.verbose:
                        print(f"   ✅ Decomposition tracking completed successfully")
                        
                except Exception as e:
                    if self.verbose:
                        print(f"⚠️ Decomposition tracking completion failed: {e}")
            
            return {
                'answer': final_answer,
                'sources': all_sources,
                'confidence': avg_confidence,
                'response_time': response_time,
                'processing_method': 'advanced_decomposition',
                'multihop_enabled': True,
                'decomposition_results': {
                    'sub_questions': sub_questions,
                    'sub_results': sub_results,
                    'synthesis_used': True,
                    'successful_sub_questions': len(successful_results)
                },
                'document_count': len(all_sources),
                'hops_performed': len(sub_questions),
                'multihop_used': True,
                'model_used': self.config.model
            }
        
        else:
            # Fallback to standard processing if decomposition failed
            if self.verbose:
                print("   ⚠️ Decomposition failed, falling back to standard processing")
            
            if self.config.enable_multihop:
                return self._multihop_reasoning(question, start_time)
            else:
                return self._single_hop_answer(question, start_time)
    
    def _track_performance(self, result: Dict, complexity: str, used_decomposition: bool):
        """
        Track performance metrics for monitoring
        
        Args:
            result: Query result with metadata
            complexity: Question complexity level
            used_decomposition: Whether decomposition was used
        """
        if not self.monitoring_enabled:
            return
        
        self.performance_stats['total_queries'] += 1
        
        if used_decomposition:
            self.performance_stats['decomposition_used'] += 1
        else:
            self.performance_stats['direct_queries'] += 1
        
        # Track complexity distribution
        if complexity in self.performance_stats['complexity_distribution']:
            self.performance_stats['complexity_distribution'][complexity] += 1
        
        # Track response time
        response_time = result.get('response_time', 0)
        self.performance_stats['response_times'].append(response_time)
        
        # Update average
        if self.performance_stats['response_times']:
            self.performance_stats['avg_response_time'] = sum(self.performance_stats['response_times']) / len(self.performance_stats['response_times'])
    
    def get_performance_report(self) -> str:
        """
        Get comprehensive performance report
        
        Returns:
            Formatted performance report string
        """
        if not self.monitoring_enabled:
            return "Performance monitoring ikke enabled"
        
        stats = self.performance_stats
        
        if stats['total_queries'] == 0:
            return "Ingen queries processed endnu"
        
        decomp_rate = (stats['decomposition_used'] / stats['total_queries']) * 100
        
        return f"""
🎯 ADVANCED RAG PERFORMANCE REPORT
================================
Total Queries: {stats['total_queries']}
Decomposition Rate: {decomp_rate:.1f}%
Average Response Time: {stats['avg_response_time']:.2f}s

Complexity Distribution:
  Simple: {stats['complexity_distribution']['simple']}
  Medium: {stats['complexity_distribution']['medium']}
  Complex: {stats['complexity_distribution']['complex']}

Processing Methods:
  Decomposition: {stats['decomposition_used']}
  Direct/Multihop: {stats['direct_queries']}

Response Times:
  Fastest: {min(stats['response_times']) if stats['response_times'] else 'N/A':.2f}s
  Slowest: {max(stats['response_times']) if stats['response_times'] else 'N/A':.2f}s
        """
    
    def enable_visualization(self):
        """Enable visualization for next query (if available)"""
        if VISUALIZATION_AVAILABLE and hasattr(self, 'viz_rag'):
            self.config.enable_visualization = True
            if self.verbose:
                print("✅ Visualization enabled for next query")
        else:
            if self.verbose:
                print("⚠️ Visualization not available")
    
    def disable_visualization(self):
        """Disable visualization"""
        self.config.enable_visualization = False
        if self.verbose:
            print("📊 Visualization disabled")
    
    def get_advanced_system_status(self) -> Dict:
        """Get comprehensive system status including all advanced features"""
        
        return {
            "system_info": {
                "rag_type": "MultihopJuridiskRAG",
                "version": "2.0",
                "model": self.config.model,
                "multihop_enabled": self.config.enable_multihop,
                "max_hops": self.config.max_hops
            },
            "decomposition": {
                "enabled": self.decomposition_enabled,
                "auto_decompose": self.config.auto_decompose_complex_queries,
                "threshold": self.config.decomposition_complexity_threshold,
                "integration_status": "active" if self.decomposition_integration else "inactive"
            },
            "visualization": {
                "enabled": self.visualization_enabled,
                "tracing_level": self.config.visualization_tracing_level,
                "export_enabled": self.config.export_visualization_traces
            },
            "clarification": {
                "enabled": self.clarification_enabled,
                "config_enabled": self.config.enable_interactive_clarification,
                "gap_threshold": self.config.clarification_gap_threshold,
                "max_questions": self.config.max_clarifying_questions
            },
            "monitoring": {
                "enabled": self.monitoring_enabled,
                "track_decomposition": self.config.track_decomposition_usage,
                "performance_stats": len(self.performance_stats) if hasattr(self, 'performance_stats') else 0
            },
            "connections": {
                "weaviate": "connected" if self.search_engine else "disconnected",
                "llm": "connected" if self.llm else "disconnected"
            }
        }

    def _process_direct_only(self, question: str) -> str:
        """
        Process question directly without any decomposition - RECURSION SAFE
        """
        try:
            # Force direct processing by skipping decomposition
            start_time = time.time()
            
            # Use the single hop answer method which is safe
            result = self._single_hop_answer(question, start_time)
            
            # Extract the answer string from the result
            if isinstance(result, dict):
                return result.get('answer', 'Ingen svar genereret.')
            return str(result)
            
        except Exception as e:
            return f"Fejl ved direkte behandling: {str(e)}"
    
    # 🤝 INTERACTIVE CLARIFICATION METHODS
    
    def ask_with_clarification(self, question: str, interactive: bool = True) -> Dict:
        """
        Ask method with interactive clarification support
        
        Args:
            question: User's question
            interactive: Enable interactive clarification dialog
            
        Returns:
            Enhanced result with clarification metadata
        """
        if not self.clarification_enabled or not interactive:
            return self.ask(question)
        
        if self.verbose:
            print("🤝 Using interactive clarification mode...")
        
        # Step 1: Get initial RAG result
        initial_result = self.ask(question)
        
        # Step 2: Check for information gaps
        has_gaps, gaps = self._detect_information_gaps(
            question, 
            initial_result.get('sources', []),
            initial_result.get('answer', '')
        )
        
        if not has_gaps:
            if self.verbose:
                print("✅ No clarification needed - providing complete answer")
            return initial_result
        
        # Step 3: Generate clarifying questions
        clarification_questions = self._generate_clarifying_questions(question, gaps)
        
        if not clarification_questions:
            if self.verbose:
                print("⚠️ Could not generate clarifying questions")
            return initial_result
        
        # Step 4: Return result with clarification prompts
        return {
            **initial_result,
            'requires_clarification': True,
            'clarification_questions': clarification_questions,
            'clarification_session_id': None,  # Set when session created
            'preliminary_answer': initial_result.get('answer', ''),
            'information_gaps': [gap.__dict__ for gap in gaps]
        }
    
    def create_clarification_session(self, question: str, clarification_result: Dict) -> str:
        """
        Create clarification session from ask_with_clarification result
        
        Args:
            question: Original question
            clarification_result: Result from ask_with_clarification
            
        Returns:
            Session ID
        """
        if not self.clarification_enabled:
            raise ValueError("Interactive clarification not enabled")
        
        if not clarification_result.get('requires_clarification'):
            raise ValueError("Result does not require clarification")
        
        # Recreate InformationGap objects from dict data
        gaps = []
        for gap_data in clarification_result.get('information_gaps', []):
            gap = InformationGap(
                gap_type=InformationGapType(gap_data['gap_type']),
                description=gap_data['description'],
                priority=gap_data['priority'],
                clarifying_question=gap_data.get('clarifying_question', ''),
                legal_relevance=gap_data['legal_relevance'],
                example_answers=gap_data.get('example_answers', [])
            )
            gaps.append(gap)
        
        session_id = self.clarification_engine.create_clarification_session(question, gaps)
        
        if self.verbose:
            print(f"✅ Created clarification session: {session_id}")
        
        return session_id
    
    def answer_clarification_question(self, session_id: str, question_index: int, user_response: str) -> bool:
        """
        Provide answer to a clarifying question
        
        Args:
            session_id: Active clarification session
            question_index: Index of question being answered
            user_response: User's response
            
        Returns:
            Success status
        """
        if not self.clarification_enabled:
            return False
        
        success = self.clarification_engine.collect_user_response(
            session_id, question_index, user_response
        )
        
        if self.verbose and success:
            print(f"✅ Collected response for question {question_index + 1}")
        
        return success
    
    def finalize_clarification(self, session_id: str) -> Dict:
        """
        Finalize clarification and get enhanced answer
        
        Args:
            session_id: Active clarification session
            
        Returns:
            Enhanced RAG result with user context
        """
        if not self.clarification_enabled:
            raise ValueError("Interactive clarification not enabled")
        
        # Get session info
        session_status = self.clarification_engine.get_session_status(session_id)
        if not session_status:
            raise ValueError(f"Session {session_id} not found")
        
        # Enhance context with user responses
        enhanced_context = self.clarification_engine.enhance_context_with_responses(session_id)
        
        if not enhanced_context:
            if self.verbose:
                print("⚠️ Could not enhance context, using original question")
            return self.ask(session_status['original_question'])
        
        # Create enhanced question with context
        original_question = session_status['original_question']
        enhanced_question = f"{original_question}\n\nYderligere kontekst: {enhanced_context}"
        
        if self.verbose:
            print("🔄 Re-processing with enhanced context...")
        
        # Process with enhanced context
        enhanced_result = self.ask(enhanced_question)
        
        # Add clarification metadata
        enhanced_result['clarification_metadata'] = {
            'session_id': session_id,
            'questions_answered': session_status['answered_gaps'],
            'completion_rate': session_status['completion_rate'],
            'enhanced_context_used': True,
            'original_question': original_question
        }
        
        return enhanced_result
    
    def get_clarification_status(self, session_id: str) -> Optional[Dict]:
        """Get status of clarification session"""
        if not self.clarification_enabled:
            return None
        
        return self.clarification_engine.get_session_status(session_id)
    
    def _detect_information_gaps(self, 
                                question: str, 
                                rag_sources: List[Dict], 
                                preliminary_answer: str) -> Tuple[bool, List[InformationGap]]:
        """
        Detect information gaps in RAG result
        
        Args:
            question: Original question
            rag_sources: Sources found by RAG
            preliminary_answer: Initial answer from RAG
            
        Returns:
            (has_gaps, list_of_gaps)
        """
        if not self.clarification_enabled:
            return False, []
        
        return self.clarification_engine.detect_information_gaps(
            question, rag_sources, preliminary_answer
        )
    
    def _generate_clarifying_questions(self, 
                                     question: str, 
                                     gaps: List[InformationGap]) -> List[Dict]:
        """
        Generate clarifying questions for gaps
        
        Args:
            question: Original question
            gaps: Identified information gaps
            
        Returns:
            List of clarifying questions
        """
        if not self.clarification_enabled:
            return []
        
        # Generate questions
        enhanced_gaps = self.clarification_engine.generate_clarifying_questions(question, gaps)
        
        # Convert to user-friendly format
        questions = []
        for i, gap in enumerate(enhanced_gaps):
            questions.append({
                'index': i,
                'question': gap.clarifying_question,
                'type': gap.gap_type.value,
                'priority': gap.priority,
                'examples': gap.example_answers,
                'legal_context': gap.legal_relevance
            })
        
        return questions[:self.config.max_clarifying_questions]

    def _generate_quick_answer(self, question: str, docs: List[Document]) -> str:
        """Generate quick preliminary answer for gap detection"""
        try:
            docs_text = self._format_documents_for_prompt(docs[:2])  # Only first 2 docs for speed
            
            quick_prompt = f"""
            Du er ekspert i dansk skatteret. Giv et kort foreløbigt svar baseret på disse dokumenter.
            
            SPØRGSMÅL: {question}
            
            DOKUMENTER:
            {docs_text}
            
            Giv et kort juridisk svar (max 3 sætninger):
            """
            
            messages = [HumanMessage(content=quick_prompt)]
            # 🚨 CLAUDE ANALYSIS DISABLED: Simplified rule-based analysis to prevent hanging
            if self.verbose:
                print("⚡ Using simplified query analysis (Claude disabled for stability)")
            
            # Simple rule-based analysis
            question_lower = question.lower()
            complexity = "medium"
            if any(word in question_lower for word in ['sammenhæng', 'konsekvens', 'påvirker', 'forskellen']):
                complexity = "complex"
            
            # Return simplified result without Claude
            return {
                "complexity": complexity,
                "laws": ["Ligningsloven"] if 'ligningsloven' in question_lower else [],
                "paragraphs": [],
                "concepts": [word for word in ['bundfradrag', 'udlejning', 'helårsbolig'] if word in question_lower],
                "needs_multihop": True,
                "hop_count": 2,
                "reasoning": f"Simplified analysis: {complexity}",
                "search_queries": [question, f"{question} details"]
            }
            
            # 🚨 COMMENTED OUT CLAUDE ANALYSIS (was causing hangs)
            # response = self.analysis_llm.invoke(messages)
            return response.content
            
        except Exception as e:
            return f"Foreløbigt svar kunne ikke genereres: {str(e)}"
    
    def _format_clarification_questions(self, gaps: List[InformationGap]) -> List[Dict]:
        """Format gaps to clarification questions"""
        questions = []
        for i, gap in enumerate(gaps):
            questions.append({
                'index': i,
                'question': gap.clarifying_question,
                'type': gap.gap_type.value,
                'priority': gap.priority,
                'examples': gap.example_answers,
                'legal_context': gap.legal_relevance
            })
        return questions

def main():
    """Hovedprogram"""
    print("🚀 LANGCHAIN MULTIHOP JURIDISK RAG SYSTEM")
    
    if len(sys.argv) > 1:
        # Kommandolinje brug
        question = ' '.join(sys.argv[1:])
        rag = MultihopJuridiskRAG()
        result = rag.ask(question)
        
        print(f"\n💬 MULTIHOP SVAR:")
        print(result['answer'])
        
        # Safe access to all fields with fallbacks
        document_count = result.get('document_count', 0)
        hops_performed = result.get('hops_performed', 0)
        confidence = result.get('confidence', 0.0)
        
        print(f"\n📊 {document_count} kilder, {hops_performed} hops, confidence: {confidence:.1%}")
        
    else:
        # Interaktiv mode
        rag = MultihopJuridiskRAG()
        rag.interactive_mode()

if __name__ == "__main__":
    main()
