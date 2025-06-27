# 🌳 MULTIHOP RAG MODULE TRÆSTRUKTUR

**Hvad aktiveres når `start_multihop_rag.bat` køres**

```
🚀 start_multihop_rag.bat
├── 📋 Miljø Setup
│   ├── Python version check
│   ├── Dependencies installation (requirements.txt)
│   └── .env file validation (OPENAI_API_KEY)
│
└── 🎯 Hovedprogrammer
    ├── [1] juridisk_rag_langchain.py (HOVED ENTRYPOINT)
    ├── [2] demo_langchain_rag.py  
    ├── [3] langchain_rag_config.py
    └── [4-8] Diverse utilities og tests

═══════════════════════════════════════════════════════════════

## 📊 [1] JURIDISK_RAG_LANGCHAIN.PY - CORE SYSTEM

```
📁 multihop_rag/juridisk_rag_langchain.py
├── 🔌 EXTERNAL LIBRARIES
│   ├── langchain_openai.ChatOpenAI
│   ├── langchain.schema (Document, Messages)
│   ├── langchain.prompts.PromptTemplate
│   ├── openai (via LangChain)
│   ├── dotenv (miljøvariabler)
│   └── standard libs (os, sys, time, json, dataclasses, enum)
│
├── 🏗️ INTERNAL MODULES  
│   ├── search_engine.py ⭐ (CORE SØGEMASKINE)
│   ├── token_tracker.py (LLM usage tracking)
│   ├── output_handler.py (Svar gemning)
│   └── intelligent_query_expansion.py (Query rewriting)
│
├── 🏛️ HOVEDKLASSER
│   ├── SearchStrategy(Enum)
│   │   ├── AUTO, PARAGRAPH_FIRST, SEMANTIC_FIRST
│   │   ├── HYBRID, MULTIHOP
│   │
│   ├── LangChainRAGConfig(@dataclass)
│   │   ├── LLM settings (model, temperature, max_tokens)
│   │   ├── Retrieval settings (docs_per_hop, max_hops)
│   │   ├── Context settings (max_context_length, overlap)
│   │   ├── Multihop settings (enable_multihop, confidence_threshold)
│   │   └── Citation settings (include_citations, format)
│   │
│   ├── WeaviateRetriever
│   │   ├── search_engine: SearchEngine
│   │   ├── get_relevant_documents() -> List[Document]
│   │   └── _build_reference_string()
│   │
│   └── MultihopJuridiskRAG ⭐ (HOVEDKLASSE)
│       ├── __init__()
│       │   ├── Initialize LangChain ChatOpenAI
│       │   ├── Initialize SearchEngine
│       │   ├── Initialize WeaviateRetriever  
│       │   ├── Setup multihop chains
│       │   └── Validate connections
│       │
│       ├── ask() -> Dict ⭐ (HOVEDMETODE)
│       │   ├── _multihop_reasoning() eller _single_hop_answer()
│       │   └── Output via output_handler
│       │
│       ├── 🧠 MULTIHOP REASONING PIPELINE
│       │   ├── _analyze_query() (LLM query analysis)
│       │   ├── _perform_search() (per hop)
│       │   ├── _analyze_documents() (LLM doc analysis)
│       │   └── _generate_multihop_answer() (final LLM)
│       │
│       ├── 🔍 SEARCH & RETRIEVAL
│       │   ├── Via WeaviateRetriever
│       │   └── Via SearchEngine
│       │
│       ├── 📊 TRACKING & METADATA
│       │   ├── Token tracking via token_tracker
│       │   ├── Confidence calculation
│       │   └── Reasoning path logging
│       │
│       └── 💾 OUTPUT & PERSISTENCE
│           ├── Output via output_handler
│           └── Session statistics
```

═══════════════════════════════════════════════════════════════

## 🔍 [2] SEARCH_ENGINE.PY - SØGEMASKINE FUNDAMENT

```
📁 multihop_rag/search_engine.py
├── 🔌 EXTERNAL LIBRARIES
│   ├── weaviate (vector database)
│   ├── openai (embeddings)
│   └── standard libs (re, typing, time)
│
├── 🏛️ HOVEDKLASSE
│   └── SearchEngine ⭐
│       ├── __init__()
│       │   ├── Weaviate client setup
│       │   └── Test connection
│       │
│       ├── search() -> List[Dict] ⭐ (HOVEDMETODE)
│       │   ├── Auto strategy selection
│       │   ├── Paragraph-first search
│       │   ├── Semantic search
│       │   └── Hybrid kombinationer
│       │
│       ├── 🔍 SEARCH STRATEGIES
│       │   ├── paragraph_first_search()
│       │   ├── semantic_search()  
│       │   ├── hybrid_search()
│       │   └── auto_search_strategy()
│       │
│       ├── 📄 PARAGRAPH LOGIC
│       │   ├── extract_paragraph_references()
│       │   ├── expand_to_related_paragraphs()
│       │   └── find_paragraph_documents()
│       │
│       ├── 🧠 SEMANTIC SEARCH
│       │   ├── semantic_search_weaviate()
│       │   └── Fallback text search
│       │
│       └── 🔧 UTILITIES
│           ├── test_connection()
│           ├── get_database_info()
│           └── Various formatters
```

═══════════════════════════════════════════════════════════════

## 📊 [3] TOKEN_TRACKER.PY - OMKOSTNINGS TRACKING

```
📁 multihop_rag/token_tracker.py  
├── 🏛️ HOVEDKLASSER
│   ├── TokenUsage(@dataclass)
│   │   ├── prompt_tokens, completion_tokens, total_tokens
│   │   ├── cost_usd, model, timestamp
│   │   └── metadata
│   │
│   └── TokenTracker ⭐
│       ├── track_completion() (LLM calls)
│       ├── calculate_cost() (GPT-4o pricing)
│       ├── get_session_summary()
│       └── print_detailed_summary()
│
├── 🌍 GLOBAL FUNCTIONS
│   ├── initialize_global_tracker()
│   ├── track_completion_global()
│   ├── print_global_summary()
│   └── get_global_tracker()
│
└── 💰 PRICING MODELS
    ├── GPT-4o-2024-08-06 rates
    ├── GPT-4o-mini rates  
    └── Cost calculation logic
```

═══════════════════════════════════════════════════════════════

## 💾 [4] OUTPUT_HANDLER.PY - SVAR GEMNING

```
📁 multihop_rag/output_handler.py
├── 🏛️ HOVEDKLASSE  
│   └── OutputHandler ⭐
│       ├── save_rag_output() (gemmer svar)
│       ├── generate_filename()
│       ├── format_content_for_file()
│       └── get_latest_output()
│
├── 📁 OUTPUT STRUKTUR
│   └── output_svar/
│       ├── rag_svar_YYYYMMDD_HHMMSS_[model]_[hash].md
│       └── Structured markdown format
│
└── 🌍 GLOBAL FUNCTIONS
    ├── save_rag_output()
    └── get_output_handler()
```

═══════════════════════════════════════════════════════════════

## 🧠 [5] INTELLIGENT_QUERY_EXPANSION.PY

```
📁 multihop_rag/intelligent_query_expansion.py
├── 🏛️ HOVEDKLASSE
│   └── IntelligentQueryExpansion ⭐
│       ├── expand_query_intelligently() -> Dict[str, List[str]]
│       ├── _build_expansion_prompt()
│       ├── _parse_expansion_response()
│       └── get_intelligent_search_terms() -> List[str]
│
├── 📋 EXPANSION KATEGORIER
│   ├── concept_searches (juridiske begreber)
│   ├── consequence_searches (konsekvenser)  
│   ├── comparison_searches (sammenligninger)
│   └── procedure_searches (procedurer)
│
└── 🌍 GLOBAL FUNCTIONS  
    ├── expand_query_intelligently()
    └── get_intelligent_search_terms()
```

═══════════════════════════════════════════════════════════════

## 📋 [6] LANGCHAIN_RAG_CONFIG.PY - KONFIGURATION

```
📁 redskaber/langchain_rag_config.py
├── 🏛️ KONFIGURATION PRESETS
│   ├── get_precise_multihop_config()
│   ├── get_exploratory_multihop_config() 
│   ├── get_fast_multihop_config()
│   ├── get_comprehensive_multihop_config()
│   └── get_single_hop_config()
│
├── 🌍 GLOBAL PRESET MAPPING
│   └── LANGCHAIN_PRESETS: Dict[str, LangChainRAGConfig]
│       ├── "precise" -> Højt fokus, 2 hops, 3 docs/hop
│       ├── "exploratory" -> Bred søgning, 3 hops, 5 docs/hop
│       ├── "fast" -> Hurtig, 2 hops, 3 docs/hop, AUTO strategy
│       ├── "comprehensive" -> Dyb analyse, 3 hops, 7 docs/hop
│       └── "single_hop" -> Ingen multihop, 1 hop, 5 docs
│
├── 🏗️ BUILDER PATTERN
│   └── LangChainConfigBuilder
│       ├── with_model(), with_temperature()
│       ├── with_multihop_settings()
│       ├── with_search_strategy()
│       └── build() -> LangChainRAGConfig
│
└── 📊 UTILITIES
    ├── get_langchain_config(preset: str)
    ├── print_langchain_config_comparison()
    └── demonstrate_configurations()
```

═══════════════════════════════════════════════════════════════

## 🎯 [7] DEMO_LANGCHAIN_RAG.PY - DEMONSTRATIONS

```
📁 redskaber/demo_langchain_rag.py  
├── 🎭 DEMO FUNKTIONER
│   ├── demo_simple_question() (single-hop)
│   ├── demo_comparison_question() (multihop)
│   ├── demo_conceptual_question() (dyb multihop)
│   ├── demo_configuration_comparison()
│   └── demo_custom_configuration()
│
├── 📊 TEST SPØRGSMÅL
│   ├── "Hvad siger kildeskattelovens § 2?"
│   ├── "Forskellen mellem KSL § 2 og LL § 7?"
│   ├── "Sammenhængen mellem skattepligt og fradrag"
│   └── "Kildeskattelovens § 33A betydning"
│
└── 🔗 DEPENDENCIES
    ├── juridisk_rag_langchain.MultihopJuridiskRAG
    ├── langchain_rag_config.get_langchain_config
    └── langchain_rag_config.LangChainConfigBuilder
```

═══════════════════════════════════════════════════════════════

## 🔗 AFHÆNGIGHEDSKÆDE OVERSIGT

```
🎯 USER INTERACTION (bat script)
    ↓
📋 juridisk_rag_langchain.py (CONTROLLER)
    ├→ search_engine.py (SØGNING)
    │   └→ Weaviate Database
    │
    ├→ token_tracker.py (OMKOSTNINGER)  
    ├→ output_handler.py (GEMNING)
    ├→ intelligent_query_expansion.py (QUERY REWRITING)
    │
    └→ LangChain + OpenAI
        ├→ ChatOpenAI (GPT-4o-2024-08-06)
        ├→ Document processing
        └→ Prompt templating

KONFIGURATION LAYER:
    langchain_rag_config.py ←→ juridisk_rag_langchain.py

DEMONSTRATION LAYER:  
    demo_langchain_rag.py → juridisk_rag_langchain.py + langchain_rag_config.py
```

═══════════════════════════════════════════════════════════════

## 📊 RUNTIME FLOW WHEN ACTIVATED

```
1. 🚀 start_multihop_rag.bat
   ├─ Check Python & dependencies  
   ├─ Validate .env (OPENAI_API_KEY)
   └─ Present menu

2. 👤 User selects option [1-8]
   ├─ [1] Interactive → juridisk_rag_langchain.py  
   ├─ [2] Demo → demo_langchain_rag.py
   ├─ [3] Config → langchain_rag_config.py
   └─ [4-8] Various utilities

3. 🧠 juridisk_rag_langchain.py FLOW:
   ├─ Load config (langchain_rag_config)
   ├─ Initialize SearchEngine (search_engine.py)
   ├─ Initialize TokenTracker (token_tracker.py)  
   ├─ Initialize OutputHandler (output_handler.py)
   ├─ Setup LangChain ChatOpenAI
   └─ Enter interactive_mode() eller demo

4. 💬 Per question FLOW:
   ├─ ask() method
   ├─ Query expansion (intelligent_query_expansion.py)
   ├─ Multihop reasoning:
   │   ├─ _analyze_query() (LLM call #1)
   │   ├─ _perform_search() per hop (search_engine.py → Weaviate)
   │   ├─ _analyze_documents() per hop (LLM call #2-4)  
   │   └─ _generate_multihop_answer() (LLM call #5)
   ├─ Track tokens (token_tracker.py)
   └─ Save output (output_handler.py)
```

═══════════════════════════════════════════════════════════════

## 🎯 KEY TAKEAWAYS

### **Core Dependencies:**
- **LangChain** (framework)
- **OpenAI GPT-4o-2024-08-06** (LLM)  
- **Weaviate** (vector database)
- **Custom SearchEngine** (hybrid søgning)

### **Architecture Pattern:**
- **Controller**: juridisk_rag_langchain.py
- **Service Layer**: search_engine.py, token_tracker.py, output_handler.py
- **Configuration**: langchain_rag_config.py
- **Demonstration**: demo_langchain_rag.py

### **Data Flow:**
- **Input**: User question via interactive mode
- **Processing**: Multihop LLM reasoning + document retrieval  
- **Output**: Structured legal answer + metadata + cost tracking

### **Modularity:**
- Hver komponent kan bruges selvstændigt
- Konfiguration er centraliseret og udskiftelig
- Clear separation of concerns
- Professional LangChain integration 