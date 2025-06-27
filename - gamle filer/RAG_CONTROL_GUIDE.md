# 🎛️ RAG SYSTEM KONTROL GUIDE
## Komplet Redegørelse for LLM Indstillinger og Processer

Dette dokument giver dig **fuld kontrol** over hvordan RAG systemet opfører sig, inklusive alle prompts, indstillinger og processer hvor du kan påvirke LLM'ens reaktioner.

**🎯 OPDATERET:** December 2025 - Reflekterer seneste systemrettelser og optimering

---

## 📋 INDHOLDSFORTEGNELSE

1. [System Oversigt](#system-oversigt)
2. [LLM Konfiguration](#llm-konfiguration)
3. [Prompt Kontrol](#prompt-kontrol)
4. [Søgestrategier](#søgestrategier)
5. [Multihop RAG Kontrol](#multihop-rag-kontrol)
6. [Output og Logging](#output-og-logging)
7. [Avancerede Indstillinger](#avancerede-indstillinger)
8. [Praktiske Eksempler](#praktiske-eksempler)
9. [Fejlfinding](#fejlfinding)

---

## 🔧 SYSTEM OVERSIGT

### Aktuel Arkitektur
```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   BRUGER INPUT  │ -> │  SEARCH ENGINE  │ -> │   LLM SYSTEM    │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                              │                        │
                              v                        v
                       ┌─────────────────┐    ┌─────────────────┐
                       │  WEAVIATE DB    │    │   OUTPUT FILES  │
                       └─────────────────┘    └─────────────────┘
                                                       │
                                                       v
                                               ┌─────────────────┐
                                               │ JAILA/output_svar │
                                               └─────────────────┘
```

### Nuværende System
**Lokation:** `C:\Skatdata\Weaviate\JAILA\`

**Core Files:**
- ✅ `juridisk_rag_langchain.py` - Hovedsystem (70KB) 
- ✅ `search_engine.py` - Weaviate integration (49KB)
- ✅ `simple_query_decomposition.py` - Query decomposition (23KB)
- ✅ `query_decomposition_tracker.py` - Tracking system (20KB)
- ✅ `token_tracker.py` - Cost monitoring (18KB)
- ✅ `output_handler.py` - Output management (8.9KB)
- ✅ `start_jaila.bat` - Start script (6.5KB)

**Output Lokation:**
- 📁 `JAILA/output_svar/` - Alle svar og tracking filer

---

## ⚙️ LLM KONFIGURATION

### 🎯 Model Konfiguration

#### Hovedsystem
**Fil:** `JAILA/juridisk_rag_langchain.py` (Linje ~77-100)
```python
@dataclass
class LangChainRAGConfig:
    # LLM settings - GPT-4o-2024-08-06 
    model: str = "gpt-4o-2024-08-06"       # 🔧 PÅVIRK HER
    temperature: float = 0.1                # 🔧 PÅVIRK HER  
    max_tokens: int = 2000                  # 🔧 PÅVIRK HER
    
    # Retrieval settings
    max_documents_per_hop: int = 5          # 🔧 PÅVIRK HER
    max_hops: int = 3                       # 🔧 PÅVIRK HER
    search_strategy: SearchStrategy = SearchStrategy.MULTIHOP
    
    # Advanced features (NYE FUNKTIONER)
    enable_query_decomposition: bool = True          # 🔧 SUB-SPØRGSMÅL
    auto_decompose_complex_queries: bool = True      # 🔧 AUTOMATISK OPDELING
    enable_performance_monitoring: bool = True       # 🔧 PERFORMANCE TRACKING
    enable_tracking: bool = True                     # 🔧 QUERY TRACKING
```

**Tilgængelige Modeller:**
- `gpt-4o-2024-08-06` - **Anbefalet** (nyeste GPT-4o)
- `gpt-4-turbo` - Hurtigere GPT-4
- `gpt-4` - Standard GPT-4
- `gpt-3.5-turbo` - Hurtigere og billigere

### 🌡️ Temperature Kontrol

| Temperature | Adfærd | Brug Case | Anbefaling |
|-------------|--------|-----------|------------|
| `0.0 - 0.2` | Meget konsistent, faktuel | Juridiske præcise svar | ✅ **Standard** |
| `0.3 - 0.5` | Balanceret kreativitet | Generelle forklaringer | ⚠️ Forsigtig |
| `0.6 - 0.8` | Kreativ, varierende | Brainstorming | ❌ Ikke anbefalet |
| `0.9 - 1.0` | Meget kreativ, uforudsigelig | Eksperimentel | ❌ Ikke anbefalet |

**Aktuel Standard:** `0.1` (Optimeret til juridiske spørgsmål)

---

## 📝 PROMPT KONTROL

### 🎯 System Prompts

#### Query Analysis Template
**Fil:** `juridisk_rag_langchain.py` - Linje ~340-380
```python
self.query_analysis_template = """
Analyser dette juridiske spørgsmål og bestem optimal søgestrategi.

🔧 TILPAS HER:
- Kompleksitetsniveau vurdering
- Søgestrategi forslag
- Multihop behov analyse

SPØRGSMÅL: {question}

Returnér JSON med:
{{
    "needs_multihop": boolean,
    "complexity": "simple/medium/complex", 
    "search_queries": [liste af søgetermer],
    "reasoning": "forklaring af strategi"
}}
"""
```

#### Document Analysis Template  
**Fil:** `juridisk_rag_langchain.py` - Linje ~400-440
```python
self.doc_analysis_template = """
Analyser om disse dokumenter giver tilstrækkelig information.

🔧 TILPAS HER:
- Kriterier for tilstrækkelig information
- Follow-up spørgsmål generering
- Stop betingelser

SPØRGSMÅL: {question}
DOKUMENTER: {documents}

Returnér JSON med:
{{
    "needs_more_search": boolean,
    "next_queries": [eventuelle follow-up søgninger],
    "confidence": 0.0-1.0
}}
"""
```

#### Final Answer Template (Multihop)
**Fil:** `juridisk_rag_langchain.py` - Linje ~460-500
```python
self.answer_template = """
Du er en højt specialiseret ekspert i dansk skatteret.

Baseret på dokumenterne fra flere søgninger, giv et komplet svar på spørgsmålet.

🔧 TILPAS HER:
- Svar struktur og format
- Kildekrav og citations
- Detaljeniveau og dybde
- Juridisk terminologi

SPØRGSMÅL: {question}

DOKUMENTER:
{documents}

KRAV TIL SVAR:
1. Præcist og velfunderet svar
2. Specifikke kildehenvisninger (§, stk, nr)
3. Struktureret og logisk opbygning
4. Undgå spekulation uden juridisk grundlag
5. Anvend korrekt juridisk terminologi
"""
```

#### Single Hop Answer Prompt (NYE FUNKTION)
**Fil:** `juridisk_rag_langchain.py` - Linje ~891
```python
simple_prompt = f"""
Du er ekspert i dansk skatteret. Besvar følgende spørgsmål baseret på dokumenterne.

🔧 TILPAS HER:
- Kortere svar format
- Direkte citation krav
- Simpel struktur

VIGTIGE CITATIONSINSTRUKSER:
- CITER FAKTISKE KILDER: Brug faktiske kildehenvisninger (f.eks. "KSL § 2, stk. 1") 
- IKKE generiske henvisninger som "dokument 1"
- Brug formatet: "Ifølge [faktisk kildehenvisning]..."

SPØRGSMÅL: {question}
DOKUMENTER: {docs_text}

SVAR MED FAKTISKE KILDEHENVISNINGER:
"""
```

#### Decomposition Synthesis Prompt (NYE FUNKTION)
**Fil:** `juridisk_rag_langchain.py` - Linje ~1330
```python
synthesis_prompt = f"""
Du er en højt specialiseret ekspert i dansk skatteret.

🔧 TILPAS HER:
- Synthesis strategi og struktur
- Sub-svar kombination metode
- Hovedspørgsmål fokus

Baseret på svarene fra disse delspørgsmål, giv et komplet og struktureret svar til hovedspørgsmålet.

HOVEDSPØRGSMÅL: {question}

DELSPØRGSMÅL OG SVAR:
{sub_results_formatted}

Lav en struktureret syntese med klare hovedpunkter, konklusioner og faktiske kildehenvisninger.
"""
```

#### Safe Synthesis Prompt (Query Decomposition)
**Fil:** `simple_query_decomposition.py` - Linje ~461
```python
synthesis_prompt = f"""
Baseret på disse delsvar, synthetiser et samlet svar til: {question}

🔧 TILPAS HER:
- Loop prevention logik
- Safe synthesis approach
- Fallback handling

Delsvar:
{formatted_sub_results}

Synthesis vejledning: {synthesis_instructions}
"""
```

---

## 🔍 SØGESTRATEGIER

### Search Engine Kontrol
**Fil:** `search_engine.py` - Opdateret med nye strategier

#### 🎯 Automatisk Strategi Valg
```python
def _determine_search_strategy(self, query: str) -> str:
    """
    🔧 TILPAS HER - OPDATERET LOGIK:
    - § references → precise_paragraph  
    - Sammenlignende spørgsmål → paragraph_first
    - Konceptuelle spørgsmål → paragraph_first
    - Komplekse spørgsmål → hybrid
    """
    if "§" in query:
        return "precise_paragraph"
    elif any(word in query.lower() for word in ["forskel", "sammenlign", "mellem"]):
        return "paragraph_first"
    elif any(word in query.lower() for word in ["hvad er", "definition", "betyder"]):
        return "semantic_first" 
    else:
        return "paragraph_first"  # Standard
```

#### 🎯 Tilgængelige Strategier (Opdateret)

| Strategi | Beskrivelse | Performance | Brug Case |
|----------|-------------|-------------|-----------|
| `auto` | Automatisk valg | ⚡ Optimal | **Anbefalet standard** |
| `paragraph_first` | Prioriterer paragraffer | 🎯 Præcis | Juridiske spørgsmål |
| `semantic_first` | Prioriterer semantisk | 🧠 Konceptuel | Forklaringer og begreber |
| `precise_paragraph` | Præcis § søgning | 🔍 Specifik | § X, stk Y referencias |
| `hybrid` | Kombination | 🔄 Omfattende | Komplekse spørgsmål |
| `semantic` | Ren semantisk | 💭 Bred | Generelle begreber |
| `keyword` | BM25 tekstsøgning | 📝 Literal | Nøgleord matching |

---

## 🔄 MULTIHOP RAG KONTROL

### 🎯 Konfiguration (Opdateret)
**Fil:** `juridisk_rag_langchain.py`
```python
@dataclass  
class LangChainRAGConfig:
    # Multihop indstillinger
    enable_multihop: bool = True                    # 🔧 MULTIHOP AKTIVERING
    max_hops: int = 3                              # 🔧 MAX HOP ANTAL  
    max_documents_per_hop: int = 5                 # 🔧 DOKUMENTER PR HOP
    hop_confidence_threshold: float = 0.4          # 🔧 STOP THRESHOLD
    
    # Query Decomposition (NYHED)
    enable_query_decomposition: bool = True         # 🔧 SUB-SPØRGSMÅL
    auto_decompose_complex_queries: bool = True     # 🔧 AUTOMATISK OPDELING
    decomposition_complexity_threshold: str = "medium"  # 🔧 KOMPLEKSITETS GRÆNSE
    
    # Performance Monitoring (NYHED)
    enable_performance_monitoring: bool = True      # 🔧 PERFORMANCE TRACKING
    track_decomposition_usage: bool = True         # 🔧 DECOMPOSITION TRACKING
```

### 🎯 Query Decomposition (NYE FUNKTIONER)
**Fil:** `simple_query_decomposition.py`
```python
class SimpleQueryDecomposer:
    def decompose_query(self, question: str) -> Dict:
        """
        🔧 TILPAS HER:
        - Hvilke spørgsmål opdeles
        - Hvor mange sub-spørgsmål genereres
        - Opdeling strategier
        """
        
# Aktuelle opdeling triggere:
COMPLEX_INDICATORS = [
    "forskel mellem", "sammenlign", "forhold mellem",
    "hvordan påvirker", "sammenhæng", "konsekvenser af"
]
```

### 🎯 Loop Prevention (VIGTIG RETTELSE)
```python
# Implementeret loop prevention i decomposition
def _process_with_decomposition(self, question: str) -> Dict:
    """
    🔧 LOOP PREVENTION:
    - Sub-spørgsmål kan IKKE trigger ny decomposition
    - Synthesis prompts bypass decomposition
    - Maksimalt 4 sub-spørgsmål × 3 hops = 12 kontrollerede søgninger
    """
```

---

## 📁 OUTPUT OG LOGGING

### 🎯 Output System (OPDATERET)
**Lokation:** `C:\Skatdata\Weaviate\JAILA\output_svar\`

#### To Filtyper Genereres:

**1. RAG Output Filer** 📄
- **Format:** `YYYYMMDD_HHMMSS_spørgsmål.md`
- **Eksempel:** `20250604_153918_Kort_test_fra_interactive_mode_hvad_er_skattepligt.md`
- **Indhold:** Komplet svar med metadata, kilder, token usage

**2. Query Tracking Filer** 🎯  
- **Format:** `query_SESSIONID_QUERYID_spørgsmål.md`
- **Eksempel:** `query_1749044327_4240_Kort_test_fra_interactive_mode_hvad_er_skattepligt.md`
- **Indhold:** Decomposition detaljer, performance metrics

#### Output Handler Konfiguration
**Fil:** `output_handler.py`
```python
class RAGOutputHandler:
    def __init__(self, output_dir: str = "output_svar"):  # 🔧 OUTPUT MAPPE
        # Bruger absolut sti for at undgå working directory konflikter
        if output_dir == "output_svar":
            script_dir = os.path.dirname(os.path.abspath(__file__))
            self.output_dir = os.path.join(script_dir, "output_svar")
```

### 🎯 Token Tracking (OPDATERET)
**Fil:** `token_tracker.py`
```python
# Global session tracking
def track_completion_global(
    process_name: str,                    # 🔧 PROCESS NAVN
    messages: List[Dict],                 # 🔧 MEDDELELSER
    response: Any,                        # 🔧 RESPONSE
    model: str,                          # 🔧 MODEL
    metadata: Dict = None                # 🔧 CUSTOM METADATA
):
```

**Token Costs (Opdaterede priser):**
- **GPT-4o-2024-08-06:** $0.00250/$0.01000 per 1K tokens (input/output)
- **GPT-4-turbo:** $0.01000/$0.03000 per 1K tokens
- **GPT-3.5-turbo:** $0.00050/$0.00150 per 1K tokens

---

## ⚡ AVANCEREDE INDSTILLINGER

### 🎯 Search Engine (Opdateret)
**Fil:** `search_engine.py`
```python
class SearchEngine:
    def __init__(self, weaviate_url: str = "http://localhost:8080"):
        self.openai_client = OpenAI()
        self.chunk_size = 1000                    # 🔧 CHUNK STØRRELSE
        self.overlap = 200                        # 🔧 OVERLAP
        self.embedding_model = "text-embedding-3-large"  # 🔧 EMBEDDING MODEL
        self.embedding_dimensions = 1024          # 🔧 DIMENSIONER
```

### 🎯 Advanced Features Toggle
```python
# I konfiguration
config = LangChainRAGConfig(
    # Standard features  
    enable_multihop=True,                        # 🔧 MULTIHOP
    enable_query_decomposition=True,             # 🔧 DECOMPOSITION  
    
    # Monitoring features
    enable_performance_monitoring=True,          # 🔧 PERFORMANCE
    enable_tracking=True,                       # 🔧 TRACKING
    
    # Future features
    enable_visualization=False,                  # 🔧 VISUALIZATION (TBD)
    export_visualization_traces=False           # 🔧 EXPORT TRACES (TBD)
)
```

---

## 🛠️ PRAKTISKE EKSEMPLER

### Example 1: Start System via BAT fil
```bash
cd C:\Skatdata\Weaviate\JAILA
start_jaila.bat
# Vælg option 1: Start Juridisk RAG
```

### Example 2: Direkte Python Kommando
```bash
cd C:\Skatdata\Weaviate\JAILA  
python juridisk_rag_langchain.py "Hvad siger KSL § 2 om skattepligt?"
```

### Example 3: Interactive Mode
```bash
cd C:\Skatdata\Weaviate\JAILA
python juridisk_rag_langchain.py
# Indtast spørgsmål i prompten
# Brug /config for at se indstillinger
# Brug /outputs for at se gemte filer
```

### Example 4: Konservativ Juridisk Konfiguration
```python
from juridisk_rag_langchain import MultihopJuridiskRAG, LangChainRAGConfig

# Præcis, faktuel konfiguration  
config = LangChainRAGConfig(
    model="gpt-4o-2024-08-06",
    temperature=0.0,                           # Meget konsistent
    max_tokens=1500,                          # Kortere svar
    enable_query_decomposition=False,         # Ingen sub-spørgsmål  
    max_documents_per_hop=3,                  # Få, relevante dokumenter
    max_hops=1                               # Kun ét hop
)

rag = MultihopJuridiskRAG(config=config)
response = rag.ask("Hvad siger KSL § 2 om skattepligt?")
```

### Example 5: Udforskende Analyse
```python
# Omfattende analyse konfiguration
config = LangChainRAGConfig(
    model="gpt-4o-2024-08-06", 
    temperature=0.2,                          # Lidt kreativitet
    max_tokens=2500,                         # Længere svar
    enable_query_decomposition=True,         # Sub-spørgsmål aktiveret
    auto_decompose_complex_queries=True,     # Automatisk opdeling
    max_hops=3,                             # Op til 3 hop
    max_documents_per_hop=7                 # Mere information pr hop
)

rag = MultihopJuridiskRAG(config=config)
response = rag.ask("Hvad er forskellen mellem maskeret udbytte og løn, og hvordan beskattes de?")
```

### Example 6: Performance Optimeret
```python
# Hurtig konfiguration til testing
config = LangChainRAGConfig(
    model="gpt-3.5-turbo",                   # Hurtigere model
    temperature=0.1,
    max_tokens=1000,                         # Kortere svar
    enable_query_decomposition=False,        # Ingen decomposition
    enable_multihop=False,                   # Ingen multihop
    max_documents_per_hop=3                  # Færre dokumenter
)
```

---

## 🚨 FEJLFINDING

### Almindelige Problemer og Løsninger (Opdateret)

#### 1. KeyError: 'hops_performed' ✅ LØST
**Status:** Rettet i alle return statements
```python
# Safe access implementeret
result.get('hops_performed', 0)  
result.get('model_used', self.config.model)
```

#### 2. Logfiler Oprettes Ikke ✅ LØST  
**Status:** Output system rettet til korrekte paths
```python
# Korrekt sti nu
output_dir = "C:\Skatdata\Weaviate\JAILA\output_svar\"
```

#### 3. Cirkulære Loops i Decomposition ✅ LØST
**Status:** Loop prevention implementeret
```python
# Sub-spørgsmål kan ikke trigger ny decomposition
self.config.enable_query_decomposition = False  # Under sub-processing
```

#### 4. BAT Fil Finder Ikke Filer ✅ LØST
**Status:** BAT fil opdateret til korrekte paths
```batch
REM Nu bruger output_svar i stedet for ..\output_svar
if exist "output_svar\*.md" (
```

#### 5. For Lange Response Times
```python
# Optimer for hastighed
config.enable_query_decomposition = False    # Disable decomposition
config.max_hops = 1                         # Single hop
config.max_documents_per_hop = 3            # Færre dokumenter
```

#### 6. Irrelevante Svar
```python
# Brug mere præcis strategi  
config.search_strategy = SearchStrategy.PRECISE_PARAGRAPH
config.temperature = 0.0                    # Ingen kreativitet
```

---

## 📊 PERFORMANCE METRICS

### Token Usage Tracking
Systemet tracker automatisk:
- ✅ **Tokens per query** 
- ✅ **Cost per session** (DKK og USD)
- ✅ **Model performance** 
- ✅ **Response times**
- ✅ **Decomposition efficiency**

### Typical Performance (Opdateret Data)
| Query Type | Response Time | Token Usage | Cost (DKK) |
|------------|---------------|-------------|------------|
| Simple § reference | 8-15s | 2,000-3,000 | 0.10-0.15 |
| Complex comparison | 25-45s | 6,000-8,000 | 0.35-0.50 |
| Decomposed query | 30-60s | 8,000-12,000 | 0.50-0.75 |

---

## 🔗 KONFIGURATIONSFILER

### Environment Variables (.env) - Opdateret
```bash
# API Keys (PÅKRÆVET)
OPENAI_API_KEY=your_key_here              

# Weaviate konfiguration
WEAVIATE_URL=http://localhost:8080        
WEAVIATE_API_KEY=optional_key             

# Default model indstillinger (NYE)
DEFAULT_MODEL=gpt-4o-2024-08-06           
DEFAULT_TEMPERATURE=0.1                   
DEFAULT_MAX_TOKENS=2000                   
DEFAULT_ENABLE_TRACKING=true              
```

### Startup Scripts
**Windows:** `start_jaila.bat` ✅ Opdateret og rettet
**Commands:**
1. Start Juridisk RAG (med automatisk tracking) 
2. Vis tracking status og filer
3. System information
4. Åbn dokumentation  
5. Ryd tracking filer
6. Afslut

---

## 🎯 SAMMENFATNING

### Primære Kontrol Punkter (Opdateret)

1. **Model Valg** → `config.model` (Standard: `gpt-4o-2024-08-06`)
2. **Kreativitet** → `config.temperature` (Standard: `0.1`)
3. **Svar Længde** → `config.max_tokens` (Standard: `2000`)
4. **Multihop** → `config.enable_multihop` (Standard: `True`)
5. **Query Decomposition** → `config.enable_query_decomposition` (Standard: `True`) 🆕
6. **Performance Monitoring** → `config.enable_performance_monitoring` (Standard: `True`) 🆕
7. **Output Tracking** → `config.enable_tracking` (Standard: `True`) 🆕

### 📝 ALLE PROMPT KONTROL PUNKTER (6 stk)

1. **Query Analysis Template** - Analyserer spørgsmål kompleksitet
2. **Document Analysis Template** - Vurderer dokument tilstrækkelighed  
3. **Final Answer Template (Multihop)** - Hovedsvar generation
4. **Single Hop Answer Prompt** - Direkte enkelt-hop svar 🆕
5. **Decomposition Synthesis Prompt** - Kombination af sub-svar 🆕
6. **Safe Synthesis Prompt** - Loop-safe synthesis i decomposition 🆕

### Anbefalede Profiler

**🎯 Juridisk Præcision (Standard):**
```python
config = LangChainRAGConfig(
    model="gpt-4o-2024-08-06",
    temperature=0.1,
    enable_query_decomposition=True,
    enable_multihop=True,
    max_hops=3
)
```

**⚡ Hurtig Performance:**
```python
config = LangChainRAGConfig(
    model="gpt-3.5-turbo", 
    temperature=0.1,
    enable_query_decomposition=False,
    enable_multihop=False,
    max_documents_per_hop=3
)
```

**🔍 Dyb Analyse:**
```python
config = LangChainRAGConfig(
    model="gpt-4o-2024-08-06",
    temperature=0.2,
    enable_query_decomposition=True,
    max_hops=4,
    max_documents_per_hop=8
)
```

---

## 📁 FILER OG LOKATIONER

### Core System
- **Hovedfil:** `C:\Skatdata\Weaviate\JAILA\juridisk_rag_langchain.py`
- **Output:** `C:\Skatdata\Weaviate\JAILA\output_svar\`
- **Config:** `C:\Skatdata\Weaviate\JAILA\.env`
- **Start:** `C:\Skatdata\Weaviate\JAILA\start_jaila.bat`

### Documentation  
- **Control Guide:** `C:\Skatdata\Weaviate\JAILA\RAG_CONTROL_GUIDE.md` (denne fil)
- **Quick Start:** `C:\Skatdata\Weaviate\JAILA\QUICK_START_TRACKING.md`
- **README:** `C:\Skatdata\Weaviate\JAILA\README.md`

---

*🎯 **RAG Systemet er nu fuldt optimeret og klar til produktion med komplet kontrol og monitoring.** Alle tidligere problemer er løst og systemet kører stabilt med automatisk tracking og output generation.*

**Senest opdateret:** December 2025 efter fuld systemoptimering og problemløsning. 