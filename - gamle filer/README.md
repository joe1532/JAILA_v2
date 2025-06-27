# 🚀 JAILA - JURIDISK AI LEGAL ASSISTANT

**Hovedsystemet - Implementerede og fuldt funktionelle filer**

---

## 📂 **SYSTEMOVERSIGT**

Dette er JAILA's kernesystem - alle filer her er implementeret og virker sammen i hovedprogrammet.

### 🎯 **CORE SYSTEM FILES**

#### **`juridisk_rag_langchain.py`** - Hovedsystemet
- **Formål:** Hovedklassen `MultihopJuridiskRAG` 
- **Features:** 
  - ✅ Multihop reasoning
  - ✅ Query decomposition (automatisk)
  - ✅ Query tracking (automatisk)
  - ✅ Token tracking
  - ✅ Performance monitoring
- **Status:** ✅ FULDT IMPLEMENTERET OG AKTIV

#### **`search_engine.py`** - Søgemaskinen
- **Formål:** Weaviate integration og dokumentsøgning
- **Features:**
  - ✅ Semantic search
  - ✅ Hybrid search  
  - ✅ Paragraph search
  - ✅ Metadata filtering
- **Status:** ✅ FULDT IMPLEMENTERET OG AKTIV

#### **`simple_query_decomposition.py`** - Query Decomposition
- **Formål:** Automatisk opdeling af komplekse spørgsmål
- **Features:**
  - ✅ Dansk juridisk mønster-genkendelse
  - ✅ Kompleksitets-klassificering
  - ✅ Automatisk delspørgsmål generering
  - ✅ Integration med hovedsystemet
- **Status:** ✅ FULDT IMPLEMENTERET OG AKTIV

#### **`query_decomposition_tracker.py`** - Tracking System
- **Formål:** Automatisk tracking af alle queries
- **Features:**
  - ✅ Markdown fil generering for hver søgning
  - ✅ Detaljeret delspørgsmål tracking
  - ✅ Chunk score og relevance tracking
  - ✅ Performance statistikker
- **Status:** ✅ FULDT IMPLEMENTERET OG AKTIV

#### **`token_tracker.py`** - Token & Cost Tracking
- **Formål:** Overvåger OpenAI token usage og omkostninger
- **Features:**
  - ✅ Real-time token counting
  - ✅ Cost calculation (USD/DKK)
  - ✅ Per-query statistics
  - ✅ Session summaries
- **Status:** ✅ FULDT IMPLEMENTERET OG AKTIV

#### **`output_handler.py`** - Output Management
- **Formål:** Håndterer og gemmer RAG responses
- **Features:**
  - ✅ Automatic markdown file generation
  - ✅ Structured output formatting
  - ✅ File naming and organization
- **Status:** ✅ FULDT IMPLEMENTERET OG AKTIV

---

## 🚀 **SÅDAN KØRER SYSTEMET**

### **Basic Usage:**
```python
from juridisk_rag_langchain import MultihopJuridiskRAG

# Initialize system (tracking er automatisk aktiveret)
rag = MultihopJuridiskRAG(verbose=True)

# Stil spørgsmål - alt tracking sker automatisk
result = rag.ask("Sammenhæng mellem ABL § 19 og LL § 16 A?")

# Check tracking file
print(f"Tracking file: {result['tracking']['markdown_file']}")
```

### **Med custom konfiguration:**
```python
from juridisk_rag_langchain import MultihopJuridiskRAG, LangChainRAGConfig

config = LangChainRAGConfig(
    enable_tracking=True,
    tracking_output_dir="output_svar",
    enable_query_decomposition=True,
    auto_decompose_complex_queries=True
)

rag = MultihopJuridiskRAG(config=config)
```

---

## 🎯 **SYSTEM FLOW**

1. **Input:** Bruger stiller juridisk spørgsmål
2. **Analysis:** System analyserer kompleksitet
3. **Decomposition:** Hvis komplekst → automatic decomposition
4. **Search:** Multihop search i Weaviate database
5. **Tracking:** Automatic tracking til markdown fil
6. **Output:** Struktureret svar + tracking data

---

## 📊 **SYSTEM STATUS**

| Component | Status | Function |
|-----------|--------|----------|
| Hovedsystem | ✅ AKTIV | Multihop RAG processing |
| Query Decomposition | ✅ AKTIV | Automatic complex query splitting |
| Tracking System | ✅ AKTIV | Automatic markdown generation |
| Search Engine | ✅ AKTIV | Weaviate integration |
| Token Tracking | ✅ AKTIV | Cost & usage monitoring |
| Output Handler | ✅ AKTIV | Response management |

---

## 📂 **OUTPUT**

Systemet genererer automatisk:

### **`output_svar/`** - Tracking files
- `query_TIMESTAMP_HASH_QUESTION.md` - Detaljeret tracking for hver query
- Viser præcist hvilke delspørgsmål der genereres
- Chunks der hentes med relevance scores
- Processing time og statistikker

### **Token Usage**
- Real-time cost tracking
- Per-session summaries
- DKK/USD conversion

---

## ⚙️ **KONFIGURATION**

Alle indstillinger styres via `LangChainRAGConfig`:

```python
config = LangChainRAGConfig(
    # Core settings
    model="gpt-4o-2024-08-06",
    temperature=0.1,
    max_tokens=2000,
    
    # Search settings  
    max_documents_per_hop=5,
    max_hops=3,
    
    # Query Decomposition
    enable_query_decomposition=True,
    auto_decompose_complex_queries=True,
    
    # Tracking
    enable_tracking=True,
    tracking_output_dir="output_svar",
    auto_generate_tracking_files=True
)
```

---

## 🎉 **BRUGERGUIDE**

Se `QUICK_START_TRACKING.md` for detaljeret brugerguide.

**Systemet er klar til brug - bare kør hovedprogrammet!** 🚀

---

**Sidst opdateret:** 4. juni 2025  
**Version:** 2.0 - Fuldt integreret tracking system  
**Status:** ✅ PRODUCTION READY 