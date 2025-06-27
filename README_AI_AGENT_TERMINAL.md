# JAILA AI-Agent Terminal Interface

## Oversigt

Terminal-baseret AI-Agent der læser input fra en dedikeret mappe og processer med JAILA's native komponenter. **INGEN LangChain dependencies** - kun native JAILA implementation.

## Funktioner

### Native JAILA Komponenter
- ✅ **Agent Controller** - Komplet AI-Agent pipeline (Phase 3)
- ✅ **RAG Adapter** - Clean interface til JAILA RAG system
- ✅ **SimpleRAG** - Hurtig juridisk søgning
- ✅ **Enhanced Multihop RAG** - Kompleks juridisk reasoning
- ✅ **Complexity Detector** - Intelligent query routing

### Processing Types
1. **Agent Analysis** (`/agent`, `/analyze`, `/research`)
2. **Complex Legal** (sammenlign, forskel, koordination)
3. **Multihop** (sammenhæng, konsekvenser)
4. **Simple** (direkte spørgsmål)

## Installation & Start

```bash
# Start AI-Agent Terminal
python ai_agent_terminal.py
```

## Brug

### 1. Start Systemet
```bash
python ai_agent_terminal.py
```

Systemet viser status for alle komponenter og begynder at overvåge input mappen.

### 2. Placer Input Filer
Placer filer i `AI-agent input/` mappen:

**Understøttede formater:**
- `.txt` - Plain text queries
- `.md` - Markdown formatted queries
- `.json` - Structured queries

**Eksempel input fil (`query1.txt`):**
```
Hvad er forskellen mellem ligningslovens § 15 P og § 15 O?

Jeg vil gerne have en detaljeret sammenligning af disse to bestemmelser.
```

### 3. Automatisk Processing
Systemet detekterer automatisk nye filer og processer dem:

```
🔍 Ny fil detekteret: query1.txt
📄 Processer: query1.txt
🎯 Processing type: complex_legal
⚖️ Processing kompleks juridisk query...
🧠 Processing med Enhanced Multihop RAG...
✅ Completed i 15.2s
💾 Output: query1_complex_legal_20250622_214523.json
```

### 4. Hent Resultater
Resultater gemmes i `AI-agent output/` mappen i to formater:
- **JSON format** - Struktureret data til videre processing
- **Markdown format** - Menneske-læsbar rapport

## Input Formater

### Text Files (.txt, .md)
```
Hvad er skattepligt efter kildeskattelovens § 1?
```

### JSON Files (.json)
```json
{
  "query": "Sammenlign ligningslovens § 33A med kildeskattelovens § 5A",
  "context": "Udlandslempelse",
  "priority": "high"
}
```

## Output Format

### JSON Output
```json
{
  "type": "enhanced_multihop",
  "query": "Hvad er forskellen mellem...",
  "response": "Detaljeret juridisk analyse...",
  "confidence": 0.85,
  "complexity": "MEDIUM",
  "sub_questions": [...],
  "hop_results": [...],
  "execution_time": 15.2,
  "metadata": {
    "input_file": "query1.txt",
    "processing_type": "complex_legal",
    "timestamp": "20250622_214523",
    "jaila_version": "native_implementation"
  }
}
```

### Markdown Output
```markdown
# JAILA AI-Agent Resultat

**Processing Type:** enhanced_multihop
**Query:** Hvad er forskellen mellem...
**Confidence:** 0.85

## Respons
Detaljeret juridisk analyse...

## Kilder
1. **Ligningsloven § 15 P**
   Bestemmelsen vedrører...

## Multihop Detaljer
- **Kompleksitet:** MEDIUM
- **Sub-spørgsmål:** 3
- **Hops:** 2
- **Total dokumenter:** 8
- **Eksekveringstid:** 15.2s
```

## Processing Logic

### Intelligent Routing
Systemet vælger automatisk den bedste processing tilgang:

1. **Agent Controller** - Kommandoer som `/agent`, `/analyze`
2. **Complex Legal** - Sammenlignende queries, koordination
3. **Enhanced Multihop** - Komplekse sammenhænge, konsekvenser
4. **SimpleRAG** - Direkte, enkle spørgsmål

### Fallback Mekanisme
```
Agent Controller → RAG Adapter → SimpleRAG
Enhanced Multihop → SimpleRAG
Complexity Detector → Standard routing
```

## Eksempler

### Simpel Query
**Input (`simple.txt`):**
```
Hvad er skattepligt?
```

**Processing:** `simple_rag`
**Output tid:** ~2-5 sekunder

### Kompleks Query
**Input (`complex.txt`):**
```
Hvad er sammenhængen mellem ligningslovens § 33A og kildeskattelovens § 5A 
vedrørende udlandslempelse for grænsegængere?
```

**Processing:** `enhanced_multihop`
**Output tid:** ~15-30 sekunder

### Agent Analysis
**Input (`agent.txt`):**
```
/analyze Ligningslovens § 16 - find alle relaterede bestemmelser og analyser 
sammenhængen med kildeskatteloven
```

**Processing:** `agent_analysis`
**Output tid:** ~20-45 sekunder

## Fejlhåndtering

### Graceful Degradation
- Agent Controller fejl → RAG Adapter fallback
- Enhanced Multihop fejl → SimpleRAG fallback
- Alle komponenter fejl → Error response med detaljer

### Error Output
```json
{
  "type": "error",
  "query": "...",
  "error": "Detailed error message",
  "response": "Kunne ikke processe query - se fejl detaljer"
}
```

## Performance

### Forventede Tider
- **Simple queries:** 2-5 sekunder
- **Complex legal:** 10-20 sekunder
- **Enhanced multihop:** 15-30 sekunder
- **Agent analysis:** 20-45 sekunder

### System Status
```
📊 SYSTEM STATUS:
✅ Agent Controller: Aktiv
✅ RAG Adapter: Aktiv
✅ SimpleRAG: Aktiv
✅ Enhanced Multihop: Aktiv
✅ Complexity Detector: Aktiv

📁 INPUT FOLDER: AI-agent input
📁 OUTPUT FOLDER: AI-agent output
```

## Stop Systemet

Tryk `Ctrl+C` for at stoppe overvågningen:

```
👋 AI-Agent Terminal stoppet
```

## Fordele

### Native Implementation
- 🚫 **Ingen LangChain** - Ingen hanging issues
- ⚡ **Hurtig startup** - Native komponenter
- 🛡️ **Stabil** - JAILA's proven architecture

### Batch Processing
- 📁 **Folder watching** - Automatisk processing
- 🔄 **Kontinuerlig** - Kører i baggrunden
- 📊 **Struktureret output** - JSON + Markdown

### Intelligent Routing
- 🧠 **Auto-detection** - Vælger bedste tilgang
- 🔄 **Fallback** - Graceful degradation
- 📈 **Performance** - Optimeret routing logic

## Tekniske Detaljer

### Dependencies
- Core JAILA RAG system
- Core AI-Agent system
- Standard Python biblioteker (json, pathlib, datetime)

### Architecture
```
Input Files → File Watcher → Processing Router → Native Components → Output Files
```

### Supported Components
- Agent Controller (Phase 3)
- RAG Adapter
- SimpleRAG
- Enhanced Multihop RAG
- Complexity Detector

Dette system giver dig fuld kontrol over AI-Agent processing gennem simple fil-operationer, med alle fordelene ved JAILA's native implementation! 