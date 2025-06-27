# CITATION IMPROVEMENTS - RAG Systems

## Oversigt
Dette dokument beskriver forbedringerne implementeret for at sikre at LLM'en citerer faktiske kilder istedet for generiske "dokument X" referencer.

## Problem
**FØR**: LLM'en citerede generiske referencer som:
- "Som anført i dokument 1..."
- "Ifølge kilde 2..." 
- "Dokument 3 angiver..."

**NU**: LLM'en citerer faktiske kildehenvisninger som:
- "Som anført i KSL § 2, stk. 1..."
- "Ifølge Ligningslovens § 15 A..."
- "Jf. Aktieavancebeskatningsloven § 4 C, stk. 3..."

## Implementerede Ændringer

### 1. Multihop RAG (`multihop_rag/juridisk_rag_langchain.py`)

#### A. Document Formatting (`_format_documents_for_prompt`)
**FØR:**
```python
formatted.append(f"""
DOKUMENT {i}:
Reference: {reference}
Chunk ID: {metadata.get('chunk_id', 'N/A')[:8]}...
Type: {metadata.get('type', 'N/A')}
""")
```

**NU:**
```python
formatted.append(f"""
KILDE [{reference}]:
Chunk ID: {metadata.get('chunk_id', 'N/A')[:8]}...
Type: {metadata.get('type', 'N/A')}
Titel: {metadata.get('title', 'N/A')}
""")
```

#### B. Enhanced Answer Template
**Tilføjede eksplicitte citationsinstrukser:**
```
VIGTIGE INSTRUKSER:
- CITER FAKTISKE KILDER: Når du henviser til en kilde, brug den faktiske kildehenvisning 
  (f.eks. "KSL § 2, stk. 1" eller "LBL § 15 A") IKKE generiske henvisninger som "dokument 1"
- Brug formatet: "Ifølge [faktisk kildehenvisning]..." eller "Som anført i [faktisk kildehenvisning]..."

EKSEMPEL PÅ KORREKT CITERING:
✅ "Ifølge KSL § 2, stk. 1..."
✅ "Som anført i LBL § 15 A..."
✅ "Jf. ABL § 1..."
❌ "Ifølge dokument 1..."
❌ "Som anført i kilde 2..."
```

#### C. Single-hop Prompt Improvements
Opdaterede `_single_hop_answer` med samme citationsinstrukser.

### 2. Standard RAG (`redskaber/juridisk_rag.py`)

#### A. Document Context Formatting (`_format_document_for_context`)
**FØR:**
```python
formatted = f"""
{priority_indicator} DOKUMENT {index} [{doc_type.upper()}] (Relevans: {priority:.1f})
─────────────────────────────────────────
Lov: {title}
Reference: {reference}
```

**NU:**
```python
formatted = f"""
{priority_indicator} KILDE [{reference}] [{doc_type.upper()}] (Relevans: {priority:.1f})
─────────────────────────────────────────
Lov: {title}
Chunk ID: {doc.get('chunk_id', 'N/A')}
```

#### B. Enhanced System Prompt (`_get_system_prompt`)
**Tilføjede eksplicitte citationsinstrukser og eksempler:**
```
VIGTIGE INSTRUKSER:
- CITER FAKTISKE KILDER: Når du henviser til en kilde, brug den faktiske kildehenvisning 
  (f.eks. "KSL § 2, stk. 1" eller "LBL § 15 A") IKKE generiske henvisninger som "dokument 1"

EKSEMPEL PÅ KORREKT CITERING:
✅ "Ifølge KSL § 2, stk. 1..."
✅ "Som anført i LBL § 15 A..."
✅ "Jf. ABL § 1..."
❌ "Ifølge dokument 1..."
❌ "Som anført i kilde 2..."
```

#### C. Enhanced Juridical Prompt (`_build_juridical_prompt`)
Opdaterede prompt med samme citationsinstrukser.

## Test Resultater

### Test Script: `test_citation_improvements.py`
Oprettet automatiseret test der verificerer:
1. **Multihop RAG** - ✅ SUCCESS
2. **Standard RAG** - ✅ SUCCESS

### Eksempel På Forbedringer

**Test Spørgsmål:** "Hvad er forskellen mellem koncernselskabsaktier og porteføljeaktier?"

**Multihop RAG Output (NU):**
```
Ifølge Aktieavancebeskatningsloven er det afgørende for beskatningen af aktieafståelser, 
om der er tale om datter-/koncernselskabsaktier [Aktieavancebeskatningsloven, noter til , 
stk. § 4 B, stk. 1].

Porteføljeaktier er defineret ved, at de ikke giver ejeren en bestemmende indflydelse, og 
de er ofte underlagt en anden beskatningsmæssig behandling end koncernselskabsaktier. 
Ifølge Aktieavancebeskatningsloven er porteføljeselskaber afgrænset fra selskaber... 
[Aktieavancebeskatningsloven, noter til , stk. § 4 C, stk. 3].
```

**Test Spørgsmål:** "Hvad siger kildeskattelovens § 2 om skattepligt?"

**Standard RAG Output (NU):**
```
Ifølge Kildeskattelovens § 2 påhviler pligten til at svare indkomstskat til staten personer, 
der ikke er omfattet af § 1... Dette gælder for så vidt de pågældende personer eller dødsboer 
erhverver indkomst i form af vederlag for personligt arbejde i tjenesteforhold udført her i 
landet.
```

## Tekniske Detaljer

### Metode-ændringer:
1. **Document identifiers**: Brug af faktiske referencias istedet for numeriske labels
2. **Prompt engineering**: Eksplicitte instrukser om citationsformat
3. **Positive/negative eksempler**: Klare guidelines om hvad der er korrekt/forkert
4. **Konsistent implementation**: Samme tilgang på tværs af alle prompt templates

### Citation Analysis Logic:
```python
# Check for generic references (bad)
has_generic_refs = any(phrase in answer for phrase in [
    'dokument 1', 'dokument 2', 'dokument 3', 
    'kilde 1', 'kilde 2', 'kilde 3'
])

# Check for proper legal references (good)  
has_proper_refs = any(phrase in answer for phrase in [
    'ksl §', 'ligningslov', 'aktieavance', '§ ', 'stk.'
])
```

## Indvirkning

### Før Forbedringer:
- LLM refererede til "dokument 1", "kilde 2" etc.
- Brugeroplevelse forvirrende - ingen direkte forbindelse til faktiske lovtekster
- Sværere at verificere kilder

### Efter Forbedringer:
- LLM citerer faktiske lovhenvisninger som "KSL § 2, stk. 1"
- Direkte sporbarhed til originale juridiske kilder
- Professionel citation-standard for juridiske dokumenter
- Bedre brugeroplevelse og tillid til systemet

## Filer Ændret

1. `multihop_rag/juridisk_rag_langchain.py`
   - `_format_documents_for_prompt()` - dokumentformatering 
   - `_setup_multihop_chain()` - answer template
   - `_single_hop_answer()` - single-hop prompt

2. `redskaber/juridisk_rag.py`
   - `_format_document_for_context()` - dokumentformatering
   - `_get_system_prompt()` - system prompt
   - `_build_juridical_prompt()` - juridical prompt

3. `test_citation_improvements.py` - testscript (ny fil)

4. `CITATION_IMPROVEMENTS.md` - dokumentation (denne fil)

## Status: ✅ IMPLEMENTERET & TESTET

Alle RAG systemer citerer nu faktiske kilder istedet for generiske "dokument X" referencer. 