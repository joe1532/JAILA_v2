# DBO CHUNKING STRATEGY
*Den Nordiske Dobbeltbeskatningsoverenskomst - Intelligent Chunking med LLM Note-Splitting*

## 🎯 **OVERORDNET STRATEGI**

### **Problem Identifikation**
Du havde ret - **note (10) er MEGET lang** og kræver intelligent splitting:
- **Estimeret længde**: 800-1200+ tokens
- **Kompleks juridisk indhold**: Behandler både stk. 1, 2, 3 uden klare separatorer
- **Narrative struktur**: Ingen strukturelle markeringer som "Til stk. 1:", "Til stk. 2:"

### **Løsning: LLM-Baseret Intelligent Splitting**
```
🔍 DETECT LONG NOTES (>300 tokens)
    │
    ▼
🤖 LLM ANALYSIS & INTELLIGENT SPLITTING
    │
    ▼
📚 CREATE RELATED CHUNKS WITH CROSS-REFERENCES
    │
    ▼
🔗 MAINTAIN JURIDISK SAMMENHÆNG
```

## 📋 **DBO STRUKTUR ANALYSE**

### **Artikel Chunking Regler**
```
Artikel X - Titel(1)
├── 📄 CHUNK 1: "Artikel X, stk. 1"
│   ├── Header: "Artikel X - Titel(1)"
│   ├── + Implicit stk. 1 tekst (indtil stk. 2)
│   └── Note reference: (1) hvis relevant
│
├── 📄 CHUNK 2: "Artikel X, stk. 2" 
│   └── Eksplicit stk. 2 tekst
│
├── 📄 CHUNK 3: "Artikel X, stk. 3"
│   └── Eksplicit stk. 3 tekst
│
└── 📝 NOTE CHUNKS: Under relevante artikler
    ├── Note (1) - Single eller split chunks
    ├── Note (2) - Single eller split chunks
    └── Note (10) - MULTI-CHUNK (LLM split) ⚡
```

### **Note Handling Matrix**
| Note Længde | Strategi | Chunks | Metode |
|-------------|----------|--------|---------|
| <300 tokens | SINGLE_CHUNK | 1 | Standard |
| 300-800 tokens | SMART_SPLIT | 2-3 | LLM Basic |
| 800+ tokens | INTELLIGENT_SPLIT | 3-5 | LLM Advanced |

## 🤖 **LLM SPLITTING STRATEGI**

### **LLM Prompt Design**
```markdown
SYSTEM PROMPT:
Du er ekspert i juridisk tekstanalyse og skal intelligent opdele en lang note fra en dobbeltbeskatningsoverenskomst.

OPGAVE: Split følgende note i X logiske chunks hvor hver chunk:
- Maksimalt 400 tokens
- Bevarer juridisk sammenhæng  
- Har klar tematisk afgrænsning
- Kan søges selvstændigt
- Refererer til relaterede chunks

OUTPUT: JSON med chunks, titler, key_topics, og cross-references

EKSEMPEL OUTPUT:
{
  "chunks": [
    {
      "chunk_number": 1,
      "title": "Udbytte - Definition og grundprincipper",
      "text": "...",
      "key_topics": ["udbytte", "definition", "grundregler"],
      "references_to_stk": ["1", "2"],
      "token_estimate": 380
    },
    {
      "chunk_number": 2, 
      "title": "Udbytte - Beskatning i bopælsstaten",
      "text": "...",
      "key_topics": ["beskatning", "bopælsstat", "procent"],
      "references_to_stk": ["2"],
      "token_estimate": 420
    }
  ]
}
```

### **Fallback Strategi**
Hvis LLM fejler:
1. **Sentence-boundary splitting** - split ved naturlige sætningspause
2. **Topic-change detection** - simple regex patterns
3. **Equal-length splitting** - sidste udvej

## 🔗 **CROSS-REFERENCE SYSTEM**

### **Chunk Relationships**
```
📄 Artikel 10, stk. 1
    ├── related_note_chunks: ["note_10_1", "note_10_2", "note_10_3"]
    └── note_reference: "10"

📝 Note (10) - Del 1: "Udbytte - Grundprincipper"  
    ├── chunk_id: "note_10_1"
    ├── related_article_chunks: ["artikel_10_stk_1", "artikel_10_stk_2"]
    ├── related_note_chunks: ["note_10_2", "note_10_3"]
    ├── chunk_number: 1
    ├── total_chunks: 3
    └── key_topics: ["udbytte", "definition"]

📝 Note (10) - Del 2: "Udbytte - Beskatningsregler"
    ├── chunk_id: "note_10_2"  
    ├── related_article_chunks: ["artikel_10_stk_2"]
    ├── related_note_chunks: ["note_10_1", "note_10_3"]
    ├── chunk_number: 2
    └── key_topics: ["beskatning", "procent"]
```

### **Metadata Structure**
```json
{
  "chunk_id": "note_10_2",
  "type": "note",
  "note_number": "10",
  "chunk_number": 2,
  "total_chunks": 3,
  "title": "Den nordiske dobbeltbeskatningsoverenskomst",
  "paragraph": "Note (10)",
  "heading": "Note (10) - Udbytte - Beskatningsregler",
  "section": "Noter til DBO",
  "text": "Den faktiske note-tekst...",
  "key_topics": ["beskatning", "procent", "bopælsstat"],
  "related_article_chunks": ["artikel_10_stk_1", "artikel_10_stk_2"],
  "related_note_chunks": ["note_10_1", "note_10_3"],
  "original_note_number": "10",
  "is_split_note": true,
  "document_class": "DBODocument",
  "document_type": "dobbeltbeskatningsoverenskomst",
  "law_version": "DBO 2002",
  "effective_from": "2002-12-01"
}
```

## 🔧 **IMPLEMENTERING**

### **Tilpasset chunkerlbkg.py**
```python
class DBOChunker:
    def __init__(self):
        self.LONG_NOTE_THRESHOLD = 300  # tokens
        self.MAX_CHUNK_SIZE = 400       # tokens per chunk
        
    def analyze_note_complexity(self, note):
        """Bestem splitting strategi"""
        token_count = len(note['text'].split()) * 1.3
        
        if token_count < 300:
            return {'strategy': 'SINGLE_CHUNK', 'chunks_needed': 1}
        elif token_count < 800:
            return {'strategy': 'SMART_SPLIT', 'chunks_needed': 2}
        else:
            chunks_needed = max(3, int(token_count / 400) + 1)
            return {'strategy': 'LLM_INTELLIGENT_SPLIT', 'chunks_needed': chunks_needed}
    
    def llm_split_note(self, note, chunks_needed):
        """LLM-baseret intelligent splitting"""
        # GPT-4o-mini call med juridisk prompt
        # Parser JSON response
        # Opretter chunk objekter med cross-references
        # Returns: List[Dict] med chunk objekter
        
    def create_article_chunks(self, article):
        """DBO artikel chunking"""
        # Første chunk: Header + tekst til stk. 2 (benævnt stk. 1)
        # Separate chunks for stk. 2, 3, etc.
        
    def establish_relationships(self, chunks):
        """Etabler cross-references mellem chunks"""
        # Link artikel chunks med note chunks
        # Opret bidirectional references
```

### **Integration med JAILA RAG**
```python
# Metadata compatibility med eksisterende system
version_fields = generate_version_fields(
    law_number="DBO 2002",
    title="Den nordiske dobbeltbeskatningsoverenskomst", 
    date="2002-12-01"
)

# DOM og JV tagging
chunk['text'] = tag_domsreferencer(chunk['text'])
chunk['text'] = tag_jv_referencer(chunk['text'])

# Embedding text optimization
chunk['text_for_embedding'] = create_embedding_text(chunk)
```

## ✅ **FORDELE VED DENNE STRATEGI**

### **1. Optimal RAG Performance**
- **Mindre chunks** = bedre semantic search precision
- **Tematiske chunks** = højere relevans scores
- **Cross-references** = sammenhængende svar

### **2. Juridisk Integritet**
- **LLM forstår juridisk kontekst** = naturlige split-punkter
- **Bevarer al tekst** = ingen information tabes
- **Tematisk kohærens** = chunks er logisk afgrænsede

### **3. Skalerbar Løsning**
- **Automatisk detection** af lange noter
- **Intelligent fallback** hvis LLM fejler  
- **Future-proof** for andre DBO dokumenter

### **4. JAILA RAG Kompatibilitet**
- **Standard metadata structure** bevares
- **Eksisterende tagging** (DOM, JV) anvendes
- **Version management** integreres

## 🎯 **NÆSTE SKRIDT**

1. **✅ Test DBO struktur** med test_dbo_chunker.py
2. **✅ Implementer LLM splitting** i dbo_chunker.py  
3. **✅ Test på note (10)** specifikt
4. **✅ Valider cross-references** fungerer
5. **✅ Upload til hybrid database** og test performance

---

**RESULTAT:** En intelligent chunking løsning der håndterer DBO's unikke struktur og lange noter optimalt for RAG-systemer! 🚀 