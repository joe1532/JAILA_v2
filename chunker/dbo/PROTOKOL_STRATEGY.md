# DBO PROTOKOL CHUNKING STRATEGI
*LLM-Baseret Artikel-Reference Detection for Protokoller*

## 🎯 **PROTOKOL PROBLEMSTILLING**

### **Hvad er Protokoller?**
Protokoller i dobbeltbeskatningsaftaler er **tilknyttede dokumenter** der:
- **Præciserer** hvordan specifikke artikler skal fortolkes
- **Udvider** hovedaftalens bestemmelser med eksempler
- **Definerer** uklare begreber fra hovedteksten
- **Giver** administrative guidelines

### **Protokol Udfordringer**
```
❌ PROBLEMER:
├── Uklare artikel-referencer: "til denne artikel", "den foregående bestemmelse"
├── Multiple referenser: En protokol kan gælde flere artikler
├── Indirekte henvisninger: "som nævnt ovenfor", "jf. ovenstående"
├── Komplekse krydsreferencer: Henviser til andre protokoller
└── Manglende struktur: Ingen standardiseret format

🤖 LLM LØSNING:
├── Intelligent artikel-detection via semantisk analyse
├── Multi-reference mapping: En protokol → flere artikler
├── Contextuell forståelse: "denne artikel" = hvilken specifikt?
├── Cross-protocol relations: Protokol-til-protokol links
└── Confidence scoring: Hvor sikker er vi på referencen?
```

## 📋 **PROTOKOL CHUNKING ARKITEKTUR**

### **Udvidet DBO Struktur**
```
🏗️ DBO DOKUMENT STRUKTUR:
│
├── 📄 HOVEDAFTALE
│   ├── Artikel 1 → chunks
│   ├── Artikel 2 → chunks  
│   ├── ...
│   └── Artikel N → chunks
│
├── 📝 NOTER TIL ARTIKLER
│   ├── Note (1) → chunks (med LLM splitting)
│   ├── Note (10) → chunks (LLM intelligent split)
│   └── ...
│
└── 📜 PROTOKOL ⚡ NEW!
    ├── Protokol Afsnit 1 → chunks
    │   ├── related_articles: [1, 3, 5] (LLM detected)
    │   ├── confidence_scores: [0.95, 0.87, 0.72]
    │   └── reference_type: ["direct", "implicit", "contextual"]
    │
    ├── Protokol Afsnit 2 → chunks
    │   ├── related_articles: [10, 11]
    │   ├── confidence_scores: [0.98, 0.91] 
    │   └── reference_type: ["explicit", "direct"]
    │
    └── ...
```

### **Protokol-Chunk Metadata**
```json
{
  "chunk_id": "protokol_section_3",
  "type": "protokol",
  "protokol_section": "3",
  "title": "Den nordiske dobbeltbeskatningsoverenskomst",
  "heading": "Protokol - Afsnit 3: Udbytte og renteindkomst",
  "text": "Protokol teksten...",
  
  "related_articles": [10, 11, 12],
  "article_references": [
    {
      "article_number": 10,
      "confidence": 0.95,
      "reference_type": "explicit",
      "evidence": "direkte nævnt i tekst: 'Til artikel 10'"
    },
    {
      "article_number": 11, 
      "confidence": 0.87,
      "reference_type": "implicit",
      "evidence": "kontekstuel: diskuterer renteindkomst som er artikel 11's emne"
    }
  ],
  
  "related_article_chunks": ["artikel_10_stk_1", "artikel_11_stk_1", "artikel_12_stk_2"],
  "related_note_chunks": ["note_10_1", "note_11_1"],
  "cross_protocol_references": ["protokol_section_1", "protokol_section_5"],
  
  "document_class": "DBOProtocolDocument",
  "document_type": "dobbeltbeskatningsprotokol",
  "is_protocol": true
}
```

## 🤖 **LLM ARTIKEL-REFERENCE DETECTION**

### **LLM Prompt Design**
```markdown
SYSTEM PROMPT:
Du er ekspert i juridisk analyse af dobbeltbeskatningsaftaler og skal identificere hvilke artikler en protokol-tekst refererer til.

OPGAVE: Analyser følgende protokol-afsnit og identificer:
1. Alle artikler den direkte eller indirekte refererer til
2. Confidence level for hver reference (0-100)
3. Type af reference (explicit/implicit/contextual)
4. Tekstuel evidence for referencen

ARTIKEL LISTE: {article_list}

OUTPUT FORMAT: JSON
{
  "article_references": [
    {
      "article_number": 10,
      "confidence": 95,
      "reference_type": "explicit", 
      "evidence": "Tekst nævner direkte 'Til artikel 10'",
      "relevant_keywords": ["udbytte", "dividend", "beskatning"]
    },
    {
      "article_number": 11,
      "confidence": 75,
      "reference_type": "contextual",
      "evidence": "Diskuterer renteindkomst som er artikel 11's hovedemne",
      "relevant_keywords": ["renter", "interest", "obligationer"]
    }
  ],
  "cross_references": ["protokol_section_1"],
  "key_topics": ["udbytte", "renteindkomst", "kildebeskatning"],
  "summary": "Kort beskrivelse af protokol-afsnittet"
}

REFERENCE TYPES:
- explicit: Direkte nævner "artikel X" eller "til X artikel"
- implicit: Refererer indirekte via "denne artikel", "ovenstående bestemmelse"
- contextual: Behandler samme emne som en specifik artikel
- cross_protocol: Henviser til andre protokol-afsnit

CONFIDENCE GUIDELINES:
- 90-100: Eksplicit mention eller klar direkte reference
- 70-89: Implicit reference men tydelig sammenhæng
- 50-69: Kontekstuel sammenhæng, sandsynlig relation
- <50: Usikker relation, bør ikke linkes automatisk
```

### **Multi-Pass LLM Analysis**
```python
class ProtocolAnalyzer:
    def analyze_protocol_section(self, text: str, article_list: List[Dict]) -> Dict:
        """
        Multi-pass LLM analyse af protokol-afsnit
        """
        
        # Pass 1: Initial artikel-detection
        initial_analysis = self.llm_detect_articles(text, article_list)
        
        # Pass 2: Validation af høj-confidence references  
        validated_refs = self.llm_validate_references(text, initial_analysis['high_confidence'])
        
        # Pass 3: Cross-reference detection
        cross_refs = self.llm_detect_cross_references(text, validated_refs)
        
        return {
            'article_references': validated_refs,
            'cross_references': cross_refs,
            'confidence_summary': self.calculate_confidence_summary(validated_refs)
        }
    
    def create_bidirectional_links(self, protocol_chunks: List[Dict], article_chunks: List[Dict]):
        """
        Opret tovejs-links mellem protokol og artikel chunks
        """
        
        for protocol_chunk in protocol_chunks:
            for article_ref in protocol_chunk['article_references']:
                if article_ref['confidence'] >= 70:  # Threshold for auto-linking
                    
                    # Find relevante artikel-chunks
                    article_num = article_ref['article_number']
                    matching_articles = [c for c in article_chunks 
                                       if c['article_number'] == str(article_num)]
                    
                    # Tilføj protokol reference til artikel chunks
                    for article_chunk in matching_articles:
                        if 'related_protocol_chunks' not in article_chunk:
                            article_chunk['related_protocol_chunks'] = []
                        article_chunk['related_protocol_chunks'].append(protocol_chunk['chunk_id'])
                    
                    # Tilføj artikel reference til protokol chunk
                    if 'related_article_chunks' not in protocol_chunk:
                        protocol_chunk['related_article_chunks'] = []
                    protocol_chunk['related_article_chunks'].extend([c['chunk_id'] for c in matching_articles])
```

## 🔗 **UDVIDET CROSS-REFERENCE SYSTEM**

### **3-Lag Relation Network**
```
🔗 RELATION LAYERS:

LAYER 1: ARTIKEL ↔ ARTIKEL
├── Parallelle artikler (§ 10 ↔ § 10 A)  
├── Sequential artikler (§ 1 → § 2 → § 3)
└── Thematic gruppering (alle udbytte-artikler)

LAYER 2: ARTIKEL ↔ NOTER  
├── Direct note references (artikel 10 ↔ note (10))
├── Cross-article notes (note (15) → artikel 8, 9, 10) 
└── Split note chunks med artikel mapping

LAYER 3: ARTIKEL ↔ PROTOKOL ⚡ NEW!
├── LLM-detected explicit references (protokol → artikel 10)
├── Confidence-based implicit references (protokol → artikel 11, confidence: 0.87)
├── Multi-article protocols (protokol → artikel 8, 9, 10)
└── Bidirectional linking (artikel ← → protokol)
```

### **Enhanced Metadata Structure**
```json
{
  "chunk_id": "artikel_10_stk_1",
  "type": "artikel", 
  "article_number": "10",
  
  "related_note_chunks": ["note_10_1", "note_10_2"],
  "related_protocol_chunks": ["protokol_section_3", "protokol_section_7"],
  "protocol_references": [
    {
      "protocol_chunk_id": "protokol_section_3",
      "confidence": 0.95,
      "reference_type": "explicit",
      "relevance": "primary_topic"
    }
  ],
  
  "cross_references": {
    "articles": ["artikel_11_stk_1", "artikel_12_stk_2"],
    "notes": ["note_10_1", "note_10_2", "note_10_3"],
    "protocols": ["protokol_section_3", "protokol_section_7"]
  }
}
```

## 🚀 **IMPLEMENTATION PLAN**

### **Udvidet DBOChunker Class**
```python
class EnhancedDBOChunker(DBOChunker):
    """
    Udvidet DBO chunker med protokol support
    """
    
    def __init__(self):
        super().__init__()
        self.protocol_analyzer = ProtocolAnalyzer()
        self.PROTOCOL_CONFIDENCE_THRESHOLD = 70  # Minimum for auto-linking
        
    def extract_dbo_structure(self, paragraphs: List[str]) -> Dict:
        """
        Udvidet struktur-udtrækning inklusiv protokol
        """
        structure = super().extract_dbo_structure(paragraphs)
        
        # Find protokol-sektion
        protocol_start = self.find_protocol_section(paragraphs)
        if protocol_start:
            structure['protocol_sections'] = self.extract_protocol_sections(
                paragraphs[protocol_start:]
            )
        
        return structure
    
    def create_protocol_chunks(self, protocol_sections: List[Dict], article_list: List[Dict]) -> List[Dict]:
        """
        Opret protokol chunks med LLM artikel-reference detection
        """
        protocol_chunks = []
        
        for i, section in enumerate(protocol_sections):
            # LLM analyse af artikel-referencer
            analysis = self.protocol_analyzer.analyze_protocol_section(
                section['text'], 
                article_list
            )
            
            # Opret protokol chunk
            chunk = {
                'chunk_id': str(uuid.uuid4()),
                'type': 'protokol',
                'protokol_section': str(i + 1),
                'title': self.document_title,
                'heading': f"Protokol - Afsnit {i + 1}",
                'text': section['text'],
                'article_references': analysis['article_references'],
                'cross_references': analysis['cross_references'],
                'confidence_summary': analysis['confidence_summary'],
                'document_class': 'DBOProtocolDocument',
                'document_type': 'dobbeltbeskatningsprotokol',
                'is_protocol': True,
                'word_count': len(section['text'].split()),
                'token_estimate': len(section['text'].split()) * 1.3
            }
            
            protocol_chunks.append(chunk)
        
        return protocol_chunks
    
    def establish_all_relationships(self, chunks: List[Dict]):
        """
        Etabler komplette relationer: artikel ↔ noter ↔ protokol
        """
        # Existing artikel-note relationships
        super().establish_relationships(chunks)
        
        # NEW: Artikel-protokol relationships
        self.establish_protocol_relationships(chunks)
        
        # NEW: Bidirectional cross-validation
        self.validate_cross_references(chunks)
    
    def establish_protocol_relationships(self, chunks: List[Dict]):
        """
        Etabler tovejs-relationer mellem protokol og artikel chunks
        """
        protocol_chunks = [c for c in chunks if c['type'] == 'protokol']
        article_chunks = [c for c in chunks if c['type'] == 'artikel']
        
        for protocol_chunk in protocol_chunks:
            for article_ref in protocol_chunk.get('article_references', []):
                if article_ref['confidence'] >= self.PROTOCOL_CONFIDENCE_THRESHOLD:
                    
                    # Find matching artikel chunks
                    article_num = str(article_ref['article_number'])
                    matching_articles = [c for c in article_chunks 
                                       if c.get('article_number') == article_num]
                    
                    # Create bidirectional links
                    for article_chunk in matching_articles:
                        # Add protocol reference to article
                        if 'related_protocol_chunks' not in article_chunk:
                            article_chunk['related_protocol_chunks'] = []
                        article_chunk['related_protocol_chunks'].append(protocol_chunk['chunk_id'])
                        
                        # Add protocol metadata to article
                        if 'protocol_references' not in article_chunk:
                            article_chunk['protocol_references'] = []
                        article_chunk['protocol_references'].append({
                            'protocol_chunk_id': protocol_chunk['chunk_id'],
                            'confidence': article_ref['confidence'],
                            'reference_type': article_ref['reference_type'],
                            'relevance': 'primary_topic' if article_ref['confidence'] > 90 else 'secondary_topic'
                        })
                    
                    # Add article references to protocol
                    if 'related_article_chunks' not in protocol_chunk:
                        protocol_chunk['related_article_chunks'] = []
                    protocol_chunk['related_article_chunks'].extend([c['chunk_id'] for c in matching_articles])
```

## ✅ **FORDELE VED PROTOKOL-INTEGRATION**

### **1. Komplet Juridisk Dækning**
- **Hovedaftale + Protokol**: Fuld dækning af alle DBO bestemmelser
- **Intelligent linking**: LLM forbinder protokol med relevante artikler
- **Confidence scoring**: Kun sikre relationer auto-linkes

### **2. Enhanced RAG Performance**  
- **Contextual search**: Protokol chunks findes sammen med artikel chunks
- **Cross-document relations**: Søgning på artikel 10 finder også relevant protokol
- **Semantic coherence**: LLM sikrer at relaterede indhold linkes korrekt

### **3. Professional Legal Research**
- **Complete coverage**: Ingen protokol-bestemmelser overses
- **Automated analysis**: LLM identificerer komplekse henvisninger automatisk
- **Quality validation**: Confidence scores sikrer kun gode links bevares

---

## 🎯 **NEXT STEPS FOR PROTOKOL INTEGRATION**

1. **🔍 Analyze** protokol-struktur i DBO dokumentet
2. **🤖 Implement** LLM artikel-reference detection
3. **🔗 Create** bidirectional linking system
4. **🧪 Test** på komplekse protokol-afsnit med multiple referències
5. **📊 Validate** performance improvement med protokol chunks

**Resultat**: En **komplet intelligent DBO chunker** der håndterer hovedaftale, noter OG protokol med LLM-baseret cross-reference detection! 🚀 