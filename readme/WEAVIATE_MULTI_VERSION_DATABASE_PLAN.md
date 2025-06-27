# 🗄️ WEAVIATE MULTI-VERSION DATABASE STRUKTUR PLAN
**Komplet arkitektur for JAILA RAG med multiple versioner og dokumenttyper**

---

## 📋 **OVERBLIK**

### **Dokumenttyper i Systemet**
1. **Lovbekendtgørelser** (LBK) - Multiple versioner af samme lov
2. **Graph Dokumenter** - Strukturerede juridiske grapher 
3. **Juridiske Vejledninger** (JURV/DJV) - Årlige versioner
4. **Fremtidige Dokumenttyper** - Cirkulærer, SKM-afgørelser, etc.

### **Udfordringer**
- **Temporal Søgning**: Find gældende version på specifik dato
- **Version Prioritering**: Nyeste version først
- **Cross-Reference**: Referencer mellem forskellige dokumenttyper
- **Performance**: Hurtig filtrering og søgning
- **Skalerbarhed**: Let at tilføje nye versioner og dokumenttyper

---

## 🏗️ **DATABASE ARKITEKTUR**

### **Strategi: Multi-Class med Fælles Schema Pattern**

```
JAILA_RAG_DATABASE/
├── LegalBekendtgørelseDocument/     # Lovbekendtgørelser (eksisterende)
├── LigningslovenGraphDocument/      # Ligningsloven grapher (eksisterende)  
├── KildeskattelovenGraphDocument/   # Kildeskatteloven grapher (eksisterende)
├── JURV2025Document/               # Juridiske vejledninger 2025 (NY)
├── JURV2024Document/               # Juridiske vejledninger 2024 (FREMTIDIG)
├── JURV2026Document/               # Juridiske vejledninger 2026 (FREMTIDIG)
└── [Fremtidige klasser]/           # SKM, cirkulærer, etc.
```

---

## 📊 **FÆLLES SCHEMA FELTER** (Alle Klasser)

### **Core Identification**
```json
{
  "chunk_id": "string",           // Unik chunk identifier
  "document_type": "string",      // "lovbekendtgørelse", "juridisk_vejledning", "graph"
  "document_class": "string",     // Weaviate klasse navn
  "content": "text",              // Hovedindhold
  "text_for_embedding": "text"    // Optimeret tekst til embedding
}
```

### **Version Management** ⭐ **KRITISK**
```json
{
  "law_version": "string",        // "LBK_149_1922_04_10", "JURV_2025_1"
  "effective_from": "string",     // "2025-01-31" (YYYY-MM-DD)
  "effective_to": "string",       // "2025-07-31" eller "" hvis stadig gældende
  "version_priority": "int",      // 1, 2, 3... (højere = nyere)
  "supersedes_versions": "string[]", // Liste af ældre versioner
  "is_current_version": "boolean", // true/false
  "version_group": "string",      // "ligningsloven", "jurv_2025"
  "status": "string"              // "gældende", "ophævet", "erstattet"
}
```

### **Document Metadata**
```json
{
  "title": "string",
  "year": "string",
  "date": "string",
  "law_number": "string",         // For LBK: "149", for JURV: null
  "domain": "string"              // "skat", "juridisk_vejledning"
}
```

### **Content Classification**
```json
{
  "rule_type": "string",          // "hovedregel", "undtagelse", "vejledning"
  "topic": "string",              // "indkomstbeskatning", "jurv_c"
  "keywords": "string[]",
  "entities": "string[]"
}
```

---

## 🎯 **KLASSE-SPECIFIKKE FELTER**

### **1. LegalBekendtgørelseDocument** (Eksisterende - Udvides)
```json
{
  // Fælles felter +
  "paragraph_id": "string",       // "§16A"
  "stykke_number": "int",
  "law_context": "string",
  "chapter_context": "string"
}
```

### **2. Graph Documents** (Eksisterende - Udvides)
```json
{
  // Fælles felter +
  "entity_type": "string",        // "afsnit", "paragraf"
  "relations": "text",            // JSON relations
  "centrality_score": "number",
  "is_structural": "boolean"
}
```

### **3. JURV Documents** (Ny Klasse)
```json
{
  // Fælles felter +
  "hierarchy_level": "int",       // 0-5
  "section_path": "string",       // "C.A.1.2.3"
  "section_a": "string",          // "C"
  "section_b": "string",          // "A"
  "section_c": "string",          // "1"
  "section_d": "string",          // "2"
  "section_e": "string",          // "3"
  "is_table": "boolean",
  "table_number": "int",
  "table_rows": "int",
  "table_columns": "int",
  "special_content_type": "string", // "table", "example", "remark"
  "jv_references": "string[]",
  "dom_references": "string[]"
}
```

---

## 🔍 **RETRIEVAL STRATEGIER**

### **1. Temporal Retrieval** ⭐ **PRIORITET 1**
```python
# Find gældende version på specifik dato
def get_current_version_at_date(target_date: str, document_type: str):
    return client.query.get(document_class).with_where({
        "operator": "And",
        "operands": [
            {
                "path": ["effective_from"],
                "operator": "LessOrEqual", 
                "valueString": target_date
            },
            {
                "operator": "Or",
                "operands": [
                    {
                        "path": ["effective_to"],
                        "operator": "GreaterThan",
                        "valueString": target_date
                    },
                    {
                        "path": ["effective_to"],
                        "operator": "Equal",
                        "valueString": ""
                    }
                ]
            },
            {
                "path": ["document_type"],
                "operator": "Equal",
                "valueString": document_type
            }
        ]
    }).with_sort([{
        "path": ["version_priority"],
        "order": "desc"
    }])
```

### **2. Version Prioritering**
```python
# Find nyeste version
def get_latest_version(version_group: str):
    return client.query.get(document_class).with_where({
        "path": ["version_group"],
        "operator": "Equal",
        "valueString": version_group
    }).with_where({
        "path": ["is_current_version"],
        "operator": "Equal",
        "valueBoolean": True
    }).with_sort([{
        "path": ["version_priority"],
        "order": "desc"
    }]).with_limit(1)
```

### **3. Multi-Class Søgning**
```python
# Søg på tværs af alle dokumenttyper
def unified_search(query: str, target_date: str = None):
    classes = ["LegalBekendtgørelseDocument", "JURV2025Document", 
               "LigningslovenGraphDocument", "KildeskattelovenGraphDocument"]
    
    results = []
    for class_name in classes:
        class_results = search_in_class(class_name, query, target_date)
        results.extend(class_results)
    
    return prioritize_and_merge_results(results)
```

---

## 📈 **PERFORMANCE OPTIMERING**

### **Indexering Strategi**
```json
{
  "primary_indexes": [
    "effective_from",
    "effective_to", 
    "version_priority",
    "is_current_version",
    "document_type",
    "version_group"
  ],
  "composite_indexes": [
    ["effective_from", "effective_to", "document_type"],
    ["version_group", "version_priority"],
    ["is_current_version", "document_type"]
  ]
}
```

### **Caching Strategi**
- **Current Version Cache**: Cache nyeste version af hver dokumenttype
- **Date Range Cache**: Cache ofte brugte dato-intervaller
- **Cross-Reference Cache**: Cache referencer mellem dokumenttyper

---

## 🚀 **IMPLEMENTATION ROADMAP**

### **Phase 1: Foundation** ✅ **COMPLETED**
- [x] LegalBekendtgørelseDocument klasse
- [x] Graph klasser (Ligningsloven + Kildeskatteloven)
- [x] Basic temporal retrieval

### **Phase 2: JURV Integration** 🔄 **IN PROGRESS**
- [x] JURV2025Document klasse design
- [x] JURV chunker med version felter
- [ ] Upload JURV2025 til Weaviate
- [ ] Test temporal queries

### **Phase 3: Multi-Version Support** 📋 **PLANNED**
- [ ] JURV2024Document klasse
- [ ] Version superseding logic
- [ ] Cross-version reference mapping
- [ ] Performance optimization

### **Phase 4: Advanced Features** 🔮 **FUTURE**
- [ ] Automatic version detection
- [ ] Conflict resolution mellem versioner
- [ ] Cross-document type references
- [ ] Advanced temporal analytics

---

## 🔧 **RETRIEVER ARCHITECTURE**

### **UnifiedTemporalRetriever** (Ny Klasse)
```python
class UnifiedTemporalRetriever:
    def __init__(self):
        self.document_classes = {
            "lovbekendtgørelse": "LegalBekendtgørelseDocument",
            "juridisk_vejledning": ["JURV2025Document", "JURV2024Document"],
            "graph": ["LigningslovenGraphDocument", "KildeskattelovenGraphDocument"]
        }
    
    def search(self, query: str, target_date: str = None, 
               document_types: List[str] = None):
        """
        Unified search på tværs af alle dokumenttyper med temporal filtering
        """
        pass
    
    def get_current_versions(self, document_types: List[str] = None):
        """
        Hent aktuelle versioner af alle eller specifikke dokumenttyper
        """
        pass
    
    def get_version_history(self, version_group: str):
        """
        Hent version historie for en specifik dokumentgruppe
        """
        pass
```

---

## 📊 **EKSEMPEL QUERIES**

### **1. Find Gældende Ligningsloven på Specifik Dato**
```python
# Find ligningsloven gældende 1. januar 2023
results = retriever.search(
    query="ligningsloven §16A",
    target_date="2023-01-01",
    document_types=["lovbekendtgørelse"]
)
```

### **2. Find Nyeste JURV om Aktieindkomst**
```python
# Find nyeste juridiske vejledning om aktieindkomst
results = retriever.search(
    query="aktieindkomst beskatning",
    document_types=["juridisk_vejledning"]
)
```

### **3. Cross-Document Search**
```python
# Søg på tværs af alle dokumenttyper
results = retriever.search(
    query="grænsegænger beskatning",
    target_date="2025-02-01"  # Automatisk finder gældende versioner
)
```

---

## 🎯 **SUCCESS METRICS**

### **Performance Targets**
- **Query Response Time**: <500ms for temporal queries
- **Version Resolution**: <100ms for current version lookup
- **Multi-Class Search**: <1s for cross-document queries
- **Database Size**: Efficient storage med minimal redundancy

### **Functional Requirements**
- **100% Temporal Accuracy**: Korrekt version på enhver dato
- **Version Consistency**: Ingen konflikter mellem versioner
- **Cross-Reference Integrity**: Korrekte referencer mellem dokumenttyper
- **Scalability**: Let at tilføje nye versioner og dokumenttyper

---

*Sidst opdateret: December 2024*  
*Status: 🔄 Phase 2 In Progress - JURV Integration*  
*Næste Milestone: Upload JURV2025 til Weaviate med fuld temporal support* 