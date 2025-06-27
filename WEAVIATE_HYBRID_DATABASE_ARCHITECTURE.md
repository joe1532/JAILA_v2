# 🗄️ WEAVIATE HYBRID DATABASE ARCHITECTURE
**Komplet database design for multi-version juridiske dokumenter i JAILA RAG**

---

## 🎯 **NUVÆRENDE DATABASE STATUS**

```
EKSISTERENDE KLASSER (December 2024):
├── LegalDocument                     ~15,000-20,000 chunks
├── LigningslovenGraphDocument        197 entities  
├── KildeskattelovenGraphDocument     467 entities
├── EnhancedGraphDocument             Variable
└── LegalBekendtgørelseDocument       Legacy
```

**🔧 UDFORDRING**: Ingen efficient multi-version støtte - alle versioner i samme klasse

---

## 🚀 **HYBRID THREE-TIER ARCHITECTURE**

### **TIER 1: HOT CURRENT DATA (90% af queries)**

```
CURRENT TIER - PERFORMANCE OPTIMIZED:
├── LigningslovenCurrent/             # KUN aktuel version - HURTIG
├── KildeskattelovenCurrent/          # KUN aktuel version - HURTIG  
├── AktieavancebeskatningslovenCurrent/ # KUN aktuel version - HURTIG
├── StatsskattelovenCurrent/          # KUN aktuel version - HURTIG
└── [LawName]Current/                 # Pattern for alle nye love

PERFORMANCE FORDELE:
✅ 95% mindre data per klasse → 10x hurtigere queries
✅ Automatisk opdatering ved nye versioner
✅ Optimeret indexing kun på aktuel data
✅ Vector cache efficiency maksimal
```

### **TIER 2: COMPLETE HISTORICAL DATA (10% af queries)**

```
COMPLETE TIER - COMPLETENESS OPTIMIZED:
├── LigningslovenDocument/            # ALLE versioner med temporal support
├── KildeskattelovenDocument/         # ALLE versioner med temporal support
├── AktieavancebeskatningslovenDocument/ # ALLE versioner 
├── StatsskattelovenDocument/         # ALLE versioner
└── [LawName]Document/                # Pattern for alle love

COMPLETENESS FORDELE:
✅ Fuld versionshistorik bevaret
✅ Point-in-time queries understøttet
✅ Version sammenligning mulig
✅ Compliance og audit trails
```

### **TIER 3: VERSION-AWARE GRAPHS**

```
GRAPH TIER - RELATIONSHIP OPTIMIZED:
├── LigningslovenGraphCurrent/        # Aktuel graph struktur
├── LigningslovenGraph/               # Alle graph versioner
├── KildeskattelovenGraphCurrent/     # Aktuel graph struktur  
├── KildeskattelovenGraph/            # Alle graph versioner
└── CrossLawRelationsDocument/        # Version-aware cross-law relations

GRAPH FORDELE:
✅ Graph strukturer synkroniseret med chunks
✅ Relationer bevaret på tværs af versioner
✅ Cross-law relations version-aware
✅ Temporal graph reasoning mulig
```

---

## 📊 **SMART QUERY ROUTING**

### **Automatisk Tier Selection**

```python
class SmartQueryRouter:
    def route_query(self, query: str, target_date: str = None):
        """
        Intelligent routing mellem tiers
        """
        
        law_name = self._detect_law_from_query(query)
        
        # ROUTE 1: Current Tier (90% af queries) - FAST
        if not target_date and not self._has_version_specifier(query):
            current_class = f"{law_name}Current"
            return self._query_current_tier(current_class, query)
        
        # ROUTE 2: Historical/Temporal - COMPLETE
        if target_date or self._has_version_specifier(query):
            complete_class = f"{law_name}Document"
            return self._query_complete_tier(complete_class, query, target_date)
        
        # ROUTE 3: Graph Relations - RELATIONAL
        if self._is_graph_query(query):
            graph_class = f"{law_name}GraphCurrent"
            return self._query_graph_tier(graph_class, query)
```

### **Query Examples & Routing**

```
QUERY EKSEMPLER:

"§16A personalegoder"
→ LigningslovenCurrent (FAST - 50ms)

"§16A personalegoder på 1. januar 2024"  
→ LigningslovenDocument med temporal filter (TEMPORAL - 200ms)

"relationer til §16A"
→ LigningslovenGraphCurrent (GRAPH - 100ms)

"sammenlign §16A mellem 2024 og 2025"
→ LigningslovenDocument med version sammenligning (ANALYTICAL - 400ms)
```

---

## 🔄 **AUTO-SYNC WORKFLOW**

### **Version Upload Process**

```python
def upload_new_version(law_name: str, chunks_file: str):
    """
    1. Upload til Complete tier (bevarer historie)
    2. Replace Current tier (performance optimization)
    3. Sync Graph tier (relationer opdateret)
    4. Update metadata (tracking)
    """
    
    chunks = load_chunks(chunks_file)
    version_info = extract_version_info(chunks[0])
    
    # Step 1: Complete tier (alle versioner)
    upload_to_complete_tier(f"{law_name}Document", chunks)
    
    # Step 2: Current tier (kun nyeste)
    replace_current_tier(f"{law_name}Current", chunks, version_info)
    
    # Step 3: Graph sync
    sync_graph_current(f"{law_name}GraphCurrent", chunks, version_info)
    
    # Step 4: Metadata
    update_version_metadata(law_name, version_info)
    
    return {
        "status": "success",
        "version": version_info["law_version"],
        "performance_tier_updated": True,
        "history_preserved": True,
        "graph_synced": True
    }
```

---

## ⚡ **EXPECTED PERFORMANCE GAINS**

### **Query Performance Sammenligning**

```
CURRENT SYSTEM (alle versioner i en klasse):
├── Simple queries:    200-400ms
├── Complex queries:   500-1000ms
├── Memory usage:      High (alle versioner loaded)
└── Vector efficiency: Lav (mange irrelevante chunks)

HYBRID SYSTEM (tier-optimized):
CURRENT TIER (90% queries):
├── Simple queries:    50-100ms    (4x hurtigere)
├── Complex queries:   100-200ms   (5x hurtigere)  
├── Memory usage:      -60%        (kun aktuel version)
└── Vector efficiency: Høj         (relevant chunks kun)

COMPLETE TIER (10% queries):
├── Temporal queries:  200-500ms   (nye capabilities)
├── Version compare:   300-600ms   (tidligere umuligt)
└── Point-in-time:     400-800ms   (temporal reasoning)
```

---

## 🏗️ **IMPLEMENTATION STEPS**

### **Phase 1: Schema Setup (3 dage)**

1. **Create Current Tier Schemas**
   ```python
   laws = ["Ligningsloven", "Kildeskatteloven", 
          "Aktieavancebeskatningsloven", "Statsskatteloven"]
   
   for law in laws:
       create_current_tier_schema(f"{law}Current")
   ```

2. **Extend Complete Tier Schemas**
   ```python
   # Add temporal fields to existing schemas
   add_temporal_fields_to_existing_classes()
   ```

3. **Create Graph Current Schemas**
   ```python
   for law in laws:
       create_graph_current_schema(f"{law}GraphCurrent")
   ```

### **Phase 2: Data Migration (5 dage)**

1. **Analyze Existing Data**
   ```python
   # Group by law and version
   version_groups = analyze_legal_document_versions()
   ```

2. **Populate Current Tiers**
   ```python
   # Move latest versions to Current tiers
   populate_current_tiers_with_latest_versions()
   ```

3. **Preserve Complete History**
   ```python
   # Ensure all versions remain in Complete tiers
   preserve_complete_version_history()
   ```

### **Phase 3: JAILA Integration (4 dage)**

1. **Update main.py**
   ```python
   # Add HybridVersionManager to JAILA
   from core.retrieval.hybrid_version_manager import HybridVersionManager
   hybrid_manager = HybridVersionManager(client)
   ```

2. **Add CLI Commands**
   ```python
   # New commands for version management
   /upload-version ligningsloven chunks.jsonl
   /auto-sync ligningsloven
   /version-status
   ```

3. **Update Query Routing**
   ```python
   # Intelligent tier selection
   route_query_to_optimal_tier(query, hybrid_manager)
   ```

---

## 🧪 **TESTING STRATEGY**

### **Performance Benchmarks**

```python
def test_hybrid_performance():
    """Test alle tiers for performance"""
    
    test_cases = [
        {
            "query": "§16A personalegoder",
            "expected_tier": "current",
            "expected_time": "<100ms"
        },
        {
            "query": "§16A personalegoder --date 2024-01-01",
            "expected_tier": "complete", 
            "expected_time": "<300ms"
        },
        {
            "query": "relationer til §16A",
            "expected_tier": "graph",
            "expected_time": "<150ms"
        }
    ]
    
    for test in test_cases:
        result = benchmark_query(test["query"])
        assert result["tier_used"] == test["expected_tier"]
        assert result["execution_time"] < test["expected_time"]
```

---

## 📋 **MIGRATION CHECKLIST**

### **Infrastructure**
- [ ] Create Current tier schemas for alle love
- [ ] Extend Complete tier schemas med temporal fields  
- [ ] Create Graph Current tier schemas
- [ ] Setup auto-sync mechanisms
- [ ] Implement smart query routing

### **Data**
- [ ] Analyze existing LegalDocument data
- [ ] Group chunks by law and version
- [ ] Migrate latest versions to Current tiers
- [ ] Preserve all versions in Complete tiers
- [ ] Sync graph structures

### **JAILA Integration**
- [ ] Add HybridVersionManager to main.py
- [ ] Implement new CLI commands
- [ ] Update query routing logic
- [ ] Add performance monitoring
- [ ] Create migration scripts

### **Testing**
- [ ] Performance benchmarks før/efter
- [ ] Data integrity validation
- [ ] Query routing correctness tests
- [ ] Auto-sync functionality tests
- [ ] User acceptance testing

---

*Database Architecture Plan: December 2024*  
*Status: 🚀 READY FOR IMPLEMENTATION*  
*Expected Performance Gain: 5-10x for common queries*  
*Implementation Time: 2-3 uger* 