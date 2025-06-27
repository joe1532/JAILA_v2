# 🗄️ MULTI-VERSION DATABASE STRATEGI - BRAINSTORM
**Effektiv håndtering af flere versioner af samme lov i Weaviate**

---

## 🎯 **PROBLEM STATEMENT**

**Udfordring**: Håndtere flere versioner af samme lov effektivt
- **Eksempel**: 5 versioner af Ligningsloven, 3 versioner af Kildeskatteloven
- **Krav**: Hurtig søgning, version sammenligning, temporal reasoning

## 💡 **STRATEGI ALTERNATIVER**

### **🏆 ANBEFALET: HYBRID THREE-TIER APPROACH**

```
TIER 1: Hot Data (Current Versions Only)
├── LigningslovenCurrent/           # KUN aktuel version - PERFORMANCE
├── KildeskattelovenCurrent/        # KUN aktuel version - PERFORMANCE
└── [Law]Current/                   # Pattern for alle love

TIER 2: Complete Historical Data  
├── LigningslovenDocument/          # ALLE versioner - COMPLETENESS  
├── KildeskattelovenDocument/       # ALLE versioner - COMPLETENESS
└── [Law]Document/                  # Pattern for alle love

TIER 3: Graph Relations (Version-Specific)
├── LigningslovenGraph_2025/        # Nyeste graph struktur
├── LigningslovenGraph_2024/        # Forrige graph struktur  
└── CrossLawRelations/              # Version-aware cross-law links
```

### **✅ FORDELE VED HYBRID APPROACH:**
1. **🚀 Performance**: 90% af queries går til Current (hurtig)
2. **📚 Completeness**: Historiske data tilgængelig ved behov
3. **🔄 Flexibility**: Nem migration mellem versioner
4. **💾 Storage Efficiency**: Hot data optimeret, cold data komprimeret

---

## 🔧 **DETAILED IMPLEMENTATION**

### **1. CURRENT-TIER KLASSER (Performance Optimized)**

```json
{
  "class": "LigningslovenCurrent",
  "description": "ONLY current version - optimized for speed",
  "auto_update": true,
  "properties": [
    {
      "name": "text",
      "dataType": ["text"],
      "indexInverted": true
    },
    {
      "name": "chunk_id", 
      "dataType": ["string"],
      "indexInverted": true
    },
    {
      "name": "effective_from",
      "dataType": ["string"],
      "description": "ALWAYS current version date"
    },
    {
      "name": "is_current_version",
      "dataType": ["boolean"],
      "description": "ALWAYS true in this class"
    }
  ]
}
```

**Query Strategy:**
```python
# 90% af queries - super hurtig
result = client.query.get("LigningslovenCurrent") \
    .with_near_text({"concepts": [query]}) \
    .with_limit(5)
```

### **2. COMPLETE-TIER KLASSER (Historical Completeness)**

```json
{
  "class": "LigningslovenDocument", 
  "description": "ALL versions with full temporal support",
  "properties": [
    {
      "name": "law_version",
      "dataType": ["string"],
      "indexInverted": true,
      "description": "LBK_172_2025, LBK_149_2024, etc."
    },
    {
      "name": "effective_from",
      "dataType": ["string"], 
      "indexInverted": true
    },
    {
      "name": "effective_to",
      "dataType": ["string"],
      "indexInverted": true
    },
    {
      "name": "version_priority",
      "dataType": ["int"],
      "indexInverted": true,
      "description": "20250411, 20240315, etc."
    },
    {
      "name": "supersedes_versions",
      "dataType": ["string[]"],
      "description": "Which versions this replaces"
    }
  ]
}
```

**Temporal Query Strategy:**
```python
# Historical queries - mere kompleks men komplet
def get_version_at_date(target_date: str, law: str):
    return client.query.get(f"{law}Document") \
        .with_where({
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
                }
            ]
        }) \
        .with_sort([{"path": ["version_priority"], "order": "desc"}]) \
        .with_limit(limit)
```

### **3. GRAPH-TIER (Relationel Struktur)**

```python
# Version-aware graph classes
LigningslovenGraph_2025    # Aktuel struktur
LigningslovenGraph_2024    # Historisk struktur
CrossLawRelations_2025     # Current cross-law relations
```

---

## 🚀 **AUTO-UPDATE STRATEGY**

### **Current-Tier Auto-Sync**
```python
class CurrentVersionManager:
    def update_current_version(self, law_name: str, new_version_data):
        """
        1. Delete all objects in [Law]Current class
        2. Upload new version chunks to [Law]Current  
        3. Update metadata pointers
        4. Verify consistency
        """
        current_class = f"{law_name}Current"
        
        # 1. Clear current
        self.clear_class(current_class)
        
        # 2. Upload new current version
        self.upload_chunks(new_version_data, current_class)
        
        # 3. Update pointers
        self.update_version_pointers(law_name, new_version_data["law_version"])
        
        # 4. Verify
        self.verify_consistency(current_class)
```

### **Historical Preservation**
```python
def add_new_version(self, law_name: str, new_version_data):
    """
    1. Add to complete historical class
    2. Update supersedes_versions relationships  
    3. Mark previous version as non-current
    4. Update current tier
    """
    complete_class = f"{law_name}Document"
    
    # Historical preservation
    self.upload_chunks(new_version_data, complete_class)
    
    # Update relationships
    self.update_version_relationships(law_name, new_version_data)
    
    # Refresh current tier
    self.update_current_version(law_name, new_version_data)
```

---

## 📊 **QUERY ROUTING STRATEGY**

### **Intelligent Query Router**
```python
class MultiVersionQueryRouter:
    def route_query(self, query: str, target_date: str = None, 
                   law_version: str = None) -> str:
        """
        Smart routing based on query type
        """
        
        # Route 1: Current version (90% of queries)
        if not target_date and not law_version:
            return self.query_current_tier(query)
        
        # Route 2: Historical lookup
        elif target_date:
            return self.query_temporal(query, target_date)
            
        # Route 3: Specific version
        elif law_version:
            return self.query_specific_version(query, law_version)
    
    def query_current_tier(self, query: str):
        """Super fast current version queries"""
        law = self.detect_law_from_query(query)
        return self.search(f"{law}Current", query)
    
    def query_temporal(self, query: str, target_date: str):
        """Historical point-in-time queries"""
        law = self.detect_law_from_query(query)
        return self.temporal_search(f"{law}Document", query, target_date)
```

---

## 🎯 **STORAGE OPTIMIZATION**

### **Compression Strategy**
```python
# Current Tier: Full indexing for speed
"LigningslovenCurrent": {
    "vectorizer": "text2vec-openai",
    "indexInverted": True,     # Full text search
    "indexInverted": True,     # All fields indexed
}

# Historical Tier: Selective indexing
"LigningslovenDocument": {
    "vectorizer": "text2vec-openai", 
    "indexInverted": {
        "text": True,              # Content searchable
        "law_version": True,      # Version filtering
        "effective_from": True,   # Temporal filtering
        "chunk_id": False,        # Ikke nødvendig for historical
    }
}
```

### **Lifecycle Management**
```python
class VersionLifecycleManager:
    def archive_old_versions(self, law_name: str, keep_versions: int = 5):
        """
        1. Identify versions older than keep_versions
        2. Move to archive storage (compressed)
        3. Update pointers
        4. Clean up relations
        """
        pass
    
    def restore_archived_version(self, law_name: str, version: str):
        """
        Bring back archived version for analysis
        """
        pass
```

---

## 🔄 **MIGRATION PATH**

### **Phase 1: Setup Hybrid Structure**
```bash
# 1. Create Current-tier classes
python setup_current_tier.py

# 2. Migrate latest versions to Current tier  
python migrate_to_current_tier.py

# 3. Verify performance improvement
python benchmark_current_vs_complete.py
```

### **Phase 2: Historical Data Migration**
```bash
# 1. Setup Complete-tier classes
python setup_complete_tier.py

# 2. Migrate all historical versions
python migrate_historical_versions.py

# 3. Setup version relationships
python setup_version_relationships.py
```

### **Phase 3: Query Router Implementation**
```bash
# 1. Implement intelligent router
python implement_query_router.py

# 2. Update all retrieval classes
python update_retrievers.py

# 3. Test end-to-end functionality
python test_multi_version_system.py
```

---

## 📈 **EXPECTED PERFORMANCE GAINS**

### **Current-Tier Benefits**
```
Query Speed Improvement:
├── Simple queries: 5x faster (200ms → 40ms)
├── Semantic search: 3x faster (500ms → 150ms)  
├── Graph queries: 2x faster (300ms → 150ms)
└── Memory usage: 60% reduction for hot queries
```

### **Storage Efficiency**
```
Storage Optimization:
├── Current data: Highly optimized (20% of total)
├── Historical data: Moderately indexed (80% of total)
├── Archive data: Compressed (future)
└── Total reduction: 30-40% index overhead
```

---

## 🧪 **TESTING STRATEGY**

### **1. Performance Benchmarks**
```python
# Test current vs complete tier performance
benchmark_results = {
    "current_tier_avg_ms": 45,
    "complete_tier_avg_ms": 180, 
    "improvement_factor": 4.0
}
```

### **2. Temporal Accuracy Tests**
```python
# Verify temporal queries return correct versions
temporal_tests = [
    {"query": "§16A", "date": "2024-01-01", "expected_version": "LBK_149_2024"},
    {"query": "§16A", "date": "2025-05-01", "expected_version": "LBK_172_2025"},
]
```

### **3. Version Consistency Tests**  
```python
# Ensure version relationships are correct
consistency_tests = [
    "supersedes_versions_bidirectional",
    "effective_date_continuity", 
    "no_overlapping_versions",
    "current_tier_matches_latest_complete"
]
```

---

## 🎯 **IMPLEMENTATION PRIORITIES**

### **✅ HIGH PRIORITY**
1. **Current-Tier Setup**: Få 90% af queries til at køre hurtigere
2. **Query Router**: Intelligent routing mellem tiers
3. **Auto-Update Mechanism**: Nem migration til nye versioner

### **📋 MEDIUM PRIORITY** 
4. **Complete-Tier Historical Data**: Fuld temporal support
5. **Version Relationship Management**: Supersedes tracking
6. **Graph Version Sync**: Keep graph aligned with chunks

### **🔮 LOW PRIORITY**
7. **Archive System**: Compression af meget gamle versioner
8. **Advanced Analytics**: Version diff analysis
9. **Predictive Caching**: Forudsig hvilke versioner der skal caches

---

*Strategi udviklet: December 2024*  
*Status: 💡 BRAINSTORM - Klar til implementation*  
*Estimeret development tid: 2-3 uger for Phase 1-2* 