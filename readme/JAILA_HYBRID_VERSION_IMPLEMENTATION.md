# 🚀 JAILA HYBRID MULTI-VERSION IMPLEMENTATION PLAN
**Praktisk integration af hybrid version-strategi i JAILA hovedprogram**

---

## 🎯 **NUVÆRENDE JAILA ARKITEKTUR**

```
main.py (1249 lines)
├── SimpleRAG initialization
├── MultihopRAG initialization  
├── EnhancedMultihopRAG initialization
├── TemporalRetriever initialization ✅ (EKSISTERER)
├── ComplexityDetector initialization
└── Query routing system
```

**✅ GOD NYHED**: TemporalRetriever er **allerede implementeret** i JAILA!

---

## 🔧 **HVAD SKAL TILFØJES TIL JAILA**

### **1. HYBRID VERSION MANAGER**

```python
# Tilføj til main.py efter line 67
try:
    from core.retrieval.hybrid_version_manager import HybridVersionManager
    from core.retrieval.graph_version_manager import GraphVersionManager
    
    # Initialize Hybrid Version System
    hybrid_manager = HybridVersionManager(client)
    graph_version_manager = GraphVersionManager(client)
    
    print("✅ Hybrid Version System klar til brug")
    hybrid_available = True
except Exception as e:
    print(f"⚠️ Hybrid Version System ikke tilgængelig: {e}")
    hybrid_available = False
```

### **2. NYE KOMMANDOER TIL JAILA**

```python
# Tilføj til kommando parsing (after line 97)
elif query.startswith('/upload-version '):
    if hybrid_available:
        handle_version_upload(query[16:], hybrid_manager)
    else:
        print("❌ Hybrid Version System ikke tilgængelig")

elif query.startswith('/auto-sync '):
    if hybrid_available:
        handle_auto_sync(query[11:], hybrid_manager, graph_version_manager)
    else:
        print("❌ Hybrid Version System ikke tilgængelig")

elif query.startswith('/version-status'):
    if hybrid_available:
        show_version_status(hybrid_manager)
    else:
        print("❌ Hybrid Version System ikke tilgængelig")
```

### **3. INTELLIGENT QUERY ROUTING OPDATERING**

```python
# Opdater route_query() function (line 237)
def route_query(query: str, rag, multihop_rag, enhanced_multihop_rag, 
                complexity_detector, temporal_retriever, hybrid_manager,
                multihop_available: bool, enhanced_multihop_available: bool, 
                complexity_available: bool, hybrid_available: bool):
    """
    Enhanced routing med version-awareness
    """
    
    # 1. Detect version-specific queries
    if hybrid_available and is_version_specific_query(query):
        return perform_hybrid_version_query(query, hybrid_manager, temporal_retriever)
    
    # 2. Standard routing (existing logic)
    # ... existing routing logic
```

---

## 🏗️ **NYE CORE MODULER**

### **1. HybridVersionManager (`core/retrieval/hybrid_version_manager.py`)**

```python
class HybridVersionManager:
    """
    Manages hybrid Current/Complete tier strategy
    """
    
    def __init__(self, weaviate_client):
        self.client = weaviate_client
        self.current_classes = {
            "ligningsloven": "LigningslovenCurrent",
            "kildeskatteloven": "KildeskattelovenCurrent", 
            # Add more as needed
        }
        self.complete_classes = {
            "ligningsloven": "LigningslovenDocument",
            "kildeskatteloven": "KildeskattelovenDocument",
        }
        
    def upload_new_version(self, law_name: str, chunks_file: str, 
                          graph_file: str = None):
        """
        Upload new version with automatic Current/Complete tier management
        
        Process:
        1. Upload to Complete tier (all versions)
        2. Update Current tier (replace with newest)
        3. Sync graph if provided
        4. Update version metadata
        """
        
        # Load chunk data
        chunks = self._load_chunks_from_file(chunks_file)
        version_info = self._extract_version_info(chunks[0])
        
        print(f"📤 Uploading {law_name} version {version_info['law_version']}...")
        
        # 1. Upload to Complete tier
        complete_class = self.complete_classes[law_name]
        self._upload_to_complete_tier(chunks, complete_class)
        print(f"✅ Uploaded to {complete_class}")
        
        # 2. Update Current tier
        current_class = self.current_classes[law_name]
        self._replace_current_tier(chunks, current_class, version_info)
        print(f"✅ Updated {current_class}")
        
        # 3. Sync graph if provided
        if graph_file:
            from core.retrieval.graph_version_manager import GraphVersionManager
            graph_manager = GraphVersionManager(self.client)
            graph_manager.sync_with_chunks(law_name, chunks, version_info)
            print(f"✅ Graph synced")
        
        # 4. Update metadata
        self._update_version_metadata(law_name, version_info)
        print(f"✅ Version metadata updated")
        
        return {
            "status": "success",
            "law_name": law_name,
            "version": version_info["law_version"],
            "chunks_uploaded": len(chunks),
            "effective_from": version_info["effective_from"]
        }
    
    def smart_query(self, query: str, target_date: str = None, 
                   law_version: str = None):
        """
        Smart routing between Current and Complete tiers
        """
        
        law_name = self._detect_law_from_query(query)
        
        # Route 1: Current version (90% of queries) - FAST
        if not target_date and not law_version:
            current_class = self.current_classes.get(law_name)
            if current_class:
                return self._query_current_tier(current_class, query)
        
        # Route 2: Historical/Specific version - COMPLETE
        complete_class = self.complete_classes.get(law_name)
        if complete_class:
            return self._query_complete_tier(complete_class, query, target_date, law_version)
        
        # Fallback
        return self._fallback_query(query)
```

### **2. GraphVersionManager (`core/retrieval/graph_version_manager.py`)**

```python
class GraphVersionManager:
    """
    Manages version-specific graph structures
    """
    
    def __init__(self, weaviate_client):
        self.client = weaviate_client
        self.graph_classes = {
            "ligningsloven": {
                "current": "LigningslovenGraphCurrent",
                "complete": "LigningslovenGraph"
            },
            "kildeskatteloven": {
                "current": "KildeskattelovenGraphCurrent", 
                "complete": "KildeskattelovenGraph"
            }
        }
    
    def sync_with_chunks(self, law_name: str, chunks: list, version_info: dict):
        """
        Auto-generate graph from chunks and sync with version tiers
        """
        
        # 1. Analyze chunk structure
        structure = self._analyze_chunk_structure(chunks)
        
        # 2. Generate graph entities
        graph_entities = self._generate_graph_entities(structure, version_info)
        
        # 3. Upload to Complete tier
        complete_class = self.graph_classes[law_name]["complete"]
        self._upload_graph_entities(graph_entities, complete_class)
        
        # 4. Update Current tier
        current_class = self.graph_classes[law_name]["current"]
        self._replace_current_graph(graph_entities, current_class)
        
        return len(graph_entities)
    
    def _analyze_chunk_structure(self, chunks: list):
        """Extract graph structure from chunks"""
        structure = {
            "paragraphs": set(),
            "relations": [],
            "sections": set()
        }
        
        for chunk in chunks:
            # Extract entities
            if chunk.get("paragraph"):
                structure["paragraphs"].add(chunk["paragraph"])
            
            # Extract relations using regex
            relations = self._extract_relations_from_text(chunk)
            structure["relations"].extend(relations)
            
        return structure
```

---

## 🎯 **JAILA KOMMANDO UDVIDELSER**

### **NYE KOMMANDOER**

```bash
# Version management
/upload-version ligningsloven "chunks.jsonl" "graph.json"
/auto-sync ligningsloven  
/version-status

# Enhanced temporal queries 
/temporal-hybrid "§16A personalegoder" --date 2024-01-01
/version-compare ligningsloven LBK_172_2025 LBK_149_2024

# Graph version queries
/graph-version ligningsloven 2025 "§16A relationer"
/graph-evolution ligningsloven --show-changes
```

### **OPDATERET HJÆLP MENU**

```python
def show_help(multihop_available, hybrid_available):
    print("🛠️  JAILA RAG KOMMANDOER:")
    print("=" * 40)
    print("📊 STANDARD SØGNING:")
    print("• /search <query>       - Kun søgning uden LLM")
    print("• /debug <query>        - Debug mode")
    
    if multihop_available:
        print("\n🔗 MULTI-HOP REASONING:")
        print("• /multihop <query>     - Multi-hop RAG")
        print("• /enhanced <query>     - Enhanced Multi-hop")
    
    print("\n🕐 TEMPORAL SØGNING:")
    print("• /temporal <query>     - Nyeste version")
    print("• /temporal <query> --date YYYY-MM-DD")
    print("• /version <query>      - Vis version info")
    print("• /compare <query> vs <v1> <v2>")
    print("• /history <§> <lov>    - Versionshistorik")
    
    if hybrid_available:
        print("\n🚀 HYBRID VERSION SYSTEM:")
        print("• /upload-version <lov> <chunks> [graph]")
        print("• /auto-sync <lov>      - Auto-sync chunks→graph")
        print("• /version-status       - Vis alle versioner")
        print("• /temporal-hybrid <query> - Smart tier routing")
        print("• /graph-version <lov> <år> <query>")
    
    print("\n📈 GRAPH SØGNING:")
    print("• /graph <query>        - Graph-baseret RAG")
    
    print("\n🎯 ANDRE:")
    print("• /help                 - Vis denne hjælp")
    print("• quit                  - Afslut")
```

---

## 🔄 **INTEGRATION WORKFLOW**

### **Step 1: Upload Ny Version (Fra Chunker)**

```bash
# 1. Process with chunker (as before)
cd "- gamle filer/chunker/lbkg/"
python chunkerlbkg.py input/Ligningsloven_2025.docx --use-llm

# 2. Upload til JAILA hybrid system
cd ../../../
python main.py "/upload-version ligningsloven output/Ligningsloven_2025_chunks.jsonl"
```

### **Step 2: Auto-Sync Graph (Automatic)**

```python
# JAILA automatically:
# 1. Analyzes chunk structure
# 2. Generates graph entities
# 3. Updates Current + Complete tiers
# 4. Maintains consistency
```

### **Step 3: Smart Query Routing (Automatic)**

```python
# User queries automatically route to optimal tier:

"§16A personalegoder"
→ Current tier (LigningslovenCurrent) - FAST

"§16A personalegoder på 1. januar 2024"  
→ Complete tier (LigningslovenDocument) - COMPLETE

"Sammenlign §16A mellem 2024 og 2025"
→ Complete tier with version comparison - ANALYTICAL
```

---

## 📊 **PERFORMANCE MONITORING**

### **Built-in Performance Tracking**

```python
# Add to JAILA startup
class PerformanceMonitor:
    def __init__(self):
        self.query_stats = {
            "current_tier": {"count": 0, "avg_time": 0},
            "complete_tier": {"count": 0, "avg_time": 0}, 
            "graph_queries": {"count": 0, "avg_time": 0}
        }
    
    def track_query(self, tier: str, execution_time: float):
        stats = self.query_stats[tier]
        stats["count"] += 1
        stats["avg_time"] = (stats["avg_time"] * (stats["count"] - 1) + execution_time) / stats["count"]
        
    def show_stats(self):
        print("\n📊 PERFORMANCE STATISTIK:")
        for tier, stats in self.query_stats.items():
            print(f"  {tier}: {stats['count']} queries, {stats['avg_time']:.2f}ms avg")
```

---

## 🧪 **TESTING STRATEGY**

### **Integration Tests for JAILA**

```python
def test_jaila_hybrid_integration():
    """Test complete JAILA hybrid workflow"""
    
    # 1. Test version upload
    result = subprocess.run([
        "python", "main.py", 
        "/upload-version", "ligningsloven", "test_chunks.jsonl"
    ], capture_output=True, text=True)
    assert "✅ Version metadata updated" in result.stdout
    
    # 2. Test smart routing
    queries = [
        ("§16A personalegoder", "current_tier"),
        ("§16A personalegoder --date 2024-01-01", "complete_tier"),
        ("/graph-version ligningsloven 2025 §16A", "graph_tier")
    ]
    
    for query, expected_tier in queries:
        result = subprocess.run([
            "python", "main.py", query
        ], capture_output=True, text=True)
        # Verify correct tier was used
        assert f"Using {expected_tier}" in result.stdout
```

---

## 🎯 **IMPLEMENTATION ROADMAP**

### **Phase 1: Core Integration (1 uge)**
1. ✅ Add HybridVersionManager to main.py
2. ✅ Add GraphVersionManager to main.py  
3. ✅ Update query routing system
4. ✅ Add new command parsing

### **Phase 2: Version Management (3 dage)**
1. ✅ Implement /upload-version command
2. ✅ Implement /auto-sync functionality
3. ✅ Add version status monitoring
4. ✅ Test complete workflow

### **Phase 3: Smart Query Enhancement (2 dage)**
1. ✅ Enhance temporal command integration
2. ✅ Add performance monitoring
3. ✅ Implement tier statistics
4. ✅ Add intelligent fallbacks

### **Phase 4: Testing & Polish (1 dag)**
1. ✅ Integration tests
2. ✅ Performance benchmarking
3. ✅ Documentation updates
4. ✅ Error handling improvements

---

## 📝 **KONKRET KODE ÆNDRINGER TIL MAIN.PY**

### **Tilføj efter line 67:**

```python
# Initialize Hybrid Version System
try:
    from core.retrieval.hybrid_version_manager import HybridVersionManager
    from core.retrieval.graph_version_manager import GraphVersionManager
    
    hybrid_manager = HybridVersionManager(client)
    graph_version_manager = GraphVersionManager(client)
    
    print("✅ Hybrid Version System klar til brug") 
    hybrid_available = True
except Exception as e:
    print(f"⚠️ Hybrid Version System ikke tilgængelig: {e}")
    hybrid_available = False
```

### **Opdater route_query() function (line 237):**

```python
def route_query(query: str, rag, multihop_rag, enhanced_multihop_rag, 
                complexity_detector, temporal_retriever, hybrid_manager,
                multihop_available, enhanced_multihop_available, 
                complexity_available, hybrid_available):
    
    # Version-specific query detection
    if hybrid_available and is_version_specific_query(query):
        return perform_hybrid_version_query(query, hybrid_manager, temporal_retriever)
    
    # Existing logic continues...
```

---

*Implementation Plan: December 2024*  
*Status: 🚀 READY FOR DEVELOPMENT*  
*Estimeret tid: 1-2 uger for komplet integration* 