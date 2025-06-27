# 🔗 VERSION-SPECIFIC GRAPH STRATEGY
**Effektiv håndtering af graph strukturer for hver version af loven**

---

## 🎯 **PROBLEM & SOLUTION**

**Problem**: Forskellige versioner af samme lov har forskellige strukturer
- **§16A** kan være tilføjet i 2024 version
- **Relationer** kan ændre sig mellem versioner  
- **Cross-references** kan være forskellige

**Solution**: Version-aware graph architecture med automatisk synkronisering

---

## 🏗️ **ARKITEKTUR DESIGN**

### **ANBEFALET: HYBRID GRAPH VERSIONING**

```
GRAPH TIER STRUCTURE:
├── Hot Graphs (Current Version Only)
│   ├── LigningslovenGraphCurrent/      # Aktuel graph - PERFORMANCE
│   └── KildeskattelovenGraphCurrent/   # Aktuel graph - PERFORMANCE
├── Historical Graphs (All Versions)  
│   ├── LigningslovenGraph/             # ALLE versioner - COMPLETENESS
│   └── KildeskattelovenGraph/          # ALLE versioner - COMPLETENESS
└── Cross-Law Relations (Version-Aware)
    ├── CrossLawRelations_2025/         # Current cross-law relations
    └── CrossLawRelations_Historical/   # All historical relations
```

---

## 🔧 **DETAILED IMPLEMENTATION**

### **1. Version-Aware Graph Schema**

```json
{
  "class": "LigningslovenGraph",
  "description": "All versions of Ligningsloven graph structure",
  "properties": [
    {
      "name": "chunk_id",
      "dataType": ["string"],
      "description": "§2, §16A, afsnit_ii, etc."
    },
    {
      "name": "text",
      "dataType": ["text"],
      "description": "Legal text content"
    },
    {
      "name": "law_version", 
      "dataType": ["string"],
      "indexInverted": true,
      "description": "LBK_172_2025, LBK_149_2024, LBK_120_2023"
    },
    {
      "name": "effective_from",
      "dataType": ["string"],
      "indexInverted": true,
      "description": "2025-04-11, 2024-03-15, 2023-01-01"
    },
    {
      "name": "effective_to",
      "dataType": ["string"], 
      "indexInverted": true,
      "description": "2026-03-31, 2025-04-10, 2024-03-14"
    },
    {
      "name": "version_priority",
      "dataType": ["int"],
      "indexInverted": true,
      "description": "20250411, 20240315, 20230101"
    },
    {
      "name": "is_current_version",
      "dataType": ["boolean"],
      "indexInverted": true,
      "description": "true for current, false for historical"
    },
    {
      "name": "graph_changes",
      "dataType": ["text"],
      "description": "JSON describing changes from previous version"
    },
    {
      "name": "relations",
      "dataType": ["text"],
      "description": "JSON with outgoing/incoming relations FOR THIS VERSION"
    },
    {
      "name": "entity_type",
      "dataType": ["string"],
      "description": "afsnit, kapitel, paragraf, stykke"
    },
    {
      "name": "centrality_score",
      "dataType": ["number"],
      "description": "Centrality score for this version"
    }
  ]
}
```

### **2. Current Graph Schema (Performance)**

```json
{
  "class": "LigningslovenGraphCurrent", 
  "description": "ONLY current version - optimized for speed",
  "properties": [
    {
      "name": "chunk_id",
      "dataType": ["string"],
      "indexInverted": true
    },
    {
      "name": "text", 
      "dataType": ["text"],
      "indexInverted": true
    },
    {
      "name": "effective_from",
      "dataType": ["string"],
      "description": "ALWAYS current version date"
    },
    {
      "name": "relations",
      "dataType": ["text"],
      "description": "Current version relations only"
    },
    {
      "name": "entity_type",
      "dataType": ["string"],
      "indexInverted": true
    },
    {
      "name": "centrality_score", 
      "dataType": ["number"],
      "indexInverted": true
    },
    {
      "name": "is_current_version",
      "dataType": ["boolean"],
      "description": "ALWAYS true"
    }
  ]
}
```

---

## 🚀 **GRAPH VERSION MANAGER**

### **Core Implementation**

```python
class GraphVersionManager:
    def __init__(self, client):
        self.client = client
        self.version_cache = {}
        
    def upload_new_graph_version(self, law_name: str, graph_data: dict, 
                                version_info: dict):
        """
        Upload new graph version with automatic version management
        
        Args:
            law_name: "ligningsloven", "kildeskatteloven" 
            graph_data: Graph entities and relations
            version_info: {
                "law_version": "LBK_172_2025",
                "effective_from": "2025-04-11", 
                "effective_to": "",
                "version_priority": 20250411
            }
        """
        
        # 1. Process graph entities with version info
        versioned_entities = self._add_version_metadata(graph_data, version_info)
        
        # 2. Upload to complete historical class
        complete_class = f"{law_name.title()}Graph"
        self._upload_to_class(versioned_entities, complete_class)
        
        # 3. Update current version class
        current_class = f"{law_name.title()}GraphCurrent"
        self._update_current_graph(versioned_entities, current_class)
        
        # 4. Update version relationships
        self._update_graph_version_relationships(law_name, version_info)
        
        # 5. Sync with chunk database
        self._sync_graph_with_chunks(law_name, version_info)
        
        return True
    
    def _add_version_metadata(self, graph_data: dict, version_info: dict):
        """Add version metadata to all graph entities"""
        versioned_entities = []
        
        for entity in graph_data.get("entities", []):
            # Add version information to each entity
            entity.update({
                "law_version": version_info["law_version"],
                "effective_from": version_info["effective_from"], 
                "effective_to": version_info.get("effective_to", ""),
                "version_priority": version_info["version_priority"],
                "is_current_version": version_info.get("is_current_version", True)
            })
            
            # Add version-specific relations
            if "relations" in entity:
                entity["relations"] = self._version_aware_relations(
                    entity["relations"], version_info
                )
            
            versioned_entities.append(entity)
            
        return versioned_entities
    
    def _version_aware_relations(self, relations: dict, version_info: dict):
        """Make relations version-aware"""
        if isinstance(relations, str):
            relations = json.loads(relations)
            
        # Add version context to all relations
        for relation_type in ["outgoing", "incoming", "bidirectional"]:
            if relation_type in relations:
                for relation in relations[relation_type]:
                    relation["source_version"] = version_info["law_version"]
                    relation["effective_from"] = version_info["effective_from"]
                    
        return json.dumps(relations, ensure_ascii=False)
    
    def get_graph_at_date(self, law_name: str, target_date: str):
        """Get graph structure as it was at specific date"""
        
        complete_class = f"{law_name.title()}Graph"
        
        result = self.client.query.get(complete_class, [
            "chunk_id", "text", "law_version", "effective_from", 
            "effective_to", "relations", "entity_type"
        ]).with_where({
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
        }).with_sort([{
            "path": ["version_priority"],
            "order": "desc"
        }]).do()
        
        if result["data"]["Get"][complete_class]:
            return self._reconstruct_graph_structure(result["data"]["Get"][complete_class])
        
        return None
    
    def compare_graph_versions(self, law_name: str, version1: str, version2: str):
        """Compare graph structures between two versions"""
        
        complete_class = f"{law_name.title()}Graph"
        
        # Get both versions
        v1_entities = self._get_graph_version(complete_class, version1)
        v2_entities = self._get_graph_version(complete_class, version2)
        
        # Analyze differences
        differences = self._analyze_graph_differences(v1_entities, v2_entities)
        
        return {
            "version1": version1,
            "version2": version2, 
            "added_entities": differences["added"],
            "removed_entities": differences["removed"],
            "modified_entities": differences["modified"],
            "changed_relations": differences["relations"],
            "summary": differences["summary"]
        }
```

---

## 🔄 **AUTOMATIC GRAPH-CHUNK SYNCHRONIZATION**

### **Sync Strategy**

```python
class GraphChunkSynchronizer:
    def __init__(self, graph_manager, chunk_manager):
        self.graph_manager = graph_manager
        self.chunk_manager = chunk_manager
        
    def sync_new_version(self, law_name: str, version_info: dict):
        """
        Automatically sync graph and chunk versions
        """
        
        # 1. Detect structural changes from chunks
        chunk_structure = self._analyze_chunk_structure(law_name, version_info)
        
        # 2. Generate graph entities from chunk structure
        auto_graph_entities = self._generate_graph_from_chunks(chunk_structure)
        
        # 3. Merge with existing graph if available
        existing_graph = self._get_previous_graph_version(law_name)
        if existing_graph:
            merged_graph = self._merge_graph_versions(existing_graph, auto_graph_entities)
        else:
            merged_graph = auto_graph_entities
            
        # 4. Upload merged graph
        self.graph_manager.upload_new_graph_version(law_name, merged_graph, version_info)
        
        # 5. Verify graph-chunk consistency
        self._verify_graph_chunk_consistency(law_name, version_info)
        
    def _analyze_chunk_structure(self, law_name: str, version_info: dict):
        """Analyze chunk structure to identify graph entities"""
        
        chunks = self.chunk_manager.get_chunks_by_version(law_name, version_info["law_version"])
        
        structure = {
            "paragraphs": set(),
            "sections": set(),
            "chapters": set(),
            "relations": []
        }
        
        for chunk in chunks:
            # Extract structural elements
            if chunk.get("paragraph"):
                structure["paragraphs"].add(chunk["paragraph"])
            if chunk.get("section"):
                structure["sections"].add(chunk["section"])
                
            # Detect relations from text
            detected_relations = self._detect_relations_from_text(chunk)
            structure["relations"].extend(detected_relations)
            
        return structure
    
    def _detect_relations_from_text(self, chunk):
        """Detect relations from chunk text using regex patterns"""
        relations = []
        text = chunk.get("text", "")
        
        # Common relation patterns
        patterns = {
            "REFERENCE": r"jf\.\s*§\s*(\d+[A-Za-z]*)",
            "BETINGELSE": r"såfremt.*?§\s*(\d+[A-Za-z]*)",
            "UNDTAGELSE": r"bortset fra.*?§\s*(\d+[A-Za-z]*)",
            "BEREGNING": r"beregnes efter.*?§\s*(\d+[A-Za-z]*)"
        }
        
        for relation_type, pattern in patterns.items():
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                target_paragraph = f"§ {match.group(1)}"
                relations.append({
                    "from_entity": chunk.get("paragraph", ""),
                    "to_entity": target_paragraph,
                    "relation_type": relation_type,
                    "source_text": match.group(0),
                    "confidence": 0.8
                })
                
        return relations
```

---

## 📊 **GRAPH VERSION ANALYTICS**

### **Version Evolution Tracking**

```python
class GraphVersionAnalytics:
    def get_graph_evolution(self, law_name: str):
        """Analyze how graph structure evolved over time"""
        
        complete_class = f"{law_name.title()}Graph"
        
        # Get all versions ordered by date
        versions = self.client.query.get(complete_class, [
            "law_version", "effective_from", "chunk_id", "relations"
        ]).with_where({
            "path": ["entity_type"],
            "operator": "Equal", 
            "valueString": "paragraf"  # Focus on paragraph-level changes
        }).with_sort([{
            "path": ["effective_from"],
            "order": "asc"
        }]).do()
        
        evolution = {
            "versions": [],
            "entity_evolution": {},
            "relation_evolution": {},
            "complexity_trend": []
        }
        
        previous_version = None
        for version_data in self._group_by_version(versions):
            version_info = self._analyze_version_changes(version_data, previous_version)
            evolution["versions"].append(version_info)
            previous_version = version_data
            
        return evolution
    
    def get_version_statistics(self, law_name: str, version: str):
        """Get detailed statistics for a specific graph version"""
        
        complete_class = f"{law_name.title()}Graph"
        
        entities = self.client.query.get(complete_class, [
            "chunk_id", "entity_type", "relations", "centrality_score"
        ]).with_where({
            "path": ["law_version"],
            "operator": "Equal",
            "valueString": version
        }).do()
        
        if not entities["data"]["Get"][complete_class]:
            return None
            
        entities_data = entities["data"]["Get"][complete_class]
        
        # Calculate statistics
        stats = {
            "version": version,
            "total_entities": len(entities_data),
            "entity_distribution": self._count_entity_types(entities_data),
            "total_relations": self._count_total_relations(entities_data),
            "relation_distribution": self._count_relation_types(entities_data),
            "complexity_score": self._calculate_complexity_score(entities_data),
            "central_nodes": self._find_central_nodes(entities_data),
            "isolated_nodes": self._find_isolated_nodes(entities_data)
        }
        
        return stats
```

---

## 🎯 **QUERY STRATEGIES FOR VERSION-AWARE GRAPHS**

### **Smart Graph Routing**

```python
class VersionAwareGraphRetriever:
    def __init__(self, graph_version_manager):
        self.graph_manager = graph_version_manager
        
    def retrieve_with_version_context(self, query: str, target_date: str = None, 
                                    law_version: str = None):
        """
        Retrieve from graph with version awareness
        """
        
        law_name = self._detect_law_from_query(query)
        
        # Route 1: Current version (fast)
        if not target_date and not law_version:
            return self._query_current_graph(law_name, query)
            
        # Route 2: Historical point-in-time  
        elif target_date:
            return self._query_historical_graph(law_name, query, target_date)
            
        # Route 3: Specific version
        elif law_version:
            return self._query_specific_graph_version(law_name, query, law_version)
    
    def _query_current_graph(self, law_name: str, query: str):
        """Query current graph version for performance"""
        
        current_class = f"{law_name.title()}GraphCurrent"
        
        result = self.client.query.get(current_class, [
            "chunk_id", "text", "relations", "entity_type", "centrality_score"
        ]).with_near_text({
            "concepts": [query]
        }).with_limit(10).do()
        
        return self._process_graph_results(result, is_current=True)
    
    def _query_historical_graph(self, law_name: str, query: str, target_date: str):
        """Query graph as it existed at specific date"""
        
        # Get graph structure at target date
        historical_graph = self.graph_manager.get_graph_at_date(law_name, target_date)
        
        if not historical_graph:
            # Fallback to nearest available version
            return self._fallback_to_nearest_version(law_name, query, target_date)
            
        # Search within historical graph structure
        return self._search_in_graph_structure(historical_graph, query)
```

---

## 🧪 **TESTING & VALIDATION**

### **Version Consistency Tests**

```python
def test_graph_version_consistency():
    """Test that graph versions are consistent with chunk versions"""
    
    tests = [
        {
            "law": "ligningsloven",
            "version": "LBK_172_2025", 
            "test_entity": "§ 16A",
            "expected_relations": ["§ 2", "§ 15Q"]
        },
        {
            "law": "ligningsloven", 
            "version": "LBK_149_2024",
            "test_entity": "§ 16",
            "expected_relations": ["§ 2", "§ 15P"]  # Different in older version
        }
    ]
    
    for test in tests:
        # Verify graph entity exists in specified version
        graph_entity = get_graph_entity(test["law"], test["version"], test["test_entity"])
        assert graph_entity is not None
        
        # Verify relations match expected
        relations = extract_relations(graph_entity)
        assert set(relations) == set(test["expected_relations"])
        
        # Verify consistency with chunk data
        chunk_entity = get_chunk_entity(test["law"], test["version"], test["test_entity"])
        assert chunk_entity is not None
        assert graph_entity["effective_from"] == chunk_entity["effective_from"]
```

---

## 📈 **PERFORMANCE OPTIMIZATIONS**

### **Caching Strategy**

```python
class GraphVersionCache:
    def __init__(self):
        self.current_graphs = {}      # Hot cache for current versions
        self.version_metadata = {}    # Metadata cache
        self.relation_cache = {}      # Frequently accessed relations
        
    def get_current_graph(self, law_name: str):
        """Get current graph from cache or database"""
        
        cache_key = f"{law_name}_current"
        
        if cache_key not in self.current_graphs:
            # Load from database
            self.current_graphs[cache_key] = self._load_current_graph(law_name)
            
        return self.current_graphs[cache_key]
    
    def invalidate_cache(self, law_name: str, version: str = None):
        """Invalidate cache when new version is uploaded"""
        
        if version:
            # Invalidate specific version
            cache_keys = [k for k in self.current_graphs.keys() if k.startswith(f"{law_name}_{version}")]
        else:
            # Invalidate all for this law
            cache_keys = [k for k in self.current_graphs.keys() if k.startswith(law_name)]
            
        for key in cache_keys:
            del self.current_graphs[key]
```

---

## 🎯 **IMPLEMENTATION ROADMAP**

### **Phase 1: Graph Version Infrastructure (1 uge)**
1. ✅ Create version-aware graph schemas
2. ✅ Implement GraphVersionManager  
3. ✅ Setup current vs complete graph classes
4. ✅ Test basic version upload/retrieval

### **Phase 2: Graph-Chunk Synchronization (1 uge)**
1. ✅ Implement GraphChunkSynchronizer
2. ✅ Auto-detection of structural changes
3. ✅ Relation extraction from chunk text
4. ✅ Consistency validation

### **Phase 3: Version-Aware Retrieval (3 dage)**  
1. ✅ Implement VersionAwareGraphRetriever
2. ✅ Smart routing between current/historical
3. ✅ Performance optimization with caching
4. ✅ Integration with existing RAG system

### **Phase 4: Analytics & Monitoring (2 dage)**
1. ✅ Graph evolution tracking
2. ✅ Version comparison tools
3. ✅ Performance monitoring
4. ✅ Automated testing suite

---

*Strategi udviklet: December 2024*  
*Status: 💡 DETAILED PLAN - Klar til implementation*  
*Estimeret udvikling: 2-3 uger for komplet system* 