# 🚀 Complete Guide: Upload Enhanced Graph to Weaviate

## Overview
This guide will help you upload your Enhanced Graph data (847 entities + 640 relations) to Weaviate for use with Enhanced Graph Retriever v2.

## Prerequisites ✅

### 1. Weaviate Running
```bash
# Start Weaviate locally
docker run -p 8080:8080 semitechnologies/weaviate:latest

# Or use your existing Weaviate instance
# Make sure it's accessible at http://localhost:8080
```

### 2. Required Files
- `MANUAL_ANALYSIS_GRAPH.md` (your graph data)
- Enhanced Graph Retriever v2 implementation 
- Weaviate connection setup

## Step-by-Step Upload Process 📋

### Step 1: Run the Upload Script
```bash
python upload_graph_to_weaviate.py
```

This will:
- ✅ Connect to Weaviate
- ✅ Create `EnhancedLegalDocument` schema
- ✅ Parse your graph data
- ✅ Upload entities with batch processing
- ✅ Verify upload success
- ✅ Test Enhanced Graph Retriever v2

### Step 2: Monitor Upload Progress
The script will show real-time progress:
```
🚀 ENHANCED GRAPH DATA UPLOAD TO WEAVIATE
============================================================
Step 1: Connecting to Weaviate...
✅ Connected to Weaviate: http://localhost:8080

Step 2: Creating EnhancedLegalDocument schema...
✅ Created EnhancedLegalDocument schema

Step 3: Parsing enhanced graph data...
📖 Parsing MANUAL_ANALYSIS_GRAPH.md
✅ Parsed 847 entities and 640 relations

Step 4: Uploading entities to Weaviate...
📤 Uploading 847 entities to Weaviate...
   📤 Uploaded 10/847 entities...
   📤 Uploaded 20/847 entities...
   ...
✅ Successfully uploaded 847 entities

Step 5: Verifying upload...
🔍 Verifying upload...
📊 Found 847 objects in Weaviate
🎯 Found 3 central nodes
   📍 §2_LL (§2) - score: 0.9
   📍 §15P_LL (§15P) - score: 0.8
   📍 §16_LL (§16) - score: 0.7

Step 6: Testing Enhanced Graph Retriever v2...
🧪 Testing Enhanced Graph Retriever v2...
🔍 Testing query: 'interesseforbindelse'
   📊 Found 5 results
   🎯 Top result: §2_LL (score: 0.895)

🎉 UPLOAD COMPLETED SUCCESSFULLY!
```

## Enhanced Schema Structure 📊

The script creates an optimized Weaviate schema:

```json
{
  "class": "EnhancedLegalDocument",
  "properties": [
    // Core identification
    {"name": "chunk_id", "dataType": ["text"]},
    {"name": "content", "dataType": ["text"]},
    {"name": "law_name", "dataType": ["text"]},
    
    // Legal structure (4-level granularity)
    {"name": "paragraph", "dataType": ["text"]},
    {"name": "stykke", "dataType": ["text"]},
    {"name": "nummer", "dataType": ["text"]},
    {"name": "litra", "dataType": ["text"]},
    {"name": "granularity_level", "dataType": ["int"]},
    
    // Graph metadata
    {"name": "centrality_score", "dataType": ["number"]},
    {"name": "is_central_node", "dataType": ["boolean"]},
    {"name": "outgoing_relations", "dataType": ["text[]"]},
    {"name": "incoming_relations", "dataType": ["text[]"]},
    {"name": "relation_types", "dataType": ["text[]"]},
    
    // Enhanced context
    {"name": "legal_context", "dataType": ["text"]},
    {"name": "complexity", "dataType": ["text"]},
    {"name": "parent_elements", "dataType": ["text[]"]},
    {"name": "gateway_entities", "dataType": ["text[]"]}
  ]
}
```

## Data Structure Examples 📝

### Central Node Entity
```json
{
  "chunk_id": "§2_LL",
  "content": "Ved skattepligtig indkomst forstås...",
  "law_name": "Ligningsloven",
  "paragraph": "2",
  "entity_type": "paragraph",
  "granularity_level": 1,
  "centrality_score": 0.9,
  "is_central_node": true,
  "relation_types": ["DEFINITION", "KOORDINATION", "REFERENCE"],
  "legal_context": "Central definition of taxable income",
  "complexity": "COMPLEX"
}
```

### Hierarchical Entity
```json
{
  "chunk_id": "§15P_stk2_LL",
  "content": "Ved værelsesudlejning kan fradrages...",
  "law_name": "Ligningsloven",
  "paragraph": "15P",
  "stykke": "2",
  "entity_type": "stykke",
  "granularity_level": 2,
  "parent_elements": ["§15P_LL"],
  "relation_types": ["BEREGNING", "UNDTAGELSE"],
  "legal_context": "Room rental deduction rules"
}
```

## Verification Commands 🔍

After upload, verify your data:

### 1. Check Total Count
```python
result = client.query.aggregate("EnhancedLegalDocument").with_meta_count().do()
count = result['data']['Aggregate']['EnhancedLegalDocument'][0]['meta']['count']
print(f"Total entities: {count}")
```

### 2. Find Central Nodes
```python
result = client.query\
    .get("EnhancedLegalDocument", ["chunk_id", "paragraph", "centrality_score"])\
    .with_where({"path": ["is_central_node"], "operator": "Equal", "valueBoolean": True})\
    .limit(10)\
    .do()
```

### 3. Test Semantic Search
```python
result = client.query\
    .get("EnhancedLegalDocument", ["chunk_id", "content", "paragraph"])\
    .with_near_text({"concepts": ["interesseforbindelse"]})\
    .with_limit(5)\
    .do()
```

## Testing Enhanced Graph Retriever v2 🧪

After successful upload, test the retriever:

```bash
python test_database_connection.py
```

Expected output:
```
🔗 Testing Database Connection
--------------------------------------------------
1. Attempting Weaviate connection...
INFO: ✅ Enhanced Graph Retriever v2 connected to database
INFO: 🎯 Cached 3 central nodes
   ✅ Database connection successful!
   
2. Testing basic search capability...
INFO: 🔍 Enhanced Graph Search v2: interesseforbindelse
INFO: ✅ Enhanced Graph Search completed: 5 results
   ✅ Search executed, found 5 results

📈 Overall: 4/4 tests passed (100%)
🚀 STATUS: Enhanced Graph Retriever v2 is FUNCTIONAL!
```

## Quality Benchmark Testing 🎯

Run the quality benchmark to compare performance:

```bash
python retrieval_quality_benchmark.py
```

This will test:
- ✅ Legal Accuracy (25% weight)
- ✅ Semantic Relevance (20% weight) 
- ✅ Completeness Score (15% weight)
- ✅ Citation Accuracy (15% weight)
- ✅ Answer Quality (10% weight)
- ✅ Contextual Understanding (8% weight)
- ✅ Multihop Reasoning (4% weight)
- ✅ Edge Case Handling (3% weight)

## Troubleshooting 🔧

### Issue: "Schema already exists"
**Solution**: The script will ask if you want to delete and recreate
```
⚠️ EnhancedLegalDocument class already exists
Delete and recreate? (y/n): y
```

### Issue: "MANUAL_ANALYSIS_GRAPH.md not found"
**Solution**: The script will create sample data automatically
```
⚠️ MANUAL_ANALYSIS_GRAPH.md not found
📝 Creating sample graph data instead...
```

### Issue: Weaviate connection fails
**Solutions**:
1. Check Weaviate is running: `docker ps`
2. Verify port 8080 is accessible
3. Check firewall settings
4. Try: `curl http://localhost:8080/v1/meta`

### Issue: Upload timeouts
**Solutions**:
1. Reduce batch size in script
2. Check network connectivity
3. Increase timeout in DatabaseConfig

## Next Steps 🎯

After successful upload:

1. **Quality Benchmark**: `python retrieval_quality_benchmark.py`
2. **Performance Testing**: `python test_enhanced_graph_retriever_v2_integration.py`
3. **Integration Testing**: Test with your RAG pipeline
4. **Production Deployment**: Scale up Weaviate cluster

## File Structure 📁

```
your-project/
├── upload_graph_to_weaviate.py        # Main upload script
├── GRAPH_UPLOAD_GUIDE.md             # This guide
├── MANUAL_ANALYSIS_GRAPH.md          # Your graph data (optional)
├── core/
│   ├── config/database_config.py     # Database configuration
│   └── retrieval/enhanced_graph_retriever_v2.py  # Enhanced retriever
├── test_database_connection.py       # Connection testing
└── retrieval_quality_benchmark.py    # Quality benchmarking
```

## Support 💡

If you encounter issues:
1. Check the logs for specific error messages
2. Verify all prerequisites are met
3. Test with sample data first
4. Review Weaviate documentation for advanced configuration

**Happy Graphing!** 🚀📊 