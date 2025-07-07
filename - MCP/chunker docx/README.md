# MCP Chunker System - Forbedret Version

Robust dokumentchunker til lovdata med intelligent caching og kvalitetskontrol.

## 🚀 Funktioner

### Cache Manager (`cache:manager.py`)
- **Intelligent cache analyse** med health score
- **Automatisk oprydning** af gamle filer
- **Duplik­at detektion** og space optimering
- **Detaljeret rapportering** med anbefalinger
- **Konfigurationsfil support** via YAML
- **Robust fejlhåndtering** og logging

### MCP Chunker (`mcp_chunker.py`)
- **AI-baseret chunking** med Gemini Pro
- **Rate limiting** for API kald
- **Kvalitetskontrol** med scoring system
- **Intelligent caching** med fallback
- **JSON schema validering**
- **Comprehensive metrics** og monitoring

### Chunk Visualizer (`chunk_visualizer.py`)
- **Struktur hierarki** visualisering
- **Kvalitets heatmaps** for chunk analyse
- **Størrelses fordeling** grafer
- **Semantiske hul** detektion
- **Comprehensive dashboard** med alle metrics
- **Analyse rapporter** i JSON format

### DOCX to Markdown Converter (`docx_to_markdown.py`)
- **Intelligent konvertering** af DOCX til Markdown
- **Formatering bevarelse** (bold, italic, headings, tables)
- **Metadata udtrækning** til YAML frontmatter
- **Automatisk TOC generering** fra headings
- **Kvalitetsanalyse** med detaljeret rapport
- **Batch processing** af hele directories

## 📋 Krav

```bash
pip install -r requirements.txt
```

**Miljøvariabler:**
```bash
export GEMINI_API_KEY="your-gemini-api-key"
```

## 🔧 Konfiguration

### Cache Manager
Rediger `cache_config.yaml`:
```yaml
cache_dir: "cache"
max_cache_size_mb: 500
log_level: "INFO"
```

### MCP Chunker  
Rediger `chunker_config.yaml`:
```yaml
model_name: "gemini-pro"
chunk_size_min: 100
chunk_size_max: 2000
rate_limit_requests_per_minute: 30
```

## 📖 Brug

### Cache Manager

**Analyse cache performance:**
```bash
python cache:manager.py
```

**Ryd op i gamle filer:**
```bash
python cache:manager.py --cleanup --max_age 30
```

**Find dubletter:**
```bash
python cache:manager.py --duplicates
```

**Eksporter rapport:**
```bash
python cache:manager.py --report
```

**Verbose logging:**
```bash
python cache:manager.py --verbose
```

### MCP Chunker

**Process alle dokumenter:**
```bash
python mcp_chunker.py
```

**Brug custom konfiguration:**
```bash
python mcp_chunker.py --config my_config.yaml
```

**Override input/output directories:**
```bash
python mcp_chunker.py --input /path/to/docs --output /path/to/results
```

**Vis system status:**
```bash
python mcp_chunker.py --status
```

**Verbose mode:**
```bash
python mcp_chunker.py --verbose
```

### Chunk Visualizer

**Analyser chunk struktur:**
```bash
python chunk_visualizer.py output/document_chunks.json
```

**Opret specifik visualisering:**
```bash
python chunk_visualizer.py --type hierarchy output/document_chunks.json
python chunk_visualizer.py --type quality output/document_chunks.json
python chunk_visualizer.py --type distribution output/document_chunks.json
```

**Komplet dashboard:**
```bash
python chunk_visualizer.py --type dashboard output/document_chunks.json
```

**Custom output directory:**
```bash
python chunk_visualizer.py --output my_viz output/document_chunks.json
```

### DOCX to Markdown Converter

**Konverter alle DOCX filer:**
```bash
python docx_to_markdown.py
```

**Konverter enkelt fil:**
```bash
python docx_to_markdown.py --file document.docx
```

**Custom input/output directories:**
```bash
python docx_to_markdown.py --input /path/to/docx --output /path/to/markdown
```

**Vis kvalitetsanalyse:**
```bash
python docx_to_markdown.py --analyze
```

**Test konvertering:**
```bash
python test_docx_example.py
```

## 📊 Output

### Cache Manager Output
```json
{
  "cache_summary": {
    "total_files": 150,
    "total_size_mb": 45.2,
    "files_last_week": 12
  },
  "health_score": 85,
  "recommendations": [
    "God cache performance",
    "Overvej oprydning om 2 uger"
  ]
}
```

### MCP Chunker Output
```json
{
  "metadata": {
    "source_file": "lov.docx",
    "total_chunks": 25,
    "processed_at": "2024-01-15T10:30:00"
  },
  "chunks": [...],
  "quality_summary": {
    "average_quality": 0.82,
    "high_quality_chunks": 20,
    "low_quality_chunks": 2
  }
}
```

## 🔍 Monitoring

### Metrics Tracking
Systemet tracker automatisk:
- **Cache hit rate** - Hvor ofte cache bruges
- **API error rate** - Fejlprocent for AI kald
- **Processing speed** - Chunks per sekund
- **Quality scores** - Gennemsnitlig chunk kvalitet

### Health Checks
Cache health score baseret på:
- Cache størrelse vs. grænser
- Aktivitet i den sidste uge
- Fejlrater og performance

## 🛠️ Fejlhåndtering

### Robuste Fallbacks
- **AI fejl**: Automatisk retry med exponential backoff
- **Rate limiting**: Intelligent waiting og queueing
- **Cache fejl**: Graceful degradation til direkte processing
- **Validation fejl**: Fallback chunks med lav kvalitet score

### Logging
Alle systemer logger til konsol med konfigurerbare levels:
- **DEBUG**: Detaljeret information
- **INFO**: Normale operationer
- **WARNING**: Potentielle problemer
- **ERROR**: Kritiske fejl

## 📈 Performance Tips

### Cache Optimering
- Ryd op i cache hver 30 dage
- Monitor cache hit rate (target: >70%)
- Fjern dubletter regelmæssigt

### AI Optimering
- Juster rate limits baseret på din API quota
- Brug cache så meget som muligt
- Monitor chunk quality scores

### Debugging
```bash
# Vis detaljeret information
python mcp_chunker.py --verbose

# Check system status
python mcp_chunker.py --status

# Analyser cache performance
python cache:manager.py --report
```

## 🧪 Testing

```bash
# Test cache manager
python -m pytest tests/test_cache_manager.py

# Test chunker system
python -m pytest tests/test_mcp_chunker.py

# Run all tests
python -m pytest tests/
```

## 🔄 Maintenance

### Daglig
- Check system status
- Monitor error rates

### Ugentlig  
- Analyser cache performance
- Ryd op i gamle filer

### Månedlig
- Review kvalitet scores
- Opdater konfiguration efter behov

## 🤝 Support

Ved problemer:
1. Check logs for fejlbeskeder
2. Verify API key er konfigureret
3. Test med `--verbose` flag
4. Review konfigurationsfiler

## 📝 Changelog

### Version 2.0 (Forbedret)
- ✅ Konfigurationsfil support
- ✅ Robust fejlhåndtering
- ✅ Rate limiting
- ✅ Quality scoring
- ✅ Comprehensive logging
- ✅ JSON schema validation
- ✅ Performance metrics
- ✅ Health monitoring 