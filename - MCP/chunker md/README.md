# MCP Chunker til Markdown

Intelligent chunking af juridiske markdown dokumenter med AI-analyse og caching.

## Funktioner

- **Markdown Parsing**: Intelligent parsing af markdown struktur (headers, sektioner)
- **AI Chunking**: Gemini AI til analyse og strukturering af juridisk indhold
- **Intelligent Cache**: Avanceret caching system til performance
- **Quality Validation**: Automatisk validering af chunk kvalitet
- **Rate Limiting**: Bygget-in rate limiting til API calls
- **Fallback System**: Robust fejlhåndtering med fallback chunks

## Installation

1. Installer dependencies:
```bash
pip install -r requirements.txt
```

2. Sæt Gemini API key:
```bash
export GEMINI_API_KEY="din_api_key_her"
```

## Rate Limits og Model Valg

### Gemini 1.5 Pro (Standard - chunker_config.yaml)
- **Kvalitet**: Bedste til kompleks juridisk analyse
- **Rate Limits**: 2 requests/min, 50 requests/dag, 32K tokens/min
- **Brug til**: Højkvalitets chunks hvor præcision er vigtigst
- **Hastighed**: Langsom (ca. 30 sek mellem requests)

### Gemini 1.5 Flash (Hurtigere - chunker_config_flash.yaml)
- **Kvalitet**: God til standardchunking
- **Rate Limits**: 15 requests/min, 1M tokens/min
- **Brug til**: Bulk processing hvor hastighed er vigtigst  
- **Hastighed**: Hurtig (4 sek mellem requests)

## Brug

### Grundlæggende brug (Gemini Pro):
```bash
python mcp_chunker.py
```

### Hurtigere processing (Gemini Flash):
```bash
python mcp_chunker.py --config chunker_config_flash.yaml
```

### Med custom input/output:
```bash
python mcp_chunker.py --input min_input_mappe --output min_output_mappe
```

### Med verbose output:
```bash
python mcp_chunker.py --verbose
```

### Vis status:
```bash
python mcp_chunker.py --status
```

## Mappestruktur

```
chunker md/
├── input/              # Markdown filer (.md)
├── output/             # Processerede chunks (.json)
├── cache/              # Cache filer
├── cache/raw/          # Rå AI responses
├── schemas/            # JSON schemas
├── mcp_chunker.py      # Hoved script
├── cache:manager.py    # Cache management
└── requirements.txt    # Dependencies
```

## Konfiguration

Rediger `chunker_config.yaml` for at tilpasse:

- **Input/Output mapper**
- **Chunk størrelse** (min/max)
- **Rate limits** for API calls
- **Cache indstillinger**
- **Log niveau**

## Markdown Format

Systemet forventer markdown filer med:

- **Headers**: `#`, `##`, `###`, etc.
- **Struktureret indhold**: Juridiske sektioner, paragraffer
- **Hierarkisk struktur**: Automatisk genereret structure_id

## Output Format

Hver chunk indeholder:

```json
{
  "metadata": {
    "law_id": "string",
    "year": 2025,
    "title": "string",
    "chunk_id": "uuid",
    "structure_id": "1.2.3",
    "summary": "string"
  },
  "embedding_text": "string",
  "quality_score": 0.85,
  "quality_report": {
    "overall_score": 0.85,
    "checks": {},
    "recommendations": []
  }
}
```

## Cache Management

Brug cache manager til:

```bash
# Analyser cache performance
python cache:manager.py

# Ryd op i gamle cache filer
python cache:manager.py --cleanup

# Find dubletter
python cache:manager.py --duplicates

# Eksporter rapport
python cache:manager.py --report
```

## Fejlhåndtering

- **Automatisk retry** ved API fejl
- **Fallback chunks** ved AI fejl
- **Rate limiting** for at undgå API limits
- **Cache recovery** fra rå responses

## Performance

- **Intelligent caching** reducerer API calls
- **Parallel processing** til større dokumenter
- **Quality validation** sikrer chunk kvalitet
- **Metrics tracking** til performance monitoring

## Fejlfinding

1. **Ingen chunks genereret**: Tjek at markdown filer er i `input/` mappen
2. **API fejl**: Verificer GEMINI_API_KEY
3. **Rate limit**: Juster rate limits i config
4. **Cache problemer**: Brug cache manager til oprydning

## Eksempel

Placer dine .md filer i `input/` mappen og kør:

```bash
python mcp_chunker.py --verbose
```

Se resultater i `output/` mappen og performance rapport i `output/processing_report.json`. 