# Gemini API Rate Limits Guide

## Gemini 1.5 Pro (Free Tier)

### Begrænsninger
- **Requests per minute**: 2
- **Requests per day**: 50  
- **Tokens per minute**: 32,000
- **Retry delay**: 30 sekunder

### Hastighed og kapacitet
- **Maksimal throughput**: 2 chunks/minut
- **Daglig kapacitet**: Maksimalt 50 chunks/dag
- **Tid per chunk**: ~30 sekunder (pga. rate limiting)
- **Estimeret tid for 100 chunks**: ~50 minutter (fordelt over 2 dage)

### Bedst til
- Højkvalitets juridisk analyse
- Komplekse chunks med mange noter
- Præcis dom-reference genkendelse
- Avanceret JV-reference parsing

### Konfiguration
```yaml
# chunker_config.yaml
model_name: "gemini-1.5-pro-latest"
rate_limit_requests_per_minute: 2
rate_limit_tokens_per_minute: 32000
retry_delay: 30.0
```

## Gemini 1.5 Flash (Free Tier)

### Begrænsninger  
- **Requests per minute**: 15
- **Requests per day**: 1,500
- **Tokens per minute**: 1,000,000
- **Retry delay**: 4 sekunder

### Hastighed og kapacitet
- **Maksimal throughput**: 15 chunks/minut  
- **Daglig kapacitet**: Op til 1,500 chunks/dag
- **Tid per chunk**: ~4 sekunder
- **Estimeret tid for 100 chunks**: ~7 minutter

### Bedst til
- Bulk processing af markdown filer
- Hurtig chunking af store lovsamlinger
- Standard note-håndtering
- Udviklingstests

### Konfiguration
```yaml
# chunker_config_flash.yaml
model_name: "gemini-1.5-flash"
rate_limit_requests_per_minute: 15
rate_limit_tokens_per_minute: 1000000
retry_delay: 2.0
```

## Anbefalinger

### For Store Juridiske Dokumenter (>50 chunks)
1. **Start med Flash** for hurtig processing
2. **Skift til Pro** for kritiske/komplekse chunks
3. **Brug cache** til at undgå genbehandling

### For Høj Kvalitet
1. **Brug altid Pro** for finale chunks
2. **Flash til prototyping** og test
3. **Kombiner begge** modeller strategisk

### Optimering Strategier

#### Cache Optimization
```bash
# Første gang: Brug Flash til hurtig processing
python mcp_chunker.py --config chunker_config_flash.yaml

# Anden gang: Cache hits giver ingen API calls
python mcp_chunker.py --config chunker_config.yaml
```

#### Batch Processing
```bash
# Små batches til Pro (max 25 chunks ad gangen)
python mcp_chunker.py --config chunker_config.yaml --input small_batch/

# Store batches til Flash
python mcp_chunker.py --config chunker_config_flash.yaml --input large_batch/
```

## Omkostningsbesparelse

### Gratis Tier Maksimering
- **Pro**: 50 chunks/dag = ~1,500 chunks/måned
- **Flash**: 1,500 chunks/dag = ~45,000 chunks/måned
- **Cache**: Genbruger tidligere resultater (0 cost)

### Hybrid Tilgang
1. **Flash for første-pas**: Hurtig chunking af alt indhold
2. **Pro for raffinering**: Kun kritiske chunks
3. **Cache for gentagne kørsler**: Nul omkostninger

## Monitoring

### Følg rate limits
```bash
# Tjek aktuel status
python mcp_chunker.py --status

# Se detaljerede metrics
cat output/processing_report.json
```

### Fejlhåndtering
- **Rate limit fejl**: Automatisk retry med længere delay
- **Quota overskredet**: Fallback til cached eller standard chunks
- **API utilgængelig**: Graceful degradation med fallback system

## Produktions-tips

1. **Planlæg processing** til off-peak timer
2. **Brug batch-sizes** der matcher dine limits
3. **Monitor daglig usage** for at undgå quota overskridelse
4. **Kombiner modeller** strategisk for optimal balance mellem hastighed og kvalitet 