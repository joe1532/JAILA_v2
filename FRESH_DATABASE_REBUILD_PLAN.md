# FRESH DATABASE REBUILD PLAN - Hetzner Server

## Problem
Hostname mismatch mellem gamle data og ny container gør alle data utilgængelige på grund af shard resolution fejl.

## Løsning: Complete Clean Rebuild

### Step 1: Slet Database og Start Fresh
På Hetzner server:
```bash
# Stop og fjern container  
docker stop weaviate-working
docker rm weaviate-working

# SLET al database data
rm -rf /opt/jaila-rag/data/weaviate/*

# Start fresh Weaviate med text2vec-openai
docker run -d --name weaviate-working \
  -p 8080:8080 \
  -v /opt/jaila-rag/data/weaviate:/var/lib/weaviate \
  -e LIMIT_RESOURCES=true \
  -e AUTHENTICATION_ANONYMOUS_ACCESS_ENABLED=true \
  -e PERSISTENCE_DATA_PATH=/var/lib/weaviate \
  -e ENABLE_MODULES=text2vec-openai \
  -e CLUSTER_HOSTNAME=node1 \
  --hostname node1 \
  semitechnologies/weaviate:1.23.7 \
  --host 0.0.0.0 --port 8080 --scheme http
```

### Step 2: Re-upload All Data
Fra lokal maskine:
- LBKG data: 12,262 dokumenter (inkl. 51 § 33A)
- JURV data: ~4,000 dokumenter  
- DBO data: ~500 dokumenter

### Fordele:
✅ Konsistent hostname fra start
✅ text2vec-openai aktiveret korrekt
✅ Ingen shard conflicts
✅ Garanteret funktionalitet

### Tidsforbrug: ~45 minutter total

## Fordel vs. Debugging:
- **Debugging:** Kan tage timer/dage uden garanti for succes
- **Fresh rebuild:** Garanteret løsning på 45 minutter

## Bekræftelse Needed:
Er du klar til at slette databasen og uploade alt forfra? 