# HETZNER SERVER VECTORIZER FIX - Step-by-Step Guide

## Problem
JAILA kan ikke søge fordi Hetzner Weaviate serveren mangler `text2vec-openai` vectorizer modulet.

**Fejl:** `"no module with name 'text2vec-openai' present"`

## Løsning: Tilføj text2vec-openai til Server Configuration

### Step 1: Find Docker Compose Configuration
På Hetzner serveren, find `docker-compose.yml` filen for Weaviate:

```bash
# SSH til Hetzner server
ssh root@37.27.205.43

# Find Weaviate installation
find / -name "docker-compose.yml" -type f 2>/dev/null | grep -i weaviate
# ELLER
cd /opt/weaviate/  # typisk placering
cd /home/*/weaviate/  # alternativ placering
```

### Step 2: Backup Existing Configuration
```bash
# Backup nuværende configuration
cp docker-compose.yml docker-compose.yml.backup.$(date +%Y%m%d)
```

### Step 3: Modificer docker-compose.yml
Tilføj denne linje til environment sektion:

**BEFORE (nuværende Hetzner config):**
```yaml
services:
  weaviate:
    image: semitechnologies/weaviate:1.23.7
    environment:
      QUERY_DEFAULTS_LIMIT: 25
      AUTHENTICATION_ANONYMOUS_ACCESS_ENABLED: 'true'
      PERSISTENCE_DATA_PATH: '/var/lib/weaviate'
      # ENABLE_MODULES er MANGLENDE eller tom
```

**AFTER (fixed config):**
```yaml
services:
  weaviate:
    image: semitechnologies/weaviate:1.23.7
    environment:
      QUERY_DEFAULTS_LIMIT: 25
      AUTHENTICATION_ANONYMOUS_ACCESS_ENABLED: 'true'
      PERSISTENCE_DATA_PATH: '/var/lib/weaviate'
      ENABLE_API_BASED_MODULES: 'true'
      ENABLE_MODULES: 'text2vec-openai,generative-openai'  # TILFØJ DENNE LINJE
```

### Step 4: Restart Weaviate Service
```bash
# Stop Weaviate
docker-compose down

# Start med nye moduler
docker-compose up -d

# Check logs for errors
docker-compose logs -f weaviate
```

### Step 5: Verificer Module Installation
Test at text2vec-openai er tilgængeligt:

```bash
# Check Weaviate endpoints
curl http://localhost:8080/v1/meta
# Skal vise text2vec-openai i modules sektion
```

### Step 6: Test JAILA Connection
Fra din lokale maskine, test JAILA:

```bash
# Test at JAILA nu kan køre semantic search
python main.py
# Prøv: /search § 33A
```

## Alternative Method: Environment Variables
Hvis docker-compose.yml ikke findes, tilføj environment variables direkte:

```bash
# Tilføj til .env fil eller direkte i docker run kommando
export ENABLE_MODULES="text2vec-openai,generative-openai"
export ENABLE_API_BASED_MODULES="true"

# Restart Docker container med nye variables
docker restart weaviate-container
```

## Expected Result
Efter fix skal JAILA kunne:
- ✅ Køre semantic search med OpenAI embeddings
- ✅ Finde § 33A dokumenter korrekt
- ✅ Bruge alle standard JAILA kommandoer
- ✅ Køre multi-hop RAG og graph search

## Troubleshooting

### Problem: Module Loading Errors
```bash
# Check container logs
docker logs weaviate-container

# Look for module loading errors
docker-compose logs weaviate | grep -i "text2vec"
```

### Problem: Permission Issues
```bash
# Fix permissions hvis nødvendigt
sudo chown -R $(whoami):$(whoami) /var/lib/weaviate
```

### Problem: Port Conflicts
```bash
# Check if port 8080 er fri
netstat -tuln | grep 8080
sudo lsof -i :8080
```

## Verification Commands
Efter restart, verificer installation:

```bash
# 1. Check Weaviate status
curl http://localhost:8080/v1/meta

# 2. Check available modules
curl http://localhost:8080/v1/modules

# 3. Test schema creation med vectorizer
curl -X POST http://localhost:8080/v1/schema \
  -H "Content-Type: application/json" \
  -d '{
    "class": "TestClass",
    "vectorizer": "text2vec-openai"
  }'
```

Hvis alt går godt, skal JAILA nu virke fuldt ud på Hetzner serveren! 