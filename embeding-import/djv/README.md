# JURV (Den Juridiske Vejledning) Processing

Dette directory indeholder clean scripts til at mappe og uploade JURV chunks til Weaviate database.

## 📁 Struktur

```
embeding-import/djv/
├── input/                          # Placer dine .jsonl chunk-filer her
├── mapped/                         # Mapped filer (auto-genereret)
├── chunk_mapper.py                 # Mapper chunks til database format
├── map_jurv_chunks.bat            # KUN mapping (anbefalet)
├── upload_jurv_smart.py           # Smart uploader (preserverer data)
├── upload_jurv_smart.bat          # Smart upload batch
├── upload_jurv_clean.py           # Clean uploader (sletter eksisterende)
├── upload_jurv_clean.bat          # Clean upload batch
├── process_and_upload_jurv.bat    # Alt-i-en (map + clean upload)
└── README.md                       # Denne fil
```

## 🚀 Brug

### Option 1: 🧠 Smart Upload (ANBEFALET)
```cmd
# Placer dine .jsonl filer i input/ mappen
# Map først:
python chunk_mapper.py
# Smart upload (PRESERVERER eksisterende data):
upload_jurv_smart.bat
```

### Option 2: ⚠️ Clean Upload (SLETTER eksisterende data)
```cmd
# Placer dine .jsonl filer i input/ mappen
# Map først:
python chunk_mapper.py
# Clean upload (SLETTER ALT eksisterende JURV data):
upload_jurv_clean.bat
```

### Option 3: Kun mapping (Anbefalet workflow)
```cmd
# Placer dine .jsonl filer i input/ mappen
# Map først:
map_jurv_chunks.bat
# Derefter vælg upload strategi manuelt
```

### Option 4: Komplet automatisk workflow (med clean upload)
```cmd
# Placer dine .jsonl filer i input/ mappen
# Alt-i-en (map + clean upload):
process_and_upload_jurv.bat
```

## ⚙️ Scripts Forklaring

### 🧠 `upload_jurv_smart.py` (ANBEFALET)
- ✅ **PRESERVERER** alt eksisterende data
- ✅ **Tilføjer** kun nye chunks (baseret på chunk_id)
- ✅ **Smart duplicate detection** - ingen duplikater 
- ✅ **Opretter schema** kun hvis det ikke findes
- 🎯 **Perfekt til**: Tilføje nye filer til eksisterende database

### ⚠️ `upload_jurv_clean.py` (FARLIG)
- ❌ **SLETTER** alt eksisterende JURV data
- ❌ **Opretter ny** tom database
- ❌ **Risiko for datatab**
- 🎯 **Kun til**: Fresh installation eller komplet genopbygning

## ⚙️ Teknisk Konfiguration

- **Embedding Model**: `text-embedding-3-large`
- **Dimensions**: `1024`
- **Database Class**: `JURVDocument`
- **Batch Size**: `10` chunks per batch
- **Duplicate Detection**: chunk_id based (kun smart upload)

## 📋 Requirements

1. **Python** med nødvendige biblioteker
2. **Weaviate** kørende på `http://localhost:8080`
3. **OpenAI API key** konfigureret
4. **Input filer** i `.jsonl` format i `input/` mappen

## 🔍 Pre-flight Checks

Batch scriptet tjekker automatisk:
- ✅ Python installation
- ✅ Nødvendige scripts findes
- ✅ Input directory med .jsonl filer
- ✅ Weaviate forbindelse

## 📊 Output

Efter succesfuld upload:
- Chunks uploadet til `JURVDocument` klasse
- Mapped filer gemt i `mapped/` directory
- Success rate og statistik rapporteret

## 🛠️ Troubleshooting

**Problem**: "Weaviate ikke tilgængelig"
**Løsning**: Start Weaviate med `docker-compose up -d`

**Problem**: "Ingen .jsonl filer fundet"
**Løsning**: Placer dine chunk-filer i `input/` mappen

**Problem**: Upload fejl med cross-references
**Løsning**: Scripts filtrerer automatisk problematiske felter

## 🎯 Workflow

1. **Chunking** → Brug chunker scripts i `chunker/DJV/`
2. **Mapping** → `chunk_mapper.py` konverterer til database format
3. **Upload** → `upload_jurv_clean.py` uploader til Weaviate
4. **Test** → Brug `main.py` til at søge i data 