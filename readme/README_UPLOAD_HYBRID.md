# 🚀 **UPLOAD TIL HYBRID DATABASE - BRUGERGUIDE**

**Komplet guide til upload af JSONL filer til hybrid database systemet**

---

## 📋 **OVERSIGT**

Dette system uploader automatically alle JSONL filer fra `input` mappen til hybrid database med:
- ✅ **1024 dimensioner embedding** (optimeret performance)
- ✅ **Temporal version håndtering** 
- ✅ **Document class kategorisering**
- ✅ **Header linje detektion** (springer automatisk over)
- ✅ **Robust fejlhåndtering** med retry logik

---

## 🎯 **SÅDAN BRUGER DU SYSTEMET**

### **📂 Step 1: Læg filer i input mappen**
```
JAILA RAG/
├── input/                    ← Læg dine .jsonl filer her
│   ├── Aktieavancebeskatningsloven_chunks.jsonl
│   ├── Ligningsloven_chunks.jsonl
│   └── andre_chunker_output_filer.jsonl
├── upload_hybrid.bat         ← Kør denne fil
└── embeding-import/
    └── upload_to_hybrid_db.py
```

### **🚀 Step 2: Kør batch filen**
```bash
# Dobbeltklik på upload_hybrid.bat
# Eller kør fra command line:
upload_hybrid.bat
```

### **🔧 Step 3: Vælg indstillinger**
Scriptet spørger:
```
🔧 Vil du genskabe database schema? (j/N):
```
- **N** (default): Bruger eksisterende schema
- **j**: Genskaber schema fra bunden (⚠️ sletter eksisterende data)

---

## 📊 **UPLOAD WORKFLOW**

### **Automatisk Process:**
1. **📁 Find filer**: Scanner `input/` mappen for `.jsonl` filer
2. **🔧 Schema check**: Opretter/verificer hybrid database schema
3. **📤 Upload batches**: Uploader i batches af 8 (optimeret stabilitet)
4. **🕐 Header skip**: Springer automatisk over temporal header linjer
5. **✅ Validering**: Verificer upload kvalitet og performance

### **Output Eksempel:**
```
📤 UPLOADER FRA: input
🎯 Hybrid Database v2.0 med temporal support
📄 Fundet 2 filer:
   - Aktieavancebeskatningsloven_chunks.jsonl
   - Ligningsloven_chunks.jsonl
----------------------------------------

📄 Uploader: input\Aktieavancebeskatningsloven_chunks.jsonl
ℹ️  Springer over header linje
   ✅ 8 uploadet, ❌ 0 fejl
   ✅ 16 uploadet, ❌ 0 fejl
   ✅ 24 uploadet, ❌ 0 fejl

🎉 UPLOAD GENNEMFØRT!
✅ Succesfuldt uploadet: 847
❌ Fejl: 0
📊 Success rate: 100.0%
```

---

## ⚙️ **AVANCEREDE INDSTILLINGER**

### **Manuel kommando linje:**
```bash
# Basic upload fra input mappe
python embeding-import\upload_to_hybrid_db.py

# Specifik input mappe
python embeding-import\upload_to_hybrid_db.py --input-dir "min_mappe"

# Genopret schema
python embeding-import\upload_to_hybrid_db.py --force-recreate

# Større batch størrelse
python embeding-import\upload_to_hybrid_db.py --batch-size 16
```

---

## 🔧 **FEJLFINDING**

### **❌ "Ingen .jsonl filer fundet"**
- **Løsning**: Læg dine chunker output filer i `input/` mappen

### **❌ "OPENAI_API_KEY miljøvariabel er ikke sat"**
- **Løsning**: Sæt miljøvariablen:
```powershell
$env:OPENAI_API_KEY = "din-openai-api-key"
```

### **❌ "Forbindelse til Weaviate fejlede"**
- **Løsning**: Start Weaviate database først

---

*Upload Guide: Januar 2025*
