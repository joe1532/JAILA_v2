# 🔄 **AUTO-UPDATE VERSION MANAGEMENT**

**JAILA RAG Database v2.1 - Automatisk is_current_version Håndtering**

---

## 🎯 **PROBLEMET DER LØSES**

### **Før v2.1:**
❌ **Problem:** Når en nyere version af en lovbekendtgørelse uploades, beholder ældre versioner stadig `"is_current_version": true`

❌ **Resultat:** Multiple versioner markeret som "current" → forvirrende søgeresultater

### **Efter v2.1:**
✅ **Løsning:** Automatisk opdatering af ældre versioner til `"is_current_version": false` når nyere version uploades

✅ **Resultat:** Kun én version per lov markeret som current → præcise søgeresultater

---

## 🔧 **HVORDAN DET VIRKER**

### **Upload Workflow v2.1:**

```
1. 📤 Upload ny version (fx Ligningsloven 2025-04-11)
   ↓
2. ✅ Ny version får is_current_version=true
   ↓
3. 🔍 AUTO-DETECT: Find ældre versioner af samme lov
   ↓
4. 🔄 AUTO-UPDATE: Sæt ældre versioner til is_current_version=false
   ↓
5. ✅ RESULTAT: Kun nyeste version er "current"
```

### **Teknisk Implementation:**

```python
def auto_update_previous_versions(client, sample_chunk):
    """
    Automatisk opdatering af ældre versioner
    """
    
    # 1. Udtræk version info fra ny upload
    new_version_priority = sample_chunk.get('version_priority')
    new_document_class = sample_chunk.get('document_class')
    
    # 2. Find ældre versioner med is_current_version=true
    older_versions = find_older_versions(new_document_class, new_version_priority)
    
    # 3. Opdater ældre versioner til is_current_version=false
    for chunk in older_versions:
        update_chunk(chunk.chunk_id, {"is_current_version": False})
    
    return len(older_versions)
```

---

## 📊 **VERSION PRIORITY LOGIK**

### **Automatisk Beregning:**

| **Dato** | **Version Priority** | **Eksempel** |
|---|---|---|
| 2025-04-11 | 20250411 | LBK nr. 172 af 11. april 2025 |
| 2023-01-13 | 20230113 | LBK nr. 42 af 13. januar 2023 |
| 2020-06-15 | 20200615 | LBK nr. 123 af 15. juni 2020 |

### **Update Logik:**

```python
# Kun opdater hvis:
if (chunk_priority < new_version_priority) or \
   (chunk_priority == new_version_priority and chunk_version != new_law_version):
    update_to_non_current(chunk)
```

---

## 🚀 **BRUG AF SYSTEMET**

### **Upload Ny Version:**

```bash
# Læg .jsonl fil i input mappen
cp Ligningsloven_2025_chunks.jsonl input/

# Kør upload med auto-update
python embeding-import/upload_to_hybrid_db.py
```

### **Forventet Output:**

```
📄 Uploader: input/Ligningsloven_2025_chunks.jsonl
✅ 847 chunks uploadet
🔍 Checker for ældre versioner af LigningslovenDocument...
🔄 Opdaterer 623 ældre versioner til is_current_version=false...
✅ 623/623 ældre versioner opdateret

🎉 UPLOAD GENNEMFØRT!
✅ Succesfuldt uploadet: 847
🔄 Ældre versioner opdateret: 623
```

---

## 📋 **VERSION STATUS VERIFICERING**

### **Test Version Management:**

```python
# Check current versions per lov
result = client.query.get("LegalDocument", [
    "document_class", "law_version", "is_current_version"
]).with_where({
    "path": ["is_current_version"],
    "operator": "Equal", 
    "valueBoolean": True
}).do()

# Expected: Kun én version per document_class
```

### **CLI Kommandoer:**

```bash
# Vis alle current versioner
python main.py "/temporal ligningslovens §16"  # Får kun current version

# Vis specifik version
python main.py "/temporal ligningslovens §16 --version LBK-2020"

# Sammenlign versioner  
python main.py "/compare §16 vs LBK-2020 LBK-2025"
```

---

## 🔍 **EKSEMPEL SCENARIO**

### **Initial Upload (Ligningsloven 2020):**

```json
{
  "law_version": "LBK nr. 42 af 2020-01-13",
  "version_priority": 20200113,
  "is_current_version": true,
  "document_class": "LigningslovenDocument"
}
```

### **Ny Upload (Ligningsloven 2025):**

```json
{
  "law_version": "LBK nr. 172 af 2025-04-11", 
  "version_priority": 20250411,
  "is_current_version": true,
  "document_class": "LigningslovenDocument"
}
```

### **AUTO-UPDATE Resultat:**

```json
// 2020 version (automatisk opdateret)
{
  "law_version": "LBK nr. 42 af 2020-01-13",
  "version_priority": 20200113,
  "is_current_version": false,  // ← AUTOMATISK OPDATERET
  "document_class": "LigningslovenDocument"
}

// 2025 version (ny current)  
{
  "law_version": "LBK nr. 172 af 2025-04-11",
  "version_priority": 20250411,
  "is_current_version": true,   // ← FORBLIVER TRUE
  "document_class": "LigningslovenDocument"
}
```

---

## ⚡ **PERFORMANCE OPTIMERING**

### **Batch Processing:**
- Opdaterer i batches af 100 chunks ad gangen
- Rate limiting for stabilitet
- Progress tracking med logging

### **Smart Filtering:**
- Kun søger i samme `document_class`
- Kun opdaterer chunks med lavere `version_priority`
- Undgår opdatering af sig selv

### **Error Handling:**
- Robust fejlhåndtering per chunk
- Fortsætter ved individuelle fejl
- Detaljeret fejlrapportering

---

## 🛡️ **SIKKERHED OG VALIDERING**

### **Validation Checks:**

```python
# 1. Version Priority Validation
if new_version_priority <= existing_priority:
    skip_update()

# 2. Same Version Detection  
if new_law_version == existing_law_version:
    skip_update()  # Undgå duplikater

# 3. Document Class Matching
if new_document_class != existing_document_class:
    skip_update()  # Kun samme lov
```

### **Rollback Capability:**
- Alle ændringer logges
- Kan manuelt nul-stille hvis nødvendigt  
- Backup anbefalinger før store uploads

---

## 🎉 **FORDELE**

### **For Brugere:**
- ✅ **Præcise Søgeresultater:** Kun aktuelle versioner som standard
- ✅ **Temporal Support:** Fuld historik stadig tilgængelig
- ✅ **Zero Configuration:** Automatisk uden manuel indgriben

### **For Administratorer:**
- ✅ **Automatisk Maintenance:** Ingen manuel version cleanup
- ✅ **Skalerbar:** Fungerer med ubegrænset antal versioner
- ✅ **Robust:** Fejlsikker og genoprettelig

### **For Systemet:**
- ✅ **Data Integritet:** Konsistent version marking
- ✅ **Performance:** Optimeret søgning på current versioner
- ✅ **Compliance:** Juridisk historik bevaret

---

## 📈 **METRICS OG MONITORING**

### **Upload Statistics:**

```
🎉 UPLOAD GENNEMFØRT!
✅ Succesfuldt uploadet: 847 chunks
🔄 Ældre versioner opdateret: 623 chunks  
❌ Fejl: 0 chunks
📊 Success rate: 100.0%
⏱️  Total tid: 24.3 sekunder
```

### **Validation Results:**

```
🔄 TEST AF VERSION MANAGEMENT:
📊 LigningslovenDocument: 1 current af 2 total
✅ LigningslovenDocument: Korrekt version management
📊 KildeskattelovenDocument: 1 current af 1 total  
📋 AktieavancebeskatningslovenDocument: 1 version (ny upload)
✅ AUTO-UPDATE funktionalitet valideret!
```

---

*Dokumentation opdateret: Januar 2025*  
*Version: 2.1 - Auto-Update is_current_version*  
*Status: ✅ PRODUCTION READY*  
*Backward Compatible: ✅ Fuld kompatibilitet med eksisterende data* 