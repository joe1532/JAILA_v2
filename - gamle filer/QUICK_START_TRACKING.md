# 🚀 QUICK START - TRACKING I DIT RAG SYSTEM

**Din tracking er NU implementeret direkte i dit RAG system!** 📋

---

## ✅ **HVAD ER IMPLEMENTERET**

🎯 **Tracking er automatisk integreret i dit `MultihopJuridiskRAG` system**  
🎯 **Genererer automatisk markdown filer for hver søgning**  
🎯 **Viser præcist hvilke delspørgsmål der genereres**  
🎯 **Tracker hvad der søges på og hvilke chunks der hentes**  
🎯 **Standard output: `output_svar/` mappen**  

---

## 🚀 **SÅDAN BRUGER DU DET**

### **1. Standard brug (tracking er aktiveret som default):**

```python
from multihop_rag.juridisk_rag_langchain import MultihopJuridiskRAG, LangChainRAGConfig

# Dit normale RAG system - tracking er aktiveret som standard!
rag = MultihopJuridiskRAG(verbose=True)

# Brug som normalt - tracking sker automatisk
result = rag.ask("Sammenhæng mellem ABL § 19 og LL § 16 A?")

# Tracking info er i resultatet
if 'tracking' in result:
    print(f"📋 Tracking file: {result['tracking']['markdown_file']}")
```

### **2. Tilpas tracking settings:**

```python
# Tilpas tracking indstillinger
config = LangChainRAGConfig(
    enable_tracking=True,                     # Standard: True
    tracking_output_dir="mine_tracking_filer", # Standard: "output_svar"
    auto_generate_tracking_files=True,        # Standard: True
    enable_query_decomposition=True,          # Standard: True
    auto_decompose_complex_queries=True       # Standard: True
)

rag = MultihopJuridiskRAG(config=config)
```

### **3. Disable tracking midlertidigt:**

```python
config = LangChainRAGConfig(enable_tracking=False)
rag = MultihopJuridiskRAG(config=config)
```

---

## 📂 **HVAD FÅR DU**

### **For hver søgning får du en markdown fil som:**

`output_svar/query_1749036607_6741_Sammenhæng_mellem_ABL_19_og_LL_16_A.md`

**Indhold:**
- ✅ **Originalspørgsmål**
- ✅ **Om decomposition blev trigget (og hvorfor)**
- ✅ **Alle delspørgsmål der genereres**
- ✅ **Præcist hvad der søges på for hvert delspørgsmål** 
- ✅ **Chunks der hentes med relevance scores**
- ✅ **Svar for hvert delspørgsmål**
- ✅ **Finale sammensatte svar**
- ✅ **Timing og statistikker**

### **Eksempel markdown struktur:**

```markdown
# 🧠 Query Decomposition Tracking

## 📋 Original Question
> **Sammenhæng mellem ABL § 19 og LL § 16 A ved maskeret udbytte**

## 🔄 Decomposition Decision
**Decomposition Triggered:** ✅ YES
**Reason:** Complex multi-law question - relationship

## 🧩 Sub-Questions Breakdown

### 1. Hvad er hovedprincipperne i ABL § 19?
**Search Query:** `ABL § 19 aktiebeskatning udlodning`
**Search Type:** multihop
**Chunks Found:** 8

**Top Retrieved Chunks:**
1. **Score: 0.92** - ABL § 19 regulerer beskatning af aktionærer...
2. **Score: 0.88** - Bestemmelsen fastlægger rammerne...

#### 💬 Sub-Answer
ABL § 19 regulerer beskatning af aktionærer ved udlodning...

## 🎯 Final Answer
Sammenhængen mellem ABL § 19 og LL § 16 A...
```

---

## 🧪 **TEST DET NU**

```python
from multihop_rag.juridisk_rag_langchain import MultihopJuridiskRAG

# Initialize med tracking
rag = MultihopJuridiskRAG(verbose=True)

# Test et komplekst spørgsmål (vil trigge decomposition)
result = rag.ask("Sammenhæng mellem ABL § 19 og LL § 16 A ved maskeret udbytte")

# Check tracking info
print(f"Tracking file: {result['tracking']['markdown_file']}")

# Test et simpelt spørgsmål (vil IKKE trigge decomposition)  
result2 = rag.ask("Hvad er LL § 16 A?")

# Sammenlign de to markdown filer i output_svar/
```

---

## 📊 **MONITORING & ANALYSE**

### **Check tracking status:**

```python
# Check om tracking er aktiveret
print(f"Tracking enabled: {rag.tracking_enabled}")
print(f"Output directory: {rag.config.tracking_output_dir}")

# Get tracking summary
summary = rag.tracker.get_session_summary() if rag.tracking_enabled else None
if summary:
    print(f"Total sessions: {summary['total_sessions']}")
    print(f"Decomposition rate: {summary['decomposition_rate']:.1%}")
```

### **Analyser alle tracking filer:**

```python
import glob

# Find alle tracking filer
tracking_files = glob.glob("output_svar/query_*.md")

print(f"Total tracking files: {len(tracking_files)}")

# Count decomposition vs direct processing
complex_queries = 0
simple_queries = 0

for file in tracking_files:
    with open(file, 'r', encoding='utf-8') as f:
        content = f.read()
        if "✅ YES" in content:
            complex_queries += 1
        else:
            simple_queries += 1

print(f"Complex queries (with decomposition): {complex_queries}")
print(f"Simple queries (direct processing): {simple_queries}")
print(f"Decomposition rate: {complex_queries/(complex_queries+simple_queries):.1%}")
```

---

## 🎯 **HVAD SKAL DU GØRE**

### **INTET! 🎉**

Tracking er allerede implementeret og aktiveret i dit RAG system!

**Du skal bare:**
1. ✅ Bruge dit RAG system som normalt
2. ✅ Check `output_svar/` mappen for tracking filer
3. ✅ Analyse hvilke delspørgsmål der genereres
4. ✅ Se præcist hvad der søges på og hvilke chunks der hentes

---

## 🔧 **CUSTOMIZATION**

### **Tilpas tracking directory:**

```python
config = LangChainRAGConfig(tracking_output_dir="mine_custom_tracking")
rag = MultihopJuridiskRAG(config=config)
```

### **Disable auto-tracking (men behold tracking system):**

```python
config = LangChainRAGConfig(auto_generate_tracking_files=False)
rag = MultihopJuridiskRAG(config=config)

# Manuel tracking
if rag.tracking_enabled:
    session_id = rag.tracker.start_session("Mit spørgsmål")
    # ... brug RAG systemet ...
    markdown_file = rag.tracker.end_session()
```

---

## 🎉 **DU ER KLAR!**

**Tracking virker NU automatisk!** 

Bare brug dit RAG system som normalt:

```python
from multihop_rag.juridisk_rag_langchain import MultihopJuridiskRAG

rag = MultihopJuridiskRAG()
result = rag.ask("Dit spørgsmål her")

# Check output_svar/ for den detaljerede tracking fil!
```

**Happy tracking!** 📋✨ 