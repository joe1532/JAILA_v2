# 📋 TRACKING USAGE GUIDE

**Sådan bruger du Query Decomposition Tracking til at generere detaljerede markdown filer**

---

## 🎯 **HVAD TRACKER SYSTEMET?**

Tracking systemet genererer en detaljeret markdown fil for hver søgning der viser:

✅ **Originalspørgsmål**  
✅ **Om decomposition blev trigget og hvorfor**  
✅ **Alle delspørgsmål der genereres**  
✅ **Præcist hvad der søges på for hvert delspørgsmål**  
✅ **Hvilke chunks der hentes og deres relevance scores**  
✅ **Svar for hvert delspørgsmål**  
✅ **Finale sammensatte svar**  
✅ **Evaluation scores og statistikker**  

---

## 🚀 **SÅDAN AKTIVERER DU TRACKING**

### **Metode 1: Wrapper din eksisterende RAG (NEMMEST)**

```python
from rag_with_tracking import TrackedRAGWrapper
from multihop_rag.juridisk_rag_langchain import MultihopJuridiskRAG, LangChainRAGConfig

# Opret dit normale RAG system
config = LangChainRAGConfig(
    enable_query_decomposition=True,
    auto_decompose_complex_queries=True
)
rag = MultihopJuridiskRAG(config=config)

# Wrap med tracking - det er ALT du skal gøre!
tracked_rag = TrackedRAGWrapper(rag, output_dir="output_svar")

# Brug som normalt - tracking sker automatisk
result = tracked_rag.ask("Sammenhæng mellem ABL § 19 og LL § 16 A?")

# Markdown fil er automatisk genereret i output_svar/
print(f"Markdown fil: {result['tracking']['markdown_file']}")
```

### **Metode 2: Manuel tracking (MERE KONTROL)**

```python
from query_decomposition_tracker import QueryDecompositionTracker

# Opret tracker
tracker = QueryDecompositionTracker("output_svar")

# Start session
session_id = tracker.start_session("Dit spørgsmål her")

# Markér om decomposition bliver trigget
tracker.set_decomposition_triggered(True, "Complex multi-law question")

# Tilføj hvert delspørgsmål med search detaljer
tracker.add_sub_question(
    sub_question="Hvad er ABL § 19?",
    question_type="definition",
    complexity="medium",
    search_query="ABL § 19 aktiebeskatning",
    search_type="semantic",
    chunks_found=5,
    top_chunks=[
        {"content": "ABL § 19 regulerer...", "score": 0.92},
        {"content": "Bestemmelsen fastlægger...", "score": 0.85}
    ],
    answer="ABL § 19 regulerer beskatning af aktionærer...",
    processing_time=2.1
)

# Sæt finale svar
tracker.set_final_answer("Samlet svar...", total_time=5.2)

# Generer markdown fil
markdown_file = tracker.end_session()
```

---

## 📂 **OUTPUT FORMAT**

### **Filnavne**

Filer navngives automatisk:
```
query_{timestamp}_{hash}_{safe_question_title}.md
```

**Eksempel:**
```
query_1749036078_5086_Sammenhæng_mellem_ABL_19_og_LL_16_A_ved_maskeret.md
```

### **Markdown struktur**

Hver fil indeholder:

```markdown
# 🧠 Query Decomposition Tracking

**Session ID:** `query_1749036078_5086`
**Timestamp:** 2025-06-04 13:21:18
**Processing Time:** 6.20 seconds

## 📋 Original Question
> **Sammenhæng mellem ABL § 19 og LL § 16 A ved maskeret udbytte**

## 🔄 Decomposition Decision
**Decomposition Triggered:** ✅ YES
**Reason:** Complex multi-law question detected

## 🧩 Sub-Questions Breakdown

### 1. Hvad er hovedprincipperne i ABL § 19?
**Type:** definition
**Complexity:** medium
**Processing Time:** 2.30s
**Confidence:** 0.85

#### 🔍 Search Details
**Search Query:** `ABL § 19 aktiebeskatning udlodning`
**Search Type:** semantic
**Chunks Found:** 8

**Top Retrieved Chunks:**
1. **Score: 0.92** - ABL § 19 regulerer beskatning af aktionærer...
2. **Score: 0.88** - Bestemmelsen i ABL § 19 fastlægger rammerne...

#### 💬 Sub-Answer
ABL § 19 regulerer beskatning af aktionærer ved udlodning...

## 🎯 Final Answer
Sammenhængen mellem ABL § 19 og LL § 16 A...

## 📊 Evaluation Scores
| Metric | Score |
|--------|-------|
| Completeness | 0.850 |
| Accuracy | 0.920 |

## 📈 Session Statistics
- Total Sub-Questions: 3
- Average Sub-Question Time: 2.07s
- Total Chunks Retrieved: 18
```

---

## 🧪 **TEST SYSTEMET**

### **Quick Test**

```python
# Test tracking system
python query_decomposition_tracker.py
```

Dette generer demo filer i `output_svar/` mappen.

### **Test med dit RAG system**

```python
# Test tracking med dit RAG
python rag_with_tracking.py
```

---

## ⚙️ **KONFIGURATION**

### **Output Directory**

```python
# Tilpas output mappe
tracker = QueryDecompositionTracker("mine_tracking_filer")
# eller
tracked_rag = TrackedRAGWrapper(rag, "mine_tracking_filer")
```

### **Enable/Disable Tracking**

```python
# Disable tracking midlertidigt
tracked_rag = TrackedRAGWrapper(rag, enable_tracking=False)

# Enable igen
tracked_rag.enable_tracking = True
tracked_rag.tracker = QueryDecompositionTracker("output_svar")
```

### **Custom Question Classification**

Du kan tilpasse hvordan spørgsmål klassificeres:

```python
def custom_classify_question_type(question: str) -> str:
    if "praksis" in question.lower():
        return "practical_application"
    elif "afgørelse" in question.lower():
        return "case_law"
    # etc...

# Override classification
tracked_rag._classify_question_type = custom_classify_question_type
```

---

## 📊 **ANALYSE AF TRACKING DATA**

### **Session Summary**

```python
# Få statistikker
summary = tracked_rag.get_tracking_summary()

print(f"Total sessions: {summary['total_sessions']}")
print(f"Decomposition rate: {summary['decomposition_rate']:.1%}")
print(f"Average processing time: {summary['avg_processing_time']:.2f}s")
```

### **Batch Analysis**

```python
import os
import glob

# Find alle tracking filer
tracking_files = glob.glob("output_svar/query_*.md")

print(f"Total tracking files: {len(tracking_files)}")

# Analyser trends
complex_questions = []
simple_questions = []

for file in tracking_files:
    with open(file, 'r', encoding='utf-8') as f:
        content = f.read()
        if "✅ YES" in content:
            complex_questions.append(file)
        else:
            simple_questions.append(file)

print(f"Complex questions: {len(complex_questions)}")
print(f"Simple questions: {len(simple_questions)}")
print(f"Decomposition rate: {len(complex_questions)/len(tracking_files):.1%}")
```

---

## 🔍 **SÅDAN LÆSER DU MARKDOWN FILERNE**

### **Nøgle sektioner at kigge på:**

1. **🔄 Decomposition Decision** - Blev decomposition trigget?
2. **🧩 Sub-Questions Breakdown** - Hvilke delspørgsmål?
3. **🔍 Search Details** - Hvad blev der søgt på?
4. **Top Retrieved Chunks** - Hvilke chunks og deres scores?
5. **📊 Evaluation Scores** - Hvor god var kvaliteten?

### **Diagnose problemer:**

- **Lav chunk score?** → Søgetermer skal forbedres
- **Forkerte delspørgsmål?** → Decomposition logic skal justeres  
- **Manglende lovhenvisninger?** → Chunks indeholder ikke relevante love
- **Lav confidence?** → For få chunks eller dårlig answer kvalitet

---

## 🚀 **PRODUKTIONS BRUG**

### **Performance Considerations**

```python
# For høj-volumen systemer: Samplet tracking
class SampledTrackedRAG(TrackedRAGWrapper):
    def __init__(self, rag_system, sample_rate=0.1):
        super().__init__(rag_system)
        self.sample_rate = sample_rate
    
    def ask(self, question, **kwargs):
        # Only track X% of queries
        if random.random() < self.sample_rate:
            return super().ask(question, **kwargs)
        else:
            return self.rag_system.ask(question, **kwargs)
```

### **Automated Analysis**

```python
# Daglig rapport
def generate_daily_tracking_report():
    files = glob.glob("output_svar/query_*.md")
    today_files = [f for f in files if "2025-06-04" in f]
    
    # Analyser dagens queries
    decomposition_rate = calculate_decomposition_rate(today_files)
    avg_processing_time = calculate_avg_time(today_files)
    
    report = f"""
# Daglig Tracking Rapport - {datetime.now().date()}

- Queries processed: {len(today_files)}
- Decomposition rate: {decomposition_rate:.1%}
- Avg processing time: {avg_processing_time:.2f}s
    """
    
    with open(f"daily_report_{datetime.now().date()}.md", 'w') as f:
        f.write(report)
```

---

## 🎯 **HVORFOR BRUGE TRACKING?**

### **Development Benefits**
- **Debug decomposition:** Se præcist hvilke delspørgsmål der genereres
- **Optimize search:** Se hvilke søgetermer der giver bedste chunks
- **Quality control:** Track evaluation scores over tid
- **Performance tuning:** Identificer langsomme queries

### **Production Benefits**  
- **Query analysis:** Forstå bruger patterns
- **System monitoring:** Track system performance
- **Error diagnosis:** Debug fejlende queries
- **Improvement tracking:** Måle forbedringer over tid

### **Business Benefits**
- **User insights:** Hvilke spørgsmål er vanskeligst?
- **Content gaps:** Hvilke emner mangler chunks?
- **Quality metrics:** Dokumentér system kvalitet
- **ROI tracking:** Bevise systemets værdi

---

## 🛠️ **FEJLFINDING**

### **Tracking virker ikke**

```python
# Debug tracking
tracker = QueryDecompositionTracker("output_svar")
session_id = tracker.start_session("Test")
print(f"Session started: {session_id}")

if tracker.current_session is None:
    print("❌ Session not created")
else:
    print("✅ Session active")
```

### **Ingen markdown filer genereres**

```python
# Check output directory
import os
output_dir = "output_svar"
if not os.path.exists(output_dir):
    print(f"❌ Directory {output_dir} does not exist")
    os.makedirs(output_dir)
    print(f"✅ Created directory {output_dir}")
```

### **Tomme delspørgsmål**

```python
# Debug decomposition detection
result = rag.ask("test question")
print(f"Decomposition used: {result.get('advanced_metadata', {}).get('decomposition_used', False)}")
print(f"Decomposition data: {result.get('decomposition', {})}")
```

---

## 🎉 **START TRACKING NU!**

### **Mindste mulige implementation:**

```python
from rag_with_tracking import TrackedRAGWrapper

# Wrap dit eksisterende RAG system
tracked_rag = TrackedRAGWrapper(dit_rag_system)

# Brug som normalt
result = tracked_rag.ask("Dit spørgsmål")

# Check markdown fil
print(f"Tracking file: {result['tracking']['markdown_file']}")
```

**Det er ALT du skal gøre!** 🚀

Nu får du automatisk en detaljeret markdown fil i `output_svar/` for hver søgning der viser præcist:
- Hvilke delspørgsmål der genereres  
- Hvad der søges på for hvert
- Hvilke chunks der hentes
- Evaluation scores
- Timing og statistikker

**Happy tracking!** 📋✨ 