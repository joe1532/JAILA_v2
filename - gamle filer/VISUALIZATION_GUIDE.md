# 📊 GUIDE: Sådan bruger du Visualization System

## 🚀 QUICK START - 3 Simple Trin

### 1. **Opret Visualization RAG**
```python
from multihop_rag.visualization_pipeline import create_visualization_rag

# Simpel opsætning
viz_rag = create_visualization_rag(
    model_name="gpt-4o-2024-08-06",
    temperature=0.1,
    tracing_level="detailed"
)
```

### 2. **Still spørgsmål med tracing**
```python
# Still hvilket som helst juridisk spørgsmål
result = viz_rag.query_with_visualization(
    "Hvornår beskattes maskeret udbytte efter LL § 16 A?"
)

# Få både svar OG visualization data
print(f"Svar: {result['answer']}")
print(f"Processing tid: {result['processing_time']:.3f}s")
print(f"Strategi: {result['strategy_used']}")
```

### 3. **Export resultater**
```python
# Export til HTML rapport (anbefalet)
viz_rag.export_full_trace("min_rag_analyse.html")

# Åbn min_rag_analyse.html i browser for at se:
# ✅ Visual flow diagram
# ✅ Performance metrics
# ✅ Step-by-step trace
# ✅ Bottleneck detection
```

---

## 🎯 HVAD KAN DU SE?

### **📈 Visual Flow Diagram**
```
Query → Question Analysis → Strategy Selection → Processing → Response
```
- Ser hvordan dit spørgsmål bevæger sig gennem systemet
- Tidsforbrug på hvert trin
- Identificer hvor systemet bruger mest tid

### **⚡ Performance Metrics**
- **Total processing tid** - Hvor lang tid tog hele query?
- **Step count** - Hvor mange trin blev kørt?
- **Bottlenecks** - Hvilke trin tager for lang tid?
- **System health** - Er systemet i god stand?

### **🔍 Detaljeret Trace**
- **Input/output** for hvert trin
- **Fejl eller warnings**
- **Strategy decisions** - Hvorfor valgte systemet en bestemt tilgang?
- **Resource usage** - Hvor meget blev der brugt af hver komponent?

---

## 🛠️ AVANCEREDE FEATURES

### **1. Custom Tracing Configuration**
```python
from multihop_rag.visualization_pipeline import TracingConfig, TracingLevel

# Custom setup for forskellige use cases
config = TracingConfig(
    tracing_level=TracingLevel.COMPREHENSIVE,  # eller BASIC, DETAILED
    enable_performance_metrics=True,
    enable_bottleneck_detection=True,
    auto_export=True,  # Automatisk gem filer
    export_format=DiagramFormat.HTML
)

viz_rag = VisualizationRAG(config=din_rag_config, tracing_config=config)
```

### **2. Performance Monitoring**
```python
# Kør flere queries for at bygge performance profil
questions = [
    "Hvad er aktieindkomst?",
    "Hvordan beskattes maskeret udbytte?", 
    "Hvad siger ligningslovens § 16A?"
]

for question in questions:
    result = viz_rag.query_with_visualization(question)

# Få performance sammendrag
performance = viz_rag.get_performance_summary()
print(f"Gennemsnitlig responstid: {performance['average_response_time']:.3f}s")
print(f"System sundhed: {performance['system_health']}")
```

### **3. Multiple Export Formater**
```python
# JSON - For programmatisk analyse
viz_rag.export_trace_json(trace, "analyse.json")

# HTML - For interaktiv viewing i browser  
viz_rag.export_trace_html(trace, "rapport.html")

# Mermaid - For integration i dokumentation
viz_rag.export_trace_mermaid(trace, "diagram.md")
```

---

## 📁 HVAD BLIVER GENERERET?

### **HTML Rapport** (Anbefalet til debugging)
- **Interaktiv diagram** med Mermaid
- **Performance metrics** i pæne bokse
- **Step details** med input/output
- **Bottleneck highlighting** (rød farve ved problemer)
- **Åbnes direkte i browser**

### **JSON Data** (For programmering)
```json
{
  "trace_id": "main_query",
  "duration": 0.101,
  "sub_steps": [
    {
      "step_name": "Question Analysis",
      "duration": 0.000,
      "input_data": {...},
      "output_data": {"complexity": "medium"}
    }
  ],
  "performance_metrics": {...}
}
```

### **Mermaid Diagram** (For dokumentation)
```mermaid
graph TD
    A[Query] --> B[Analysis]
    B --> C[Processing]
    C --> D[Response]
```

---

## 🔧 DEBUGGING USE CASES

### **1. Slow Performance**
```python
# Find hvor systemet bruger tid
result = viz_rag.query_with_visualization("komplekst spørgsmål")

bottlenecks = result['visualization']['performance_summary']['bottlenecks']
for bottleneck in bottlenecks:
    print(f"Slow step: {bottleneck.step_name} - {bottleneck.duration:.3f}s")
```

### **2. Strategy Analysis**
```python
# Se hvorfor systemet valgte en bestemt strategi
viz_data = result['visualization']
strategy_step = [step for step in viz_data['flow_data'] if 'strategy' in step['label'].lower()][0]
print(f"Strategy valgt: {strategy_step['metadata']}")
```

### **3. Error Investigation**
```python
# Hvis der opstår fejl, se præcis hvor
for step in viz_data['flow_data']:
    if 'error' in step.get('metadata', {}):
        print(f"Fejl i {step['label']}: {step['metadata']['error']}")
```

---

## 🎯 PRAKTISKE EKSEMPLER

### **Eksempel 1: Debug langsom query**
```python
viz_rag = create_visualization_rag(tracing_level="comprehensive")

# Test en langsom query
result = viz_rag.query_with_visualization("""
Kan en hovedaktionær blive beskattet af maskeret udbytte hvis han køber 
en bil fra sit selskab til under markedspris, og hvordan adskiller denne 
beskatning sig fra hvis han i stedet havde modtaget pengene som løn?
""")

# Export detaljeret analyse
viz_rag.export_full_trace("kompleks_query_analyse.html")
# Åbn filen og se hvor tiden bruges!
```

### **Eksempel 2: Performance benchmark**
```python
# Test performance af forskellige strategier
strategies = ["semantic", "paragraph_first", "hybrid"]

for strategy in strategies:
    viz_rag.config.search_strategy = strategy
    result = viz_rag.query_with_visualization("Test spørgsmål")
    print(f"{strategy}: {result['processing_time']:.3f}s")
```

### **Eksempel 3: Continuous monitoring**
```python
# Setup kontinuerlig monitoring
viz_rag = create_visualization_rag(
    tracing_level="basic",
    auto_export=True  # Automatisk gem alle traces
)

# Hver gang du stiller spørgsmål, gemmes trace automatisk
result = viz_rag.query_with_visualization("Juridisk spørgsmål")

# Check system health regelmæssigt
health = viz_rag.get_performance_summary()
if health['system_health'] != 'good':
    print("⚠️ System performance issue detected!")
```

---

## ✅ TIPS & BEST PRACTICES

### **For Development:**
- Brug `tracing_level="comprehensive"` for fuld debugging
- Aktiver `auto_export=True` for at gemme alle traces
- Check HTML rapporter regelmæssigt for bottlenecks

### **For Production:**
- Brug `tracing_level="basic"` for minimal overhead
- Monitor `system_health` regelmæssigt
- Export kun når der opstår problemer

### **For Documentation:**
- Export Mermaid diagrammer til README filer
- Brug HTML rapporter til at dokumentere system behavior
- Gem JSON data til automated analysis

---

## 🚀 NÆSTE TRIN

1. **Kør demoen:** `python demo_visualization.py`
2. **Åbn HTML filen:** `demo_trace.html` i din browser
3. **Eksperimentér:** Prøv forskellige tracing levels
4. **Integrer:** Tilføj til dit eksisterende RAG system

**Du har nu komplet indsigt i hvordan dit RAG system fungerer! 🎉** 