# 🎯 PROMPT MANAGEMENT STRATEGI

## 📋 **OVERSIGT**

Jeg har skabt et centraliseret prompt management system der adskiller prompts fra business logic og giver mulighed for forskellige prompt strategier til forskellige situationer.

## 🌳 **TRÆSTRUKTUR MED NY PROMPT MANAGER**

```
📁 multihop_rag/
├── juridisk_rag_langchain.py ⭐ (HOVEDSYSTEM)
│   └── [SKAL OPDATERES] - Import prompt_manager
│
├── prompt_manager.py ⭐ (NY - PROMPT CENTRALISERING)
│   ├── PromptType(Enum) - prompt kategorier
│   ├── PromptStrategy(Enum) - forskellige strategier
│   ├── PromptConfig(@dataclass) - konfiguration
│   └── PromptManager(class) - central prompt styring
│
├── intelligent_query_expansion.py
│   └── [SKAL OPDATERES] - Brug prompt_manager
│
└── search_engine.py (uændret)
```

## 🎯 **PROMPT STRATEGIER**

### **1. CONSERVATIVE** 🛡️
- **Formål**: Præcision og konservativ fortolkning
- **Brug**: Når nøjagtighed er vigtigere end komplethed
- **Karakteristika**: Korte prompts, fokuseret scope, eksplicit kildekrav

### **2. EXPLORATORY** 🔍
- **Formål**: Bred udforskning og omfattende analyse
- **Brug**: Komplekse spørgsmål der kræver dyb forståelse
- **Karakteristika**: Lange prompts, bred scope, nuanceret analyse

### **3. COMPARATIVE** ⚖️
- **Formål**: Strukturerede sammenligninger
- **Brug**: Spørgsmål der sammenligner love, paragraffer eller koncepter
- **Karakteristika**: Sammenlignende struktur, parallel analyse

### **4. CONCEPTUAL** 🧠
- **Formål**: Begrebsafklaring og konceptuel dybde
- **Brug**: Definitionsspørgsmål og konceptuelle klarificationer
- **Karakteristika**: Fokus på begreber, definitioner, afgrænsninger

### **5. PROCEDURAL** 📋
- **Formål**: Procedurer, regler og praktisk vejledning
- **Brug**: "Hvordan" spørgsmål og procedurel guidance
- **Karakteristika**: Trinvise vejledninger, processuel struktur

### **6. FAST** ⚡
- **Formål**: Hurtige, korte svar
- **Brug**: Simple spørgsmål der ikke kræver dyb analyse
- **Karakteristika**: Minimale prompts, hurtig respons

## 📊 **PROMPT TYPER**

```
QUERY_ANALYSIS      ➜ Analyser juridisk spørgsmål 
DOCUMENT_ANALYSIS   ➜ Analyser fundne dokumenter
FINAL_ANSWER        ➜ Generer finalt svar (multihop)
QUERY_EXPANSION     ➜ Ekspandér søgeforespørgsler
SIMPLE_ANSWER       ➜ Generer simpelt svar (single-hop)
CITATION_ANALYSIS   ➜ Analyser kilder og citationer
```

## 🔄 **INTEGRATION PLAN**

### **FASE 1: Opdater juridisk_rag_langchain.py**
```python
# Nuværende (inline prompts):
self.query_analysis_template = PromptTemplate.from_template("""
Du er en ekspert i dansk skatteret...
""")

# NY tilgang (prompt manager):
from prompt_manager import get_prompt, PromptType, PromptStrategy

def _setup_multihop_chain(self):
    # Vælg strategi baseret på config eller spørgsmål
    strategy = self._determine_strategy(self.config)
    
    self.query_analysis_template = get_prompt(
        PromptType.QUERY_ANALYSIS, 
        strategy
    )
    self.doc_analysis_template = get_prompt(
        PromptType.DOCUMENT_ANALYSIS, 
        strategy
    )
    self.answer_template = get_prompt(
        PromptType.FINAL_ANSWER, 
        strategy
    )
```

### **FASE 2: Dynamisk strategi valg**
```python
def _determine_strategy(self, question: str) -> PromptStrategy:
    """Automatisk strategi valg baseret på spørgsmål"""
    question_lower = question.lower()
    
    # Sammenlignende spørgsmål
    if any(word in question_lower for word in ['forskel', 'sammenlign', 'versus']):
        return PromptStrategy.COMPARATIVE
    
    # Begrebsspørgsmål  
    elif any(word in question_lower for word in ['hvad er', 'definition', 'begrebet']):
        return PromptStrategy.CONCEPTUAL
    
    # Procedurespørgsmål
    elif any(word in question_lower for word in ['hvordan', 'procedure', 'fremgangsmåde']):
        return PromptStrategy.PROCEDURAL
    
    # Default til conservative
    else:
        return PromptStrategy.CONSERVATIVE
```

### **FASE 3: Konfiguration integration**
```python
@dataclass
class LangChainRAGConfig:
    # Eksisterende felter...
    
    # NY prompt konfiguration
    prompt_strategy: PromptStrategy = PromptStrategy.CONSERVATIVE
    auto_prompt_selection: bool = True
    prompt_detail_level: str = "medium"
    prompt_language_style: str = "formal"
```

## 📈 **FORDELE VED NY STRUKTUR**

### **1. Separation of Concerns** 🏗️
- Prompts er adskilt fra business logic
- Lettere at teste og vedligeholde
- Klar ansvarsfordeling

### **2. Fleksibilitet** 🔄
- 6 forskellige strategier til forskellige situationer
- Nem at tilføje nye strategier
- Dynamisk strategi valg

### **3. Genbrugelighed** ♻️
- Samme prompts kan bruges på tværs af moduler
- Centraliseret prompt styring
- Konsistent prompt kvalitet

### **4. Testbarhed** 🧪
- Prompts kan testes isoleret
- A/B testing af forskellige strategier
- Nem benchmark af prompt performance

### **5. Vedligeholdelse** 🔧
- Ét sted at opdatere prompts
- Version kontrol af prompts
- Nem rollback ved problemer

## 🚀 **MIGRATION EKSEMPEL**

### **BEFORE (spredt prompt logic):**
```python
# I juridisk_rag_langchain.py (linje 200-250)
self.query_analysis_template = PromptTemplate.from_template("""
Du er en ekspert i dansk skatteret...
""")

# I intelligent_query_expansion.py (linje 52)
prompt = f"""Du er juridisk assistent...
"""

# I citation_chain.py (linje 27)
self.citation_prompt = PromptTemplate.from_template("""
Du er ekspert i juridiske citationer...
""")
```

### **AFTER (centraliseret prompt management):**
```python
# Alle prompts i prompt_manager.py
# Business logic importerer kun hvad der er nødvendigt

from prompt_manager import get_prompt, PromptType, PromptStrategy

# Automatisk strategi valg
strategy = self._determine_strategy(question)
template = get_prompt(PromptType.QUERY_ANALYSIS, strategy)
```

## 📋 **IMPLEMENTATION CHECKLIST**

### **✅ COMPLETED**
- [x] Skabt `prompt_manager.py` med 6 strategier
- [x] Defineret PromptType og PromptStrategy enums
- [x] Implementeret alle prompt templates
- [x] Skabt utility functions

### **🔄 TODO - INTEGRATION**
- [ ] Opdater `juridisk_rag_langchain.py` til at bruge prompt_manager
- [ ] Opdater `intelligent_query_expansion.py` til at bruge prompt_manager  
- [ ] Implementer automatisk strategi valg
- [ ] Tilføj prompt strategy til LangChainRAGConfig
- [ ] Test alle prompt strategier
- [ ] Dokumenter performance forskelle

### **🧪 TODO - TESTING**
- [ ] Lav test suite for prompt_manager
- [ ] A/B test forskellige strategier på samme spørgsmål
- [ ] Benchmark response kvalitet per strategi
- [ ] Validér at alle prompts fungerer korrekt

### **📈 TODO - OPTIMIZATION**
- [ ] Implementer prompt caching for performance
- [ ] Tilføj metrics for prompt effectiveness
- [ ] Implementer prompt versioning
- [ ] Skab prompt analytics og monitoring

## 💡 **FREMTIDSMULIGHEDER**

### **1. Adaptive Prompts** 🤖
- Machine learning til at optimere prompts
- Automatisk tilpasning baseret på feedback
- Personaliserede prompts per bruger

### **2. Template Inheritance** 🏗️
- Base prompts med specialiserede udvid
- Modulær prompt komposition
- Reusable prompt components

### **3. Multi-Language Support** 🌍
- Samme strategier på forskellige sprog
- Kulturelt tilpassede prompts
- Cross-language consistency

### **4. Advanced Configuration** ⚙️
- Temperature per prompt type
- Max tokens per prompt strategy  
- Dynamic prompt length adjustment

## 🎯 **KONKLUSION**

Det nye prompt management system giver:

1. **Centraliseret kontrol** over alle prompts
2. **Strategisk fleksibilitet** til forskellige situationer  
3. **Nem vedligeholdelse** og opdatering
4. **Bedre testbarhed** og kvalitetssikring
5. **Fremtidssikret arkitektur** for avancerede features

Systemet er klar til integration og vil betydelig forbedre prompt styring og kvalitet i det juridiske RAG system. 