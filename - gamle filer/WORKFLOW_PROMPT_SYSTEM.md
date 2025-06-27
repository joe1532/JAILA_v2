# 🏛️ WORKFLOW-BASERET PROMPT SYSTEM

## 📋 **OVERSIGT**

Jeg har redesignet prompt systemet til at håndtere forskellige juridiske workflows, herunder både traditionel informationssøgning og struktureret juridisk dokumentproduktion med template-baseret læring.

## 🎯 **ARBEJDSFLOW TYPER**

### **1. INFORMATION_LOOKUP** 🔍
- **Formål**: Traditionel RAG - søg juridisk information
- **Input**: Juridisk spørgsmål
- **Output**: Præcis, kildebaseret information
- **Eksempel**: "Hvad er skattefriheden for personalegoder?"

### **2. LEGAL_DECISION_TYPE1** ⚖️ 
- **Formål**: Juridiske afgørelser med template læring
- **Input**: Sagsdata + fakta + juridisk grundlag
- **Output**: Struktureret juridisk afgørelse
- **Templates**: Lærer fra dine 50+ uploaded afgørelser

### **3. LEGAL_DECISION_TYPE2** 📋
- **Formål**: Andre afgørelsestyper (fremtidigt)
- **Input**: TBD baseret på dine behov
- **Output**: Struktureret afgørelse med anden struktur

### **4. CASE_ANALYSIS** 🔬
- **Formål**: Sagsanalyse og forberedelse
- **Input**: Rådata og sagsoplysninger
- **Output**: Struktureret sagsanalyse

### **5. TEMPLATE_LEARNING** 🧠
- **Formål**: Analyse og læring fra uploaded templates
- **Input**: Template dokumenter
- **Output**: Strukturerede templates til brug

## 🔧 **PROMPT KOMPONENTER**

### **Information Lookup Prompts (eksisterende RAG)**
```
QUERY_ANALYSIS      → Analyser juridisk spørgsmål
FINAL_ANSWER        → Generer svar baseret på dokumenter
```

### **Legal Decision Prompts (nye)**
```
CASE_STRUCTURE_ANALYSIS  → Analyser sagsstruktur og type
TEMPLATE_MATCHING        → Find passende afgørelsesskabelon  
DECISION_GENERATION      → Generer juridisk afgørelse
FACT_EXTRACTION          → Udtræk struktureret faktainfo
LEGAL_REASONING          → Juridisk argumentation
TEMPLATE_ANALYSIS        → Analyser uploaded templates
```

## 📊 **PROMPT STRATEGIER**

### **STRUCTURED** 🏗️
- Template-baseret tilgang
- Klar struktur og format
- Til juridiske afgørelser

### **LEARNING** 🧠  
- Lærer fra eksempler og templates
- Tilpasser til lignende sager
- Machine learning tilgang

### **CONSERVATIVE** 🛡️
- Præcis og forsigtig
- Kun dokumenterede fakta
- Til kritisk informationssøgning

### **EXPLORATORY** 🔍
- Bred og omfattende analyse
- Udforskende tilgang
- Til komplekse juridiske spørgsmål

### **FAST** ⚡
- Hurtige, korte prompts
- Til simple opgaver

## 💾 **TEMPLATE SYSTEM**

### **Template Structure**
```json
{
  "case_type": "type1",
  "content": "Komplet afgørelsestekst...",
  "structure": ["Sagsfremstilling", "Faktiske forhold", "Juridisk grundlag"],
  "sections": {
    "introduction": "Indledende tekst...",
    "facts": "Faktabeskrivelse...",
    "legal_basis": "Juridisk grundlag..."
  },
  "metadata": {
    "complexity": "medium",
    "law_areas": ["skatteret", "selskabsret"],
    "author": "expert"
  }
}
```

### **Template Learning Process**
1. **Upload** af 50+ eksisterende afgørelser
2. **Analyse** af struktur og mønstre med `TEMPLATE_ANALYSIS` prompt
3. **Kategorisering** efter case_type (type1, type2, etc.)
4. **Lagring** i struktureret format
5. **Integration** i decision generation prompts

## 🔄 **WORKFLOW PROCESS**

### **Type 1 Juridisk Afgørelse**
```
1. FACT_EXTRACTION
   Input: Rådata fra sag
   Output: Strukturerede fakta

2. CASE_STRUCTURE_ANALYSIS  
   Input: Sagsdata
   Output: Sagstype og struktur

3. TEMPLATE_MATCHING
   Input: Sagsanalyse + tilgængelige templates
   Output: Bedst matchende template

4. LEGAL_REASONING
   Input: Fakta + juridisk grundlag
   Output: Juridisk argumentation

5. DECISION_GENERATION
   Input: Alt ovenstående + templates
   Output: Komplet juridisk afgørelse
```

## 🚀 **IMPLEMENTERING**

### **Brug af Workflow System**
```python
from prompt_manager import (
    PromptManager, JuridiskWorkflow, PromptType, 
    PromptStrategy, create_workflow_config
)

# Opret prompt manager
pm = PromptManager(templates_dir="juridiske_templates")

# For informationssøgning (eksisterende)
query_prompt = pm.get_prompt(
    PromptType.QUERY_ANALYSIS,
    JuridiskWorkflow.INFORMATION_LOOKUP,
    PromptStrategy.CONSERVATIVE
)

# For juridisk afgørelse  
decision_prompt = pm.get_prompt(
    PromptType.DECISION_GENERATION,
    JuridiskWorkflow.LEGAL_DECISION_TYPE1,
    PromptStrategy.STRUCTURED  # Automatisk enhanced med templates
)
```

### **Template Upload Process**
```python
# Analyser uploaded templates
template_analysis_prompt = pm.get_prompt(
    PromptType.TEMPLATE_ANALYSIS,
    JuridiskWorkflow.TEMPLATE_LEARNING
)

# Tilføj templates til systemet
pm.add_template_examples([
    {
        "case_type": "type1",
        "content": "Template indhold...",
        "structure": ["Sagsfremstilling", "Vurdering", "Afgørelse"],
        "sections": {...},
        "metadata": {...}
    }
])
```

## 📁 **MAPPESTRUKTUR**

```
📁 multihop_rag/
├── prompt_manager.py              ⭐ (REDESIGNED - workflow support)
├── juridisk_rag_langchain.py      📝 (SKAL OPDATERES)
├── workflow_orchestrator.py       🆕 (NY - workflow styring)
│
📁 juridiske_templates/             🆕 (NY - template storage)
├── type1_1.json                   📄 (Template eksempel 1)
├── type1_2.json                   📄 (Template eksempel 2)
└── ...                            📄 (50+ templates)
│
📁 output_juridiske_afgorelser/     🆕 (NY - genererede afgørelser)
├── sag_2024_001.md               📄 (Genereret afgørelse)
└── ...
```

## 🎯 **NÆSTE SKRIDT**

### **1. Template Upload System** 📤
Vi skal bygge et system til at:
- Parse dine 50+ eksisterende afgørelser
- Analysere struktur og mønstre
- Konvertere til JSON format
- Kategorisere efter type

### **2. Workflow Orchestrator** 🎭
```python
class WorkflowOrchestrator:
    def process_information_lookup(self, question: str):
        # Eksisterende RAG workflow
        
    def process_legal_decision_type1(self, case_data: dict):
        # 1. Extract facts
        # 2. Analyze case structure  
        # 3. Match template
        # 4. Generate decision
        
    def process_template_learning(self, uploaded_files: list):
        # Analyser og integrer nye templates
```

### **3. Integration med Eksisterende System** 🔗
- Opdater `juridisk_rag_langchain.py` til at bruge workflow system
- Tilføj workflow valg baseret på input type
- Bevar eksisterende RAG funktionalitet

## 💡 **EKSEMPEL SCENARIOS**

### **Scenario 1: Traditionel Informationssøgning**
```
Input: "Hvad er fristen for indsendelse af selvangivelse?"
Workflow: INFORMATION_LOOKUP
Prompts: QUERY_ANALYSIS → FINAL_ANSWER
Output: Præcis svar med kildehenvisninger
```

### **Scenario 2: Juridisk Afgørelse Type 1**
```
Input: {
  "case_data": "Skatteyder har ikke indsendt...",
  "parties": ["Person A", "SKAT"],
  "amounts": {"manglende_skat": "50000 DKK"}
}
Workflow: LEGAL_DECISION_TYPE1
Prompts: FACT_EXTRACTION → CASE_ANALYSIS → TEMPLATE_MATCHING → DECISION_GENERATION
Output: Komplet struktureret afgørelse med template-baseret format
```

### **Scenario 3: Template Learning**
```
Input: [50 PDF afgørelser]
Workflow: TEMPLATE_LEARNING  
Prompts: TEMPLATE_ANALYSIS (per dokument)
Output: Strukturerede JSON templates til fremtidig brug
```

## 🔒 **QUALITY ASSURANCE**

### **Template Kvalitet**
- Automatisk kvalitetsvurdering af templates
- Validering af juridisk struktur
- Konsistenstjek på tværs af templates

### **Output Validering**  
- Struktureret format validation
- Juridisk koherens check
- Kildehenvisning verification

## 🎉 **SAMMENFATNING**

Det nye workflow-baserede system giver dig:

1. **Fleksibilitet**: Forskellige workflows til forskellige opgaver
2. **Template Learning**: Lærer fra dine eksisterende afgørelser  
3. **Struktureret Output**: Konsistent format på juridiske afgørelser
4. **Skalerbarhed**: Nem tilføjelse af nye workflow typer
5. **Kvalitetssikring**: Indbygget validering og kvalitetskontrol

Systemet er klar til at udvide dit RAG system fra ren informationssøgning til fuld juridisk dokumentproduktion! 🚀 