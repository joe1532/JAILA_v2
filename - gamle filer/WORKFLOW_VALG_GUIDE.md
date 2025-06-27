# WORKFLOW VALG GUIDE - Juridisk RAG System

## Oversigt over Workflows

Systemet har **5 hovedworkflows** til forskellige juridiske opgaver:

### 1. **INFORMATION_LOOKUP** 📚
**Brug til:** Klassisk juridisk informationssøgning
- Spørgsmål om lovbestemmelser
- Opslag i paragraffer og noter
- Generel juridisk research

**Eksempler:**
- "Hvad siger § 15 i selskabsskatteloven?"
- "Regler for koncernselskaber"
- "Hvornår gælder CFC-reglerne?"

### 2. **LEGAL_DECISION_TYPE1** ⚖️
**Brug til:** Strukturerede juridiske afgørelser med template-læring
- Input af faktuelle oplysninger → struktureret afgørelse
- Bruger templates fra dine 50+ eksisterende afgørelser
- Følger 5-trins proces

**Eksempler:**
- "Selskab A ejer 60% af selskab B i Tyskland..."
- "Vurder skattemæssige konsekvenser af fusion"
- "Afgør om CFC-reglerne finder anvendelse"

### 3. **LEGAL_DECISION_TYPE2** 🚧
**Brug til:** Fremtidige afgørelsestyper (ikke defineret endnu)
- Placeholder for kommende behov
- Kan tilpasses specifikke workflow-typer senere

### 4. **CASE_ANALYSIS** 🔍
**Brug til:** Forberedelse og analyse af sager
- Strukturering af komplekse juridiske sager
- Identificering af centrale juridiske spørgsmål
- Forberedelse til afgørelser

### 5. **TEMPLATE_LEARNING** 🎓
**Brug til:** Læring fra uploadede dokumenter
- Analyse af eksisterende afgørelser
- Ekstrahering af struktur og mønstre
- Opbygning af template-bibliotek

---

## Valg af Workflow - Beslutningstræ

### START: Hvad vil du opnå?

#### A) **Søge information?** → `INFORMATION_LOOKUP`
- Du skal bruge eksisterende viden
- Klassiske "hvad siger loven" spørgsmål
- Research og opslag

#### B) **Producere en afgørelse?** → `LEGAL_DECISION_TYPE1`
- Du har faktuelle input
- Skal lave struktureret juridisk afgørelse
- Ønsker at bruge templates fra eksisterende afgørelser

#### C) **Analysere en sag?** → `CASE_ANALYSIS`
- Kompleks sag der skal struktureres
- Identificere juridiske problemstillinger
- Forberede til senere afgørelse

#### D) **Lære fra dokumenter?** → `TEMPLATE_LEARNING`
- Upload af eksisterende afgørelser
- Ekstrahering af strukturer og mønstre
- Opbygning af template-bibliotek

---

## Strategier per Workflow

### INFORMATION_LOOKUP Strategier:
- **CONSERVATIVE**: Præcis, fokuseret søgning
- **EXPLORATORY**: Bred, udforskende tilgang  
- **FAST**: Hurtige, korte svar

### LEGAL_DECISION_TYPE1 Strategier:
- **STRUCTURED**: Template-baseret afgørelser
- **LEARNING**: Baseret på eksempler fra uploaded afgørelser

### CASE_ANALYSIS Strategier:
- **EXPLORATORY**: Bred analyse af sag
- **STRUCTURED**: Systematisk strukturering

---

## Praktiske Eksempler

### Scenario 1: "Hvad siger § 32, stk. 6 i selskabsskatteloven?"
**Valg:** `INFORMATION_LOOKUP` med `CONSERVATIVE` strategi
**Begrundelse:** Klassisk opslag - præcis og fokuseret

### Scenario 2: "Selskab A ejer 75% af selskab B i Tyskland. Selskab B har overskud på 2 mio. EUR. Skal CFC-reglerne anvendes?"
**Valg:** `LEGAL_DECISION_TYPE1` med `STRUCTURED` strategi
**Begrundelse:** Faktuelle input der skal resultere i struktureret afgørelse

### Scenario 3: "Analyser denne komplekse internationale fusionsstruktur"
**Valg:** `CASE_ANALYSIS` med `EXPLORATORY` strategi  
**Begrundelse:** Kompleks sag der skal struktureres og analyseres

### Scenario 4: Upload af 50 eksisterende afgørelser
**Valg:** `TEMPLATE_LEARNING` med `LEARNING` strategi
**Begrundelse:** Læring fra eksisterende dokumenter

---

## Implementation Guide

### I koden kan du vælge workflow sådan:

```python
from multihop_rag.workflow_orchestrator import WorkflowOrchestrator
from multihop_rag.prompt_manager import JuridiskWorkflow, PromptStrategy

# 1. Information lookup
orchestrator = WorkflowOrchestrator()
result = orchestrator.process_information_lookup(
    query="Hvad siger § 15 i selskabsskatteloven?",
    workflow=JuridiskWorkflow.INFORMATION_LOOKUP,
    strategy=PromptStrategy.CONSERVATIVE
)

# 2. Legal decision
result = orchestrator.process_legal_decision(
    input_facts="Selskab A ejer 60% af selskab B...",
    workflow=JuridiskWorkflow.LEGAL_DECISION_TYPE1,
    strategy=PromptStrategy.STRUCTURED
)
```

---

## Anbefaling for Manual Valg

**For nu:** Implementer en simpel menu i hovedprogrammet:

```
🎯 VÆLG WORKFLOW:
1. Information Lookup (søg juridisk information)
2. Legal Decision Type 1 (lav struktureret afgørelse)  
3. Case Analysis (analyser kompleks sag)
4. Template Learning (lær fra dokumenter)

Indtast nummer (1-4):
```

**Fremtidigt:** Kan udvides med intelligent automatisk valg baseret på input-analyse. 