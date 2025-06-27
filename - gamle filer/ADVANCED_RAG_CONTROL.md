# 🧠 AVANCERET RAG KONTROL - JURIDISKE ÅRSAGSKÆDER & SPØRGSMÅLSNEDBRYDNING

Dette er den **avancerede guide** til at styre LLM'en gennem komplekse juridiske ræsonnementer, årsagskæder og systematisk spørgsmålsnedbrydning.

---

## 📋 INDHOLD

1. [Juridiske Årsagskæder](#juridiske-årsagskæder)
2. [Spørgsmålsnedbrydning (Chain-of-Thought)](#spørgsmålsnedbrydning-chain-of-thought)
3. [Multihop Nedbrydningsprompting](#multihop-nedbrydningsprompting)
4. [Kontekstuelt Promptvalg](#kontekstuelt-promptvalg)
5. [Normkæde Følgning](#normkæde-følgning)
6. [⚖️ Juridiske Workflows & Template Learning](#juridiske-workflows--template-learning)
7. [Praktiske Implementeringer](#praktiske-implementeringer)

---

## ⚖️ JURIDISKE ÅRSAGSKÆDER

### Konceptet
Juridiske spørgsmål følger ofte logiske kæder: **betingelse** → **regel** → **anvendelse** → **konklusion**

### Prompt Design for Årsagskæder
```python
LEGAL_CAUSALITY_PROMPT = """Du skal følge den juridiske årsagskæde systematisk:

STEP 1: IDENTIFICER JURIDISK PROBLEM
- Hvad er det præcise juridiske spørgsmål?
- Hvilke retlige begreber er involveret?

STEP 2: FIND RELEVANT RETSGRUNDLAG  
- Hvilke love/paragraffer er relevante?
- Er der hierarki i retskilder?

STEP 3: ANALYSER BETINGELSER
- Hvilke faktuelle betingelser skal være opfyldt?
- Er betingelserne kumulative eller alternative?

STEP 4: ANVEND REGLER PÅ FAKTA
- Hvordan matcher de konkrete fakta reglerne?
- Er der grænsetilfælde eller tvivl?

STEP 5: TRÆK KONKLUSION
- Hvad er det juridiske resultat?
- Er der forbehold eller usikkerheder?

FØLG DENNE KÆDE SYSTEMATISK - SPRING IKKE TRIN OVER.
"""
```

---

## 🔗 SPØRGSMÅLSNEDBRYDNING (CHAIN-OF-THOUGHT)

### Automatisk Nedbrydning af Komplekse Spørgsmål

#### Simple vs Komplekse Spørgsmål
```python
def classify_question_complexity(question: str) -> str:
    """Klassificer spørgsmål for at vælge nedbrydningsstrategi"""
    
    complex_indicators = [
        "forskel mellem", "sammenlign", "hvorfor", "hvordan påvirker",
        "i forhold til", "konsekvenser", "både...og", "eller",
        "betingelser", "forudsætninger", "sammenhæng"
    ]
    
    legal_chain_indicators = [
        "beskatning", "hvis...så", "hvornår kan", "under hvilke omstændigheder",
        "krav til", "procedurer for", "regler om"
    ]
    
    question_lower = question.lower()
    
    if any(indicator in question_lower for indicator in complex_indicators):
        if any(legal in question_lower for legal in legal_chain_indicators):
            return "legal_chain_complex"  # Juridisk årsagskæde
        return "conceptual_complex"       # Begrebsmæssig kompleks
    
    return "simple"                       # Simpel lookup
```

### Chain-of-Thought Prompts

#### For Begrebsafklaring
```python
CONCEPTUAL_CHAIN_PROMPT = """Når du forklarer juridiske begreber, følg denne tankegang:

1. DEFINITION: Hvad betyder det grundlæggende?
2. LOVGRUNDLAG: Hvor er det defineret juridisk?
3. ELEMENTER: Hvilke komponenter består det af?
4. EKSEMPLER: Hvornår anvendes det i praksis?
5. AFGRÆNSNING: Hvad er det IKKE (kontraster)?
6. SAMMENHÆNG: Hvordan relaterer det til andre begreber?

Eksempel tænkning:
"Maskeret udbytte" → Definition fra LL § 16A → Elementer: hovedaktionær + fordel + mindre end armslængde → Eksempel: billig bil-salg → IKKE dividend eller løn → Relaterer til almindelig udbytte og løn
"""
```

#### For Sammenlignende Spørgsmål
```python
COMPARATIVE_CHAIN_PROMPT = """For sammenlignende juridiske spørgsmål, tænk systematisk:

1. IDENTIFICER SAMMENLIGNINGSOBJEKTER
   - Hvad skal sammenlignes præcist?
   - Er det regler, konsekvenser eller procedurer?

2. ETABLER SAMMENLIGNINGSKRITERIER
   - Beskatning: Hvem, hvad, hvornår, hvordan?
   - Procedurer: Krav, frister, konsekvenser?
   - Regler: Omfang, undtagelser, betingelser?

3. SYSTEMATISK GENNEMGANG
   For hvert objekt:
   - Lovgrundlag
   - Betingelser  
   - Konsekvenser
   - Praktisk anvendelse

4. FREMHÆV FORSKELLE OG LIGHEDER
   - Hvad er identisk?
   - Hvad er forskelligt?
   - Hvorfor er der forskel?

5. PRAKTISK BETYDNING
   - Hvornår vælger man den ene over den anden?
   - Hvilke faktorer afgør valget?
"""
```

---

## 🔄 MULTIHOP NEDBRYDNINGSPROMPTING

### Systematisk Multihop Strategi

#### Konfiguration for Nedbrydning
```python
@dataclass 
class ChainOfThoughtConfig(LangChainRAGConfig):
    """Udvidet konfiguration til årsagskæde følgning"""
    
    # Standard RAG config
    enable_multihop: bool = True
    max_hops: int = 4
    
    # Chain-of-thought specifikke
    enable_question_decomposition: bool = True
    decomposition_strategy: str = "legal_causality"  # eller "conceptual", "comparative"
    force_step_by_step: bool = True
    require_intermediate_conclusions: bool = True
    
    # Nedbrydnings prompts
    decomposition_prompt: str = None
    step_validation_prompt: str = None
```

#### Multihop Decomposition Prompts
```python
MULTIHOP_DECOMPOSITION_PROMPTS = {
    
    "legal_causality": """
    OPDEL DETTE JURIDISKE SPØRGSMÅL I LOGISKE TRIN:
    
    Original spørgsmål: {question}
    
    STEP 1: Hvad er kernespørgsmålet?
    → Søg efter: [grundlæggende juridisk regel]
    
    STEP 2: Hvilke betingelser skal opfyldes?  
    → Søg efter: [specifikke krav og betingelser]
    
    STEP 3: Hvordan anvendes reglen praktisk?
    → Søg efter: [eksempler og praksis]
    
    STEP 4: Er der undtagelser eller særregler?
    → Søg efter: [undtagelser og begrænsninger]
    
    Udfør hvert trin separat og byg konklusionen graduelt.
    """,
    
    "comparative": """
    SYSTEMATISK SAMMENLIGNING:
    
    Original spørgsmål: {question}
    
    STEP 1: Identificer sammenligningsobjekter
    → Søg efter: [Definition af første objekt]
    
    STEP 2: Analyser første objekt grundigt  
    → Søg efter: [Regler og konsekvenser for første]
    
    STEP 3: Analyser andet objekt grundigt
    → Søg efter: [Regler og konsekvenser for andet]
    
    STEP 4: Direkte sammenligning
    → Søg efter: [Forskelle og ligheder]
    
    STEP 5: Praktiske konsekvenser
    → Søg efter: [Hvornår vælges hvad]
    """,
    
    "procedural": """
    PROCEDURAL NEDBRYDNING:
    
    Original spørgsmål: {question}
    
    STEP 1: Hvad er procedurens formål?
    → Søg efter: [Baggrund og formål]
    
    STEP 2: Hvem kan igangsætte proceduren?
    → Søg efter: [Berettigelse og krav til parter]
    
    STEP 3: Hvilke trin skal følges?
    → Søg efter: [Procedureregler og frister]
    
    STEP 4: Hvad er konsekvenserne?
    → Søg efter: [Resultater og sanktioner]
    """
}
```

### Step-by-Step Validation
```python
STEP_VALIDATION_PROMPT = """
Efter hvert søgetrin, evaluer:

✅ HAR JEG FUNDET TILSTRÆKKELIG INFORMATION?
- Er kernespørgsmålet besvaret for dette trin?
- Mangler der væsentlige juridiske aspekter?

✅ ER INFORMATIONEN PÅLIDELIG?
- Kommer den fra autoritative kilder (love, bekendtgørelser)?
- Er der konsistens mellem forskelllige kilder?

✅ SKAL JEG FORTSÆTTE TIL NÆSTE TRIN?
- Er grundlaget stabilt nok til at bygge videre?
- Eller skal jeg søge dybere i dette trin først?

Hvis ALLE tre spørgsmål er JA → fortsæt til næste trin
Hvis NEJ til nogen → søg dybere eller justér strategi
"""
```

---

## 🎯 KONTEKSTUELT PROMPTVALG

### Automatisk Strategi Valgskema

#### Implementering af Intelligent Promptvalg
```python
def determine_advanced_strategy(question: str) -> dict:
    """Avanceret strategi valg baseret på spørgsmålsanalyse"""
    
    question_lower = question.lower()
    
    # Analysér spørgsmålstype
    question_type = classify_legal_question_type(question)
    complexity = classify_question_complexity(question)
    legal_domain = detect_legal_domain(question)
    
    strategy_matrix = {
        
        # BEGREBSAFKLARENDE SPØRGSMÅL
        ("conceptual", "simple"): {
            "search_strategy": "semantic_first",
            "multihop": False,
            "max_documents": 3,
            "prompt_type": "conceptual_simple",
            "temperature": 0.2
        },
        
        ("conceptual", "complex"): {
            "search_strategy": "hybrid", 
            "multihop": True,
            "max_hops": 3,
            "max_documents": 5,
            "prompt_type": "conceptual_chain",
            "decomposition": "conceptual",
            "temperature": 0.3
        },
        
        # NORMKÆDE / SAMMENLIGNING
        ("comparative", "complex"): {
            "search_strategy": "hybrid",
            "multihop": True, 
            "max_hops": 4,
            "max_documents": 6,
            "prompt_type": "comparative_chain",
            "decomposition": "comparative",
            "temperature": 0.2
        },
        
        # JURIDISK ÅRSAGSKÆDE
        ("causality", "complex"): {
            "search_strategy": "paragraph_first",
            "multihop": True,
            "max_hops": 4, 
            "max_documents": 7,
            "prompt_type": "legal_causality",
            "decomposition": "legal_causality",
            "temperature": 0.1
        },
        
        # PRÆCIS LOVHENVISNING
        ("reference", "simple"): {
            "search_strategy": "precise_paragraph",
            "multihop": False,
            "max_documents": 2,
            "prompt_type": "precise_legal",
            "temperature": 0.0
        },
        
        # PROCEDURAL SPØRGSMÅL
        ("procedural", "complex"): {
            "search_strategy": "hybrid",
            "multihop": True,
            "max_hops": 4,
            "max_documents": 6,
            "prompt_type": "procedural_chain", 
            "decomposition": "procedural",
            "temperature": 0.1
        }
    }
    
    key = (question_type, complexity)
    return strategy_matrix.get(key, strategy_matrix[("conceptual", "simple")])
```

#### Klassifikation af Juridiske Spørgsmålstyper
```python
def classify_legal_question_type(question: str) -> str:
    """Klassificer juridiske spørgsmålstyper"""
    
    question_lower = question.lower()
    
    # BEGREBSAFKLARENDE
    conceptual_patterns = [
        "hvad er", "hvad betyder", "definition", "forklaring",
        "hvad forstås ved", "betydning af"
    ]
    
    # SAMMENLIGNENDE  
    comparative_patterns = [
        "forskel mellem", "sammenlign", "kontra", "versus", "vs",
        "i forhold til", "modsat", "adskiller sig"
    ]
    
    # ÅRSAGSKÆDE (når-så logik)
    causality_patterns = [
        "hvornår kan", "betingelser for", "forudsætninger",
        "hvis...så", "under hvilke omstændigheder", "krav til"
    ]
    
    # PRÆCIS REFERENCE
    reference_patterns = [
        "§", "paragraf", "stk", "stykke", "nr", "nummer",
        "hvad siger", "indhold af"
    ]
    
    # PROCEDURAL
    procedural_patterns = [
        "hvordan skal", "procedur", "fremgangsmåde", "trin",
        "proces for", "metode til"
    ]
    
    if any(pattern in question_lower for pattern in reference_patterns):
        return "reference"
    elif any(pattern in question_lower for pattern in comparative_patterns):
        return "comparative" 
    elif any(pattern in question_lower for pattern in causality_patterns):
        return "causality"
    elif any(pattern in question_lower for pattern in procedural_patterns):
        return "procedural"
    elif any(pattern in question_lower for pattern in conceptual_patterns):
        return "conceptual"
    else:
        return "conceptual"  # Default
```

---

## 📏 NORMKÆDE FØLGNING

### Juridisk Hierarki Navigation

#### Normkæde Prompt Design
```python
LEGAL_HIERARCHY_PROMPT = """Følg den juridiske normkæde systematisk:

NIVEAU 1: GRUNDLOV/EU-RET
- Er der grundlæggende rettigheder involveret?
- Skal EU-regler overholdes?

NIVEAU 2: LOVNIVEAU  
- Hvilke love er relevante?
- Er der konflikt mellem love?
- Hvilken lov er lex specialis?

NIVEAU 3: BEKENDTGØRELSER/CIRKULÆRER
- Findes der udførende bekendtgørelser?
- Er der vejledninger fra myndigheder?

NIVEAU 4: PRAKSIS 
- Hvordan fortolkes reglerne i praksis?
- Er der relevante afgørelser?

NIVEAU 5: JURIDISK TEORI
- Hvad siger juridisk litteratur?
- Er der usikkerhed i fortolkningen?

START ØVERST OG ARBEJD NED. UNDGÅ AT SPRINGE NIVEAUER OVER.
"""
```

#### Implementering af Normkæde Søgning
```python
class LegalHierarchySearch:
    """Systematisk søgning gennem juridisk hierarki"""
    
    def __init__(self, search_engine):
        self.search_engine = search_engine
        self.hierarchy_levels = [
            ("constitutional", "grundlov, eu-ret, menneskerettigheder"),
            ("statutory", "lov, lovbekendtgørelse"),  
            ("regulatory", "bekendtgørelse, cirkulære, vejledning"),
            ("case_law", "afgørelse, praksis, kendelse"),
            ("doctrine", "kommentar, lærebog, artikel")
        ]
    
    def search_hierarchically(self, question: str, max_per_level: int = 2):
        """Søg systematisk gennem juridisk hierarki"""
        
        all_results = []
        
        for level_name, search_terms in self.hierarchy_levels:
            # Modificer søgning for at prioritere dette niveau
            level_query = f"{question} {search_terms}"
            
            results = self.search_engine.search(
                level_query, 
                limit=max_per_level,
                search_type="semantic"
            )
            
            # Tag kun resultater fra dette niveau
            level_results = self._filter_by_hierarchy_level(results, level_name)
            
            if level_results:
                all_results.extend(level_results)
                
                # Stop hvis vi har fundet autoritative kilder
                if level_name in ["constitutional", "statutory"] and len(level_results) >= 1:
                    break
        
        return all_results
    
    def _filter_by_hierarchy_level(self, results, level):
        """Filtrér resultater baseret på juridisk niveau"""
        
        level_indicators = {
            "constitutional": ["grundlov", "eu-ret", "charter"],
            "statutory": ["lov nr", "lovbekendtgørelse", "§"],
            "regulatory": ["bekendtgørelse", "cirkulære", "vejledning"],
            "case_law": ["afgørelse", "kendelse", "dom"],
            "doctrine": ["kommentar", "lærebog", "artikel"]
        }
        
        indicators = level_indicators.get(level, [])
        filtered = []
        
        for result in results:
            text_lower = result.get('text', '').lower()
            title_lower = result.get('title', '').lower()
            
            if any(indicator in text_lower or indicator in title_lower 
                   for indicator in indicators):
                result['hierarchy_level'] = level
                filtered.append(result)
        
        return filtered
```

---

## 🛠️ PRAKTISKE IMPLEMENTERINGER

### Eksempel 1: Kompleks Sammenlignende Spørgsmål

```python
def example_complex_comparison():
    """Sammenlignende analyse med årsagskæde følgning"""
    
    question = "Hvornår kan en hovedaktionær beskattes af maskeret udbytte efter ligningslovens § 16 A, og hvordan adskiller dette sig skattemæssigt fra beskatning som løn efter statsskatteloven?"
    
    # Automatisk strategi detection
    strategy = determine_advanced_strategy(question)
    print(f"Detekteret strategi: {strategy}")
    
    # Konfiguration baseret på strategi
    config = LangChainRAGConfig(
        model_name="gpt-4o-2024-08-06",
        temperature=strategy['temperature'],
        enable_multihop=strategy['multihop'],
        max_hops=strategy.get('max_hops', 3),
        max_documents_per_hop=strategy['max_documents'],
        search_strategy=strategy['search_strategy']
    )
    
    # Anvend decomposition prompt
    if strategy.get('decomposition'):
        decomp_prompt = MULTIHOP_DECOMPOSITION_PROMPTS[strategy['decomposition']]
        specialized_prompt = decomp_prompt.format(question=question)
        
        print("DECOMPOSITION PROMPT:")
        print(specialized_prompt)
        
        # I praksis: modificer system prompt til at inkludere decomposition
        # config.system_prompt = SYSTEM_PROMPT + specialized_prompt
```

### Eksempel 2: Automatisk Normkæde Navigation

```python
def example_legal_hierarchy_navigation():
    """Navigation gennem juridisk hierarki"""
    
    question = "Kan Skattestyrelsen kræve oplysninger fra banker uden retskendelse?"
    
    # Hierarkisk søgning
    hierarchy_search = LegalHierarchySearch(search_engine)
    hierarchical_results = hierarchy_search.search_hierarchically(question)
    
    print("JURIDISK HIERARKI ANALYSE:")
    
    for result in hierarchical_results:
        level = result.get('hierarchy_level', 'unknown')
        title = result.get('title', 'N/A')
        
        print(f"NIVEAU: {level.upper()}")
        print(f"  Kilde: {title}")
        print(f"  Type: {result.get('type', 'N/A')}")
        print(f"  Indhold: {result.get('text', '')[:100]}...")
        print()
```

### Eksempel 3: Chain-of-Thought med Validation

```python
def example_validated_chain_of_thought():
    """Chain-of-thought med trin validering"""
    
    question = "Hvad er betingelserne for at blive anset som hovedaktionær i ligningslovens forstand?"
    
    # Step-by-step approach
    steps = [
        "Hvad er definitionen af hovedaktionær?",
        "Hvilke ejerforhold udløser hovedaktionærstatus?", 
        "Er der familiesammenlægning af aktier?",
        "Hvilke konsekvenser har hovedaktionærstatus?",
        "Er der undtagelser fra reglerne?"
    ]
    
    accumulated_context = ""
    
    for i, step in enumerate(steps, 1):
        print(f"\n🔍 STEP {i}: {step}")
        
        # Søg for dette specifikke trin
        step_results = search_engine.search(
            f"{step} ligningslov hovedaktionær",
            limit=3,
            search_type="paragraph_first"
        )
        
        # Valider resultater
        validation_score = validate_step_completeness(step, step_results)
        print(f"   Validering: {validation_score}/10")
        
        if validation_score < 7:
            print("   🔄 Insufficient information - søger dybere...")
            # Additional search with broader terms
            step_results.extend(search_engine.search(
                f"hovedaktionær definition skatteret",
                limit=2,
                search_type="semantic"
            ))
        
        # Akkumuler kontekst til næste trin
        accumulated_context += f"Step {i} resultater: {step_results}\n"
        
        print(f"   📄 Fandt {len(step_results)} relevante kilder")

def validate_step_completeness(step_question: str, results: List[Dict]) -> int:
    """Simpel validering af trin komplethed (1-10)"""
    
    if not results:
        return 0
    
    score = 5  # Base score
    
    # Boost for paragraffer
    paragraph_count = sum(1 for r in results if r.get('type') == 'paragraf')
    score += min(paragraph_count * 2, 3)
    
    # Boost for relevante lovområder  
    if any('ligningslov' in r.get('title', '').lower() for r in results):
        score += 2
    
    return min(score, 10)
```

---

## ⚖️ JURIDISKE WORKFLOWS & TEMPLATE LEARNING

### Konceptet: Strukturerede Juridiske Arbejdsgange
`prompt_manager.py` introducerer et komplet system til styring af juridiske workflows - fra grundlæggende informationssøgning til avanceret afgørelsesproduktion med template learning.

### Juridiske Workflow Typer
```python
class JuridiskWorkflow(Enum):
    INFORMATION_LOOKUP = "information_lookup"        # Standard RAG søgning ✅
    LEGAL_DECISION_TYPE1 = "legal_decision_type1"   # Afgørelser med eksisterende templates 🆕
    LEGAL_DECISION_TYPE2 = "legal_decision_type2"   # Nye afgørelsestyper 🆕
    CASE_ANALYSIS = "case_analysis"                 # Systematisk sagsanalyse 🆕
    TEMPLATE_LEARNING = "template_learning"         # Læring fra eksempler 🆕
```

### Avancerede Prompt Typer
```python
# Nye juridiske prompt capabilities:
CASE_STRUCTURE_ANALYSIS = "case_structure_analysis"     # Analyser sagsopbygning
TEMPLATE_MATCHING = "template_matching"                 # Match passende template
DECISION_GENERATION = "decision_generation"             # Generer komplet afgørelse
FACT_EXTRACTION = "fact_extraction"                     # Struktureret faktaudtræk
LEGAL_REASONING = "legal_reasoning"                     # Juridisk argumentation
TEMPLATE_ANALYSIS = "template_analysis"                 # Analyser uploaded templates
```

### Template Learning System

#### Automatisk Template Management
```python
from multihop_rag.prompt_manager import PromptManager, TemplateExample

prompt_manager = PromptManager(templates_dir="juridiske_templates")

# Tilføj eksempel afgørelser for læring
template_examples = [
    {
        "case_type": "skatteansættelse",
        "content": """
        AFGØRELSE I SKATTEANSÆTTELSESSAG
        
        1. SAGSFREMSTILLING
        Skatteyder [navn] har påklaget skatteansættelsen for indkomståret [år].
        
        2. FAKTISKE FORHOLD
        [Beskrivelse af faktuelle omstændigheder]
        
        3. JURIDISK GRUNDLAG
        Efter ligningslovens § [paragraf] er betingelserne...
        
        4. VURDERING
        På baggrund af de faktiske forhold og gældende ret...
        
        5. AFGØRELSE
        Påklagen [imødekommes/afvises] med følgende begrundelse...
        
        6. KILDER
        - Ligningsloven § [paragraffer]
        - Praksis: [Referencer]
        """,
        "structure": ["sagsfremstilling", "fakta", "jura", "vurdering", "afgørelse", "kilder"],
        "sections": {
            "intro": "SAGSFREMSTILLING",
            "facts": "FAKTISKE FORHOLD",
            "law": "JURIDISK GRUNDLAG", 
            "analysis": "VURDERING",
            "decision": "AFGØRELSE",
            "sources": "KILDER"
        },
        "metadata": {
            "domain": "skatteret",
            "complexity": "medium",
            "avg_length": 1200
        }
    }
]

prompt_manager.add_template_examples(template_examples)
# Template bliver automatisk gemt og indekseret for fremtidig brug
```

#### Intelligent Template Matching
```python
# Automatisk matching af sager til passende templates
template_matching_prompt = prompt_manager.get_prompt(
    PromptType.TEMPLATE_MATCHING,
    JuridiskWorkflow.LEGAL_DECISION_TYPE1,
    PromptStrategy.LEARNING
)

# Prompt indeholder automatisk template eksempler og matching logik:
"""
Du er ekspert i template matching baseret på læring fra mange eksempler.

SAGSANALYSE: {case_analysis}
TEMPLATE EKSEMPLER: {template_examples}

Match sagen med det bedste template baseret på:
1. Sagstype og juridisk domæne
2. Kompleksitet og struktur behov
3. Tidligere succesfulde matches

TEMPLATE MATCHING:
{
    "selected_template": "template navn",
    "matching_score": "85%",
    "reasoning": "Sagen matcher [template] fordi...",
    "required_adaptations": ["tilpas sektion X", "udvid juridisk grundlag"]
}
"""
```

### Struktureret Case Analysis

#### Automatisk Sagsanalyse
```python
case_analysis_prompt = prompt_manager.get_prompt(
    PromptType.CASE_STRUCTURE_ANALYSIS,
    JuridiskWorkflow.CASE_ANALYSIS,
    PromptStrategy.STRUCTURED
)

# Prompt design til systematisk sagsanalyse:
"""
Du er juridisk ekspert specialiseret i struktureret sagsanalyse.

SAGSDATA: {case_data}

Analyser sagen systematisk:
1. SAGSTYPE: Identificér type juridisk afgørelse
2. NØGLEFAKTA: Væsentlige faktuelle oplysninger  
3. JURIDISK GRUNDLAG: Relevante love og bestemmelser
4. STRIDSPUNKTER: Hvilke punkter skal afgøres
5. DOKUMENTATION: Nødvendig dokumentation/beviser
6. TEMPLATE: Anbefalet afgørelsesskabelon

STRUKTURERET ANALYSE:
{
    "case_type": "type af sag",
    "key_facts": ["faktum 1", "faktum 2"],
    "legal_basis": ["lov § paragraf"],
    "disputed_points": ["stridspunkt 1"],
    "required_documentation": ["dokument type"],
    "recommended_template": "template navn",
    "complexity_level": "simpel/middel/kompleks"
}
"""
```

#### Struktureret Faktaudtræk
```python
fact_extraction_prompt = prompt_manager.get_prompt(
    PromptType.FACT_EXTRACTION,
    JuridiskWorkflow.CASE_ANALYSIS,
    PromptStrategy.STRUCTURED
)

# Systematisk udtræk af juridisk relevante fakta:
"""
STRUKTURERET FAKTAUDTRÆK:
{
    "parties": {"navn": "rolle i sagen"},
    "dates": {"begivenhed": "dato"},
    "amounts": {"beskrivelse": "beløb DKK"},
    "actions": ["hvad der skete"],
    "documents": ["relevante dokumenter"],
    "context": "baggrund og omstændigheder"
}
"""
```

### Decision Generation Workflows

#### Automatisk Afgørelsesproduktion
```python
# Komplet workflow for afgørelsesproduktion
decision_prompt = prompt_manager.get_prompt(
    PromptType.DECISION_GENERATION,
    JuridiskWorkflow.LEGAL_DECISION_TYPE1,
    PromptStrategy.STRUCTURED
)

# System genererer strukturerede afgørelser baseret på:
"""
SAGSDATA: {case_data}
SAGSANALYSE: {case_analysis}  
VALGT TEMPLATE: {selected_template}
JURIDISK GRUNDLAG: {legal_research}

Skriv komplet juridisk afgørelse der følger struktur:
1. SAGSFREMSTILLING - Objektiv beskrivelse
2. FAKTISKE FORHOLD - Relevante og verificerede fakta
3. JURIDISK GRUNDLAG - Anvendelige love og bestemmelser
4. VURDERING - Juridisk analyse og subsumption
5. AFGØRELSE - Klar konklusion med begrundelse
6. KILDER - Præcise juridiske referencer

Følg template struktur og inkludér alle juridiske elementer.
"""
```

#### Læringsbaseret Afgørelser
```python
learning_decision_prompt = prompt_manager.get_prompt(
    PromptType.DECISION_GENERATION,
    JuridiskWorkflow.LEGAL_DECISION_TYPE1,
    PromptStrategy.LEARNING
)

# Lærer fra tidligere afgørelser og tilpasser:
"""
LIGNENDE AFGØRELSER: {similar_decisions}
TEMPLATE EKSEMPLER: {template_examples}

Skriv afgørelse der:
1. Følger mønstre fra de bedste eksempler
2. Tilpasser sprog og struktur til nuværende sag
3. Lærer fra tidligere succesfulde formuleringer
4. Integrerer bedste praksis fra template biblioteket
"""
```

### Advanced Workflow Configuration

#### Workflow Konfiguration
```python
from multihop_rag.prompt_manager import WorkflowConfig, JuridiskWorkflow, PromptStrategy

# Konfiguration for juridisk sagsbehandling
config = WorkflowConfig(
    workflow=JuridiskWorkflow.CASE_ANALYSIS,
    strategy=PromptStrategy.STRUCTURED,
    template_path="templates/skatteansættelse",
    max_context_length=15000,
    include_examples=True,
    detail_level="high",
    language_style="formal",
    citation_style="detailed", 
    output_format="structured"  # JSON + narrative
)

# Brug konfiguration
prompt = prompt_manager.get_prompt(
    PromptType.CASE_STRUCTURE_ANALYSIS,
    config.workflow,
    config.strategy,
    config=config
)
```

#### Template Enhancement
```python
# System tilføjer automatisk template eksempler til prompts
enhanced_prompt = prompt_manager._enhance_with_templates(
    base_prompt,
    JuridiskWorkflow.LEGAL_DECISION_TYPE1,
    PromptType.DECISION_GENERATION
)

# Resulterer i prompt der inkluderer:
"""
TEMPLATE EKSEMPLER:
EKSEMPEL 1:
Struktur: sagsfremstilling, vurdering, afgørelse
Indhold: I sag om maskeret udbytte... [første 500 tegn]
---
EKSEMPEL 2:
Struktur: fakta, jura, konklusion  
Indhold: Skatteyder har påklaget... [første 500 tegn]
---
"""
```

### Integration med Eksisterende Avancerede Funktioner

#### Kombination med Chain-of-Thought
```python
# Kombiner juridiske workflows med årsagskæde følgning
if strategy.get('decomposition') == 'legal_causality':
    # Workflow system kan integrere med eksisterende CoT prompts
    workflow_prompt = prompt_manager.get_prompt(
        PromptType.LEGAL_REASONING,
        JuridiskWorkflow.CASE_ANALYSIS
    )
    
    # Kombiner med årsagskæde logic:
    combined_prompt = f"""
    {LEGAL_CAUSALITY_PROMPT}
    
    WORKFLOW SPECIFIC GUIDANCE:
    {workflow_prompt.template}
    
    FØLG BÅDE årsagskæde OG workflow struktur systematisk.
    """
```

#### Integration med Spørgsmålsklassifikation
```python
# Automatisk workflow valg baseret på spørgsmålstype
def determine_workflow_strategy(question: str) -> dict:
    question_type = classify_legal_question_type(question)
    
    workflow_mapping = {
        "conceptual": JuridiskWorkflow.INFORMATION_LOOKUP,
        "comparative": JuridiskWorkflow.INFORMATION_LOOKUP,
        "causality": JuridiskWorkflow.CASE_ANALYSIS,  # Kompleks analyse
        "reference": JuridiskWorkflow.INFORMATION_LOOKUP,
        "procedural": JuridiskWorkflow.CASE_ANALYSIS
    }
    
    # Hvis spørgsmål indeholder "afgørelse" eller "beslutning"
    if any(word in question.lower() for word in ["afgørelse", "beslutning", "dom"]):
        return {
            "workflow": JuridiskWorkflow.LEGAL_DECISION_TYPE1,
            "strategy": PromptStrategy.STRUCTURED,
            "template_learning": True
        }
    
    return {
        "workflow": workflow_mapping.get(question_type, JuridiskWorkflow.INFORMATION_LOOKUP),
        "strategy": PromptStrategy.CONSERVATIVE,
        "template_learning": False
    }
```

### Praktisk Implementation

#### Komplet Workflow Pipeline
```python
class JuridiskWorkflowManager:
    """Komplet management af juridiske workflows"""
    
    def __init__(self, templates_dir: str = "templates"):
        self.prompt_manager = PromptManager(templates_dir)
        self.search_engine = SearchEngine()
        
    def process_legal_case(self, case_data: str, workflow_type: str = "auto"):
        """Komplet sagsbehandling workflow"""
        
        # 1. Determine workflow type
        if workflow_type == "auto":
            workflow_strategy = determine_workflow_strategy(case_data)
            workflow = workflow_strategy['workflow']
        else:
            workflow = JuridiskWorkflow(workflow_type)
        
        # 2. Case analysis
        case_analysis = self._analyze_case(case_data, workflow)
        
        # 3. Template matching (hvis relevant)
        if workflow in [JuridiskWorkflow.LEGAL_DECISION_TYPE1, JuridiskWorkflow.LEGAL_DECISION_TYPE2]:
            template_match = self._match_template(case_analysis, workflow)
        
        # 4. Legal research
        legal_research = self._conduct_legal_research(case_analysis)
        
        # 5. Generate decision/answer
        result = self._generate_output(case_analysis, legal_research, workflow)
        
        return result
    
    def _analyze_case(self, case_data: str, workflow: JuridiskWorkflow):
        case_prompt = self.prompt_manager.get_prompt(
            PromptType.CASE_STRUCTURE_ANALYSIS,
            workflow,
            PromptStrategy.STRUCTURED
        )
        # Kør analyse med prompt...
        return case_analysis
    
    def _match_template(self, case_analysis: dict, workflow: JuridiskWorkflow):
        template_prompt = self.prompt_manager.get_prompt(
            PromptType.TEMPLATE_MATCHING,
            workflow,
            PromptStrategy.LEARNING
        )
        # Kør template matching...
        return template_match
    
    def _generate_output(self, case_analysis: dict, legal_research: list, workflow: JuridiskWorkflow):
        if workflow == JuridiskWorkflow.LEGAL_DECISION_TYPE1:
            # Generer struktureret afgørelse
            decision_prompt = self.prompt_manager.get_prompt(
                PromptType.DECISION_GENERATION,
                workflow,
                PromptStrategy.STRUCTURED
            )
            # Kør afgørelsesgenerering...
        else:
            # Standard information lookup
            answer_prompt = self.prompt_manager.get_prompt(
                PromptType.FINAL_ANSWER,
                JuridiskWorkflow.INFORMATION_LOOKUP,
                PromptStrategy.CONSERVATIVE
            )
            # Kør standard besvarelse...
        
        return result

# Brug:
workflow_manager = JuridiskWorkflowManager("skatteansættelse_templates")

case_data = """
Skatteyder X har modtaget en bil fra sit 100% ejede selskab til en pris af 50.000 kr., 
mens markedsværdien er 150.000 kr. Skattestyrelsen vil beskatte forskellen som maskeret udbytte.
"""

result = workflow_manager.process_legal_case(case_data, workflow_type="auto")
# Auto-detekterer CASE_ANALYSIS workflow og kører komplet pipeline
```

---

## 🎯 SAMMENFATNING AF AVANCERET KONTROL

### Nye Kontrolpunkter Tilføjet

1. **Årsagskæde Følgning** 
   - Systematisk juridisk ræsonnement
   - Step-by-step logik enforcement

2. **Intelligent Spørgsmålsanalyse**
   - Automatisk klassifikation af juridiske spørgsmålstyper
   - Kontekstuel strategi valg

3. **Multihop Decomposition**
   - Struktureret nedbrydning af komplekse spørgsmål
   - Validering af hver step

4. **Normkæde Navigation**
   - Hierarkisk søgning gennem juridisk system
   - Autoritative kilder prioritering

5. **Chain-of-Thought Prompting**
   - Tvinger systematisk tænkning
   - Forhindrer spring i logikken

6. **⚖️ Juridiske Workflows**
   - 5 specialiserede juridiske arbejdsgange
   - Centraliseret prompt management system

7. **🏗️ Template Learning System**
   - Automatisk læring fra eksisterende afgørelser
   - Intelligent template matching og adaptation

8. **📊 Struktureret Case Analysis**
   - Systematisk sagsbehandling og faktaudtræk
   - Automatisk afgørelsesproduktion

### Integration Punkter

```python
# Fuld integration eksempel med alle nye funktioner
config = ChainOfThoughtConfig(
    # Standard RAG
    model_name="gpt-4o-2024-08-06",
    temperature=0.1,
    
    # Multihop
    enable_multihop=True,
    max_hops=4,
    
    # Avanceret kontrol
    enable_question_decomposition=True,
    decomposition_strategy="legal_causality", 
    force_step_by_step=True,
    require_intermediate_conclusions=True
)

# Workflow management
prompt_manager = PromptManager(templates_dir="skatteansættelse_templates")

# Komplet integreret system
workflow_rag = WorkflowIntegratedRAG(
    config=config,
    templates_dir="skatteansættelse_templates"
)

# System kan nu:
# 1. Automatisk detektere spørgsmålstype og workflow
# 2. Følge juridiske årsagskæder systematisk
# 3. Bruge template learning til afgørelser
# 4. Validere hvert trin i processen
# 5. Navigere juridisk hierarki intelligent
# 6. Producere strukturerede juridiske afgørelser
```

**Med disse udvidelser har du nu kontrol over de mest sofistikerede aspekter af juridisk LLM ræsonnement, PLUS komplet workflow management og template learning capabilities! 🧠⚖️🏗️** 