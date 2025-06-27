# 🧠 JAILA AI-Agent - Komplet Logik og Kontrolpunkter
**Detaljeret Guide til Agent Ræsonnering og Påvirkningspunkter**

---

## 📋 **OVERSIGT**

Denne guide viser **ALLE** steder i JAILA AI-Agent systemet hvor logikken kan påvirkes, justeres eller kontrolleres. Fra prompts til beslutningslogik til output formatering - alt er dokumenteret for maksimal kontrol.

---

## 🔄 **AGENT PIPELINE FLOW**

```
Input Document (.md/.pdf/.docx/.txt)
    ↓
🔧 [CONTROL POINT 1] Document Processing Configuration
    ↓
Phase 1: Document Processing & Fact Extraction
    ↓ 
🔧 [CONTROL POINT 2] Entity Recognition Patterns
    ↓
🔧 [CONTROL POINT 3] Fact Extraction Prompts
    ↓
Phase 2: Problem Decomposition  
    ↓
🔧 [CONTROL POINT 4] Legal Issue Classification Logic
    ↓
🔧 [CONTROL POINT 5] Research Question Generation Prompts
    ↓
Phase 3: Research Orchestration
    ↓
🔧 [CONTROL POINT 6] Tool Selection Logic
    ↓
🔧 [CONTROL POINT 7] RAG Query Construction
    ↓
Phase 4: Legal Reasoning
    ↓
🔧 [CONTROL POINT 8] Reasoning Mode Selection
    ↓
🔧 [CONTROL POINT 9] Legal Reasoning Prompts
    ↓
🔧 [CONTROL POINT 10] Report Generation Templates
    ↓
Output: Structured Legal Analysis
```

---

## 🔧 **CONTROL POINT 1: Document Processing Configuration**

### **Lokation**: `core/ai_agent/document_processing/document_processor.py`

### **Konfigurationer**:
```python
class DocumentProcessor:
    def __init__(self):
        self.supported_formats = {
            '.pdf': self._process_pdf,
            '.docx': self._process_docx, 
            '.txt': self._process_txt,
            '.md': self._process_md
        }
        
        # PÅVIRKNINGSPUNKT: Tilføj nye formater her
        self.max_file_size = 50 * 1024 * 1024  # 50MB limit
        self.encoding = 'utf-8'
```

### **Påvirkningspunkter**:
- **Understøttede formater**: Tilføj nye fil typer
- **Fil størrelse grænser**: Juster `max_file_size`
- **Text encoding**: Skift `encoding` for forskellige sprog
- **Preprocessing**: Tilføj custom text cleaning i `_clean_text()`

---

## 🔧 **CONTROL POINT 2: Entity Recognition Patterns**

### **Lokation**: `core/ai_agent/document_processing/entity_recognizer.py`

### **Entity Type Patterns**:
```python
class EntityRecognizer:
    def __init__(self):
        # PÅVIRKNINGSPUNKT: Tilføj/rediger entity patterns
        self.entity_patterns = {
            'PERSON': [
                r'\b([A-ZÆØÅ][a-zæøå]+(?:\s+[A-ZÆØÅ][a-zæøå]+)*)\b',
                r'\b(Hr\.|Fru|Dr\.|Advokat)\s+([A-ZÆØÅ][a-zæøå]+)\b'
            ],
            'DATE': [
                r'\b(\d{1,2}\.\s*\w+\s*\d{4})\b',
                r'\b(\d{1,2}[/-]\d{1,2}[/-]\d{4})\b',
                r'\b(januar|februar|marts|april|maj|juni|juli|august|september|oktober|november|december)\s+\d{4}\b'
            ],
            'MONEY': [
                r'\b(\d+(?:\.\d{3})*(?:,\d{2})?\s*(?:kr\.|kroner|DKK))\b',
                r'\b(kr\.\s*\d+(?:\.\d{3})*(?:,\d{2})?)\b'
            ],
            'PARAGRAPH': [
                r'(§\s*\d+(?:,\s*stk\.\s*\d+)?(?:,\s*nr\.\s*\d+)?)',
                r'(artikel\s+\d+)',
                r'(kapitel\s+\d+)'
            ],
            'ORGANIZATION': [
                r'\b([A-ZÆØÅ][a-zæøå]+(?:\s+[A-Z][a-z]+)*\s+(?:A/S|ApS|I/S|K/S|Fond|Forening))\b',
                r'\b(Skatteministeriet|SKAT|Skattestyrelsen)\b'
            ],
            'LOCATION': [
                r'\b(Danmark|Sverige|Norge|Tyskland|Frankrig|Storbritannien|USA|Østrig)\b',
                r'\b([A-ZÆØÅ][a-zæøå]+(?:\s+[A-ZÆØÅ][a-zæøå]+)*\s+Kommune)\b'
            ]
        }
        
        # PÅVIRKNINGSPUNKT: Juster confidence thresholds
        self.confidence_thresholds = {
            'PERSON': 0.8,
            'DATE': 0.9,
            'MONEY': 0.85,
            'PARAGRAPH': 0.95,
            'ORGANIZATION': 0.75,
            'LOCATION': 0.8
        }
```

### **Påvirkningspunkter**:
- **Nye Entity Types**: Tilføj nye kategorier til `entity_patterns`
- **Pattern Justering**: Rediger regex patterns for bedre matching
- **Confidence Thresholds**: Juster grænser for entity acceptance
- **Sprog Support**: Tilføj patterns for andre sprog

---

## 🔧 **CONTROL POINT 3: Fact Extraction Prompts**

### **Lokation**: `core/ai_agent/document_processing/document_processor.py`

### **Fact Extraction Prompt**:
```python
def _extract_facts_with_llm(self, text: str) -> List[Dict]:
    # PÅVIRKNINGSPUNKT: Tilpas fact extraction prompt
    prompt = f"""
Du er en juridisk ekspert der skal ekstraktere faktuelle oplysninger fra juridiske dokumenter.

INSTRUKTIONER:
1. Identificer ALLE faktuelle påstande i teksten
2. Fokuser på juridisk relevante fakta
3. Ignorer spekulationer og juridiske konklusioner
4. Bedøm confidence for hvert faktum (0.0-1.0)

KATEGORIER AF FAKTA:
- Personlige forhold (navn, alder, bopæl, familie)
- Økonomiske forhold (indkomst, formue, gæld, transaktioner)
- Tidsmæssige forhold (datoer, perioder, frister)
- Juridiske forhold (kontrakter, aftaler, beslutninger)
- Faktiske handlinger (køb, salg, flytning, arbejde)

TEKST TIL ANALYSE:
{text}

Returner kun JSON format:
[
    {{
        "fact": "Konkret faktuel påstand",
        "fact_type": "kategori",
        "confidence": 0.0-1.0,
        "source_text": "original tekst",
        "context": "sammenhæng"
    }}
]
"""
```

### **Påvirkningspunkter**:
- **Fact Categories**: Tilføj/rediger kategorier af fakta
- **Confidence Criteria**: Definer hvad der giver høj/lav confidence
- **Language Style**: Juster prompt sprog og tone
- **Output Format**: Ændre JSON struktur for facts

---

## 🔧 **CONTROL POINT 4: Legal Issue Classification Logic**

### **Lokation**: `core/ai_agent/agents/problem_decomposer.py`

### **Issue Type Patterns**:
```python
class ProblemDecomposer:
    def __init__(self):
        # PÅVIRKNINGSPUNKT: Tilføj/rediger juridiske issue types
        self.issue_types = {
            'TAX_LIABILITY': {
                'patterns': ['skattepligt', 'fuldt skattepligtig', 'begrænset skattepligtig', 
                           'skatteansvar', 'skattebetaling', 'indkomstskat'],
                'priority': 'high',
                'legal_area': 'skatteretlige'
            },
            'TAX_RESIDENCE': {
                'patterns': ['bopæl', 'skattemæssigt hjemsted', 'ophør skattepligt', 
                           'flytning', 'udland', 'bosiddende', 'hjemmehørende'],
                'priority': 'high', 
                'legal_area': 'skatteretlige'
            },
            'CROSS_BORDER_TAX': {
                'patterns': ['udlandslempelse', 'dobbeltbeskatning', 'international', 
                           'traktat', 'udstationering', 'arbejde i udlandet'],
                'priority': 'medium',
                'legal_area': 'internationale_skatteretlige'
            },
            'CONTRACT_BREACH': {
                'patterns': ['kontraktbrud', 'misligholdelse', 'aftale brudt'],
                'priority': 'high',
                'legal_area': 'kontraktretlige'
            }
            # ... flere issue types
        }
        
        # PÅVIRKNINGSPUNKT: Tilføj nye legal areas
        self.legal_areas = {
            'skatteretlige': ['Kildeskatteloven', 'Ligningsloven', 'Statsskatteloven'],
            'kontraktretlige': ['Købeloven', 'Aftaleloven', 'Erhvervskøbeloven'],
            'internationale_skatteretlige': ['Dobbeltbeskatningsaftaler', 'udlandslempelse'],
            'skatteforvaltningsretlige': ['Skatteforvaltningsloven', 'skatteansættelse']
        }
```

### **Issue Classification Prompt**:
```python
def _classify_issues_with_llm(self, facts: List[Dict], entities: List[Dict]) -> List[Dict]:
    # PÅVIRKNINGSPUNKT: Tilpas issue classification prompt
    prompt = f"""
Du er en juridisk ekspert der skal identificere juridiske problemstillinger.

OPGAVE:
Analyser de ekstrakterede fakta og identificer de juridiske issues der skal undersøges.

TILGÆNGELIGE ISSUE TYPES:
{self._format_issue_types()}

FACTS:
{self._format_facts(facts)}

ENTITIES:
{self._format_entities(entities)}

INSTRUKTIONER:
1. Identificer ALLE relevante juridiske problemstillinger
2. Prioriter issues efter vigtighed (HIGH/MEDIUM/LOW)
3. Match issues til relevante legal areas
4. Bedøm confidence for hver issue

Returner JSON format:
[
    {{
        "issue_type": "TYPE_NAME",
        "description": "Detaljeret beskrivelse",
        "priority": "HIGH/MEDIUM/LOW", 
        "confidence": 0.0-1.0,
        "legal_area": "område",
        "supporting_facts": ["faktum1", "faktum2"],
        "patterns_matched": ["pattern1", "pattern2"]
    }}
]
"""
```

### **Påvirkningspunkter**:
- **Nye Issue Types**: Tilføj specialiserede juridiske områder
- **Pattern Matching**: Rediger keywords for issue detection
- **Priority Logic**: Ændre prioriterings-algoritme
- **Legal Area Mapping**: Tilføj nye juridiske områder

---

## 🔧 **CONTROL POINT 5: Research Question Generation Prompts**

### **Lokation**: `core/ai_agent/agents/problem_decomposer.py`

### **Research Question Templates**:
```python
def _generate_research_questions(self, legal_issues: List[Dict]) -> List[Dict]:
    # PÅVIRKNINGSPUNKT: Tilpas research question templates
    question_templates = {
        'TAX_LIABILITY': [
            "Hvad er betingelserne for fuld skattepligt til Danmark?",
            "Hvilke regler gælder for begrænset skattepligt?",
            "Hvornår indtræder og ophører skattepligt?"
        ],
        'TAX_RESIDENCE': [
            "Hvad er de juridiske kriterier for skattemæssig bopæl?",
            "Hvornår ophører fuld skattepligt ved flytning til udlandet?",
            "Hvilken betydning har bevarelse af bolig i Danmark?"
        ],
        'CONTRACT_BREACH': [
            "Hvad konstituerer kontraktbrud under dansk ret?",
            "Hvilke remedies er tilgængelige ved misligholdelse?",
            "Hvornår kan en kontrakt ophæves?"
        ]
        # PÅVIRKNINGSPUNKT: Tilføj templates for nye issue types
    }
```

### **Dynamic Question Generation Prompt**:
```python
def _generate_dynamic_questions(self, issue: Dict, facts: List[Dict]) -> List[str]:
    # PÅVIRKNINGSPUNKT: Tilpas dynamic question generation
    prompt = f"""
Du er en juridisk forsker der skal generere research spørgsmål.

JURIDISK ISSUE:
Type: {issue['issue_type']}
Beskrivelse: {issue['description']}
Prioritet: {issue['priority']}

RELEVANTE FAKTA:
{self._format_supporting_facts(issue['supporting_facts'], facts)}

OPGAVE:
Generer 3-5 specifikke research spørgsmål der vil hjælpe med at løse dette juridiske issue.

KRAV TIL SPØRGSMÅL:
- Specifikke og fokuserede
- Juridisk relevante
- Kan besvares gennem legal research
- Bygger på de konkrete fakta i sagen

Returner som JSON array af strings:
["Spørgsmål 1", "Spørgsmål 2", "Spørgsmål 3"]
"""
```

### **Påvirkningspunkter**:
- **Question Templates**: Tilføj pre-definerede spørgsmål for nye areas
- **Dynamic Generation**: Juster prompt for bedre spørgsmål
- **Question Complexity**: Kontroller detaljeniveau
- **Legal Focus**: Juster fokus på specifikke juridiske aspekter

---

## 🔧 **CONTROL POINT 6: Tool Selection Logic**

### **Lokation**: `core/ai_agent/tools/tool_selector.py`

### **Tool Selection Algorithm**:
```python
class ToolSelector:
    def __init__(self):
        # PÅVIRKNINGSPUNKT: Juster tool selection criteria
        self.selection_criteria = {
            'simple_rag': {
                'query_length': {'min': 0, 'max': 50},
                'complexity_keywords': [],
                'cross_law_keywords': [],
                'confidence_threshold': 0.7
            },
            'multihop_rag': {
                'query_length': {'min': 30, 'max': 200},
                'complexity_keywords': ['hvordan påvirker', 'konsekvenser', 'sammenhæng'],
                'cross_law_keywords': [],
                'confidence_threshold': 0.6
            },
            'ai_enhanced_rag': {
                'query_length': {'min': 0, 'max': 1000},
                'complexity_keywords': [],
                'cross_law_keywords': ['§33A', 'udlandslempelse', 'dobbeltbeskatning'],
                'confidence_threshold': 0.5
            }
        }
    
    def select_optimal_tool(self, query: str, context: Dict = None) -> str:
        # PÅVIRKNINGSPUNKT: Tilpas selection logic
        
        # Cross-law detection (højeste prioritet)
        if self._is_cross_law_query(query):
            return 'ai_enhanced_rag'
        
        # Complexity detection
        if self._is_complex_query(query):
            return 'multihop_rag'
            
        # Default to simple
        return 'simple_rag'
    
    def _is_cross_law_query(self, query: str) -> bool:
        # PÅVIRKNINGSPUNKT: Definer cross-law patterns
        cross_law_patterns = [
            r'§\s*33A',
            r'udlandslempelse',
            r'dobbeltbeskatning',
            r'mellem.*love',
            r'koordination.*regler'
        ]
        return any(re.search(pattern, query, re.IGNORECASE) for pattern in cross_law_patterns)
```

### **Påvirkningspunkter**:
- **Selection Criteria**: Juster grænser for tool valg
- **Complexity Keywords**: Tilføj ord der trigger complex tools
- **Cross-law Patterns**: Definer patterns for cross-law detection
- **Fallback Logic**: Kontroller fallback behavior

---

## 🔧 **CONTROL POINT 7: RAG Query Construction**

### **Lokation**: `core/ai_agent/tools/rag_adapter.py`

### **Query Construction Logic**:
```python
class RAGAdapter:
    def _construct_optimized_query(self, research_question: str, context: Dict) -> str:
        # PÅVIRKNINGSPUNKT: Tilpas query optimization
        
        # Extract key legal concepts
        legal_concepts = self._extract_legal_concepts(research_question)
        
        # Add context from facts and entities
        context_terms = self._extract_context_terms(context)
        
        # Construct optimized query
        optimized_query = f"{research_question}"
        
        if legal_concepts:
            optimized_query += f" {' '.join(legal_concepts)}"
            
        if context_terms:
            optimized_query += f" {' '.join(context_terms[:3])}"  # Limit context
            
        return optimized_query
    
    def _extract_legal_concepts(self, query: str) -> List[str]:
        # PÅVIRKNINGSPUNKT: Definer legal concept extraction
        legal_patterns = [
            r'(§\s*\d+[a-zA-Z]*)',
            r'(skattepligt|bopæl|udlandslempelse)',
            r'(kontrakt|aftale|misligholdelse)',
            r'(erstatning|ansvar|skade)'
        ]
        
        concepts = []
        for pattern in legal_patterns:
            matches = re.findall(pattern, query, re.IGNORECASE)
            concepts.extend(matches)
        
        return concepts
```

### **Påvirkningspunkter**:
- **Query Optimization**: Juster hvordan queries forbedres
- **Legal Concept Extraction**: Definer hvilke juridiske begreber prioriteres
- **Context Integration**: Kontroller hvor meget context inkluderes
- **Query Length**: Sæt grænser for query længde

---

## 🔧 **CONTROL POINT 8: Reasoning Mode Selection**

### **Lokation**: `core/ai_agent/agents/agent_controller.py`

### **Reasoning Mode Logic**:
```python
def _determine_reasoning_mode(self, result: CaseAnalysisResult) -> 'ReasoningMode':
    # PÅVIRKNINGSPUNKT: Juster reasoning mode selection
    from ..legal_reasoning import ReasoningMode
    
    # Complexity factors
    num_facts = len(result.extracted_facts)
    num_entities = len(result.recognized_entities)
    num_issues = len(result.legal_issues)
    
    # Research complexity
    research_areas = 0
    if 'knowledge_base' in result.research_results:
        research_areas = len(result.research_results['knowledge_base'])
    
    # PÅVIRKNINGSPUNKT: Juster complexity scoring weights
    complexity_score = (
        min(num_facts / 10, 1.0) * 0.3 +      # Facts weight: 30%
        min(num_entities / 15, 1.0) * 0.2 +   # Entities weight: 20%
        min(num_issues / 5, 1.0) * 0.3 +      # Issues weight: 30%
        min(research_areas / 3, 1.0) * 0.2    # Research weight: 20%
    )
    
    # PÅVIRKNINGSPUNKT: Juster mode thresholds
    if complexity_score > 0.8:
        return ReasoningMode.EXPERT        # Most comprehensive
    elif complexity_score > 0.6:
        return ReasoningMode.COMPREHENSIVE # Detailed analysis
    elif complexity_score > 0.3:
        return ReasoningMode.FOCUSED       # Standard analysis
    else:
        return ReasoningMode.RAPID         # Quick analysis
```

### **Påvirkningspunkter**:
- **Complexity Weights**: Juster relative importance af faktorer
- **Mode Thresholds**: Ændre grænser for mode selection
- **Additional Factors**: Tilføj nye faktorer (tid, case type, etc.)
- **Custom Logic**: Implementer specialiseret logic for specifikke cases

---

## 🔧 **CONTROL POINT 9: Legal Reasoning Prompts**

### **Lokation**: `core/ai_agent/legal_reasoning/legal_reasoning_engine.py`

### **Main Reasoning Prompt**:
```python
def _perform_legal_analysis(self, facts: List[Dict], research_results: List[Dict], 
                           legal_issues: List[Dict], mode: ReasoningMode) -> Dict:
    # PÅVIRKNINGSPUNKT: Tilpas main legal reasoning prompt
    
    mode_instructions = {
        ReasoningMode.RAPID: "Foretag en hurtig juridisk analyse med fokus på hovedkonklusioner.",
        ReasoningMode.FOCUSED: "Foretag en fokuseret analyse med struktureret subsumption.",
        ReasoningMode.COMPREHENSIVE: "Foretag en omfattende analyse med detaljeret ræsonnering.",
        ReasoningMode.EXPERT: "Foretag en ekspert-niveau analyse med alle juridiske nuancer."
    }
    
    prompt = f"""
Du er en senior juridisk rådgiver der skal foretage en professionel juridisk analyse.

REASONING MODE: {mode.value}
INSTRUKTIONER: {mode_instructions[mode]}

FAKTISKE FORHOLD:
{self._format_facts_for_reasoning(facts)}

JURIDISKE PROBLEMSTILLINGER:
{self._format_legal_issues(legal_issues)}

RESEARCH RESULTATER:
{self._format_research_results(research_results)}

OPGAVE:
Foretag en struktureret juridisk analyse efter følgende metode:

1. SUBSUMPTION ANALYSE:
   - Identificer relevante juridiske regler
   - Match fakta til regelkrav (subsumption)
   - Vurder om betingelser er opfyldt

2. JURIDISK RÆSONNERING:
   - Anvend juridisk metode
   - Overvej alternative fortolkninger
   - Vurder retssikkerhed og præcedens

3. KONKLUSION:
   - Klar hovedkonklusion
   - Confidence score (0.0-1.0)
   - Begrundelse for konklusion

4. ANBEFALINGER:
   - Konkrete handlingsanbefalinger
   - Prioritering (HIGH/MEDIUM/LOW)
   - Risiko vurdering

Returner struktureret JSON:
{{
    "primary_conclusion": "Hovedkonklusion",
    "confidence_score": 0.0-1.0,
    "reasoning_method": "anvendt metode",
    "legal_rules": [
        {{
            "rule": "regel beskrivelse",
            "source": "lovhenvisning",
            "relevance": 0.0-1.0
        }}
    ],
    "subsumption_results": [
        {{
            "rule": "regel",
            "facts": ["matchende fakta"],
            "conclusion": "subsumption resultat",
            "confidence": 0.0-1.0
        }}
    ],
    "recommendations": [
        {{
            "recommendation": "anbefaling",
            "priority": "HIGH/MEDIUM/LOW",
            "rationale": "begrundelse"
        }}
    ],
    "alternative_interpretations": ["alternative tolkninger"],
    "risk_assessment": "risiko vurdering"
}}
"""
```

### **Subsumption Analysis Prompt**:
```python
def _perform_subsumption_analysis(self, facts: List[Dict], legal_rules: List[Dict]) -> List[Dict]:
    # PÅVIRKNINGSPUNKT: Tilpas subsumption analysis prompt
    prompt = f"""
Du skal foretage subsumptionsanalyse - matching af fakta til juridiske regler.

JURIDISKE REGLER:
{self._format_legal_rules(legal_rules)}

FAKTISKE FORHOLD:
{self._format_facts(facts)}

SUBSUMPTION METODE:
1. Identificer regelkrav (tatbestand)
2. Find matchende fakta
3. Vurder om fakta opfylder regelkrav
4. Konkluder på retsvirkning

For hver regel, analyser:
- Hvilke fakta matcher regelkrav?
- Er alle betingelser opfyldt?
- Hvad er den juridiske konklusion?

Returner JSON array:
[
    {{
        "rule": "regel reference",
        "rule_requirements": ["krav1", "krav2"],
        "matching_facts": ["faktum1", "faktum2"],
        "fulfillment_analysis": "analyse af opfyldelse",
        "conclusion": "juridisk konklusion",
        "confidence": 0.0-1.0
    }}
]
"""
```

### **Påvirkningspunkter**:
- **Reasoning Methods**: Tilføj nye juridiske metoder
- **Prompt Complexity**: Juster detaljeniveau baseret på mode
- **Output Structure**: Ændre JSON struktur for output
- **Legal Methodology**: Implementer specifikke juridiske skoler

---

## 🔧 **CONTROL POINT 10: Report Generation Templates**

### **Lokation**: `core/ai_agent/agents/agent_controller.py`

### **Report Generation Logic**:
```python
def _generate_analysis_report(self, result: CaseAnalysisResult) -> str:
    # PÅVIRKNINGSPUNKT: Tilpas report structure og formatting
    from datetime import datetime
    
    report = []
    
    # Header section
    report.append("## JAILA AI-Agent Analyse")
    report.append(f"**Analyseret:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append(f"**Case ID:** {result.case_id}")
    report.append(f"**Status:** {'✅ Succes' if result.success else '❌ Fejl'}")
    report.append(f"**Behandlingstid:** {result.total_time:.2f} sekunder")
    report.append(f"**Faser gennemført:** {len(result.phases_completed)}/5")
    report.append("")
    
    # PÅVIRKNINGSPUNKT: Tilpas section structure
    sections = [
        ("📊 Analyse Oversigt", self._generate_overview_section),
        ("⚖️ Juridisk Konklusion", self._generate_conclusion_section),
        ("📋 Anvendte Juridiske Regler", self._generate_rules_section),
        ("🔍 Subsumptionsanalyse", self._generate_subsumption_section),
        ("💡 Anbefalinger", self._generate_recommendations_section),
        ("🔧 Tekniske Detaljer", self._generate_technical_section)
    ]
    
    for section_title, section_generator in sections:
        report.append(f"### {section_title}")
        section_content = section_generator(result)
        report.extend(section_content)
        report.append("")
    
    return "\n".join(report)
```

### **Section Templates**:
```python
def _generate_conclusion_section(self, result: CaseAnalysisResult) -> List[str]:
    # PÅVIRKNINGSPUNKT: Tilpas conclusion section format
    section = []
    
    if hasattr(result, 'legal_analysis') and result.legal_analysis:
        legal_analysis = result.legal_analysis
        
        if hasattr(legal_analysis, 'primary_conclusion'):
            section.append(f"**Hovedkonklusion:** {legal_analysis.primary_conclusion}")
            
        if hasattr(legal_analysis, 'confidence_score'):
            confidence_pct = legal_analysis.confidence_score * 100
            # PÅVIRKNINGSPUNKT: Tilpas confidence display
            confidence_emoji = "🔴" if confidence_pct < 50 else "🟡" if confidence_pct < 75 else "🟢"
            section.append(f"**Konfidenscore:** {confidence_emoji} {confidence_pct:.1f}%")
            
        if hasattr(legal_analysis, 'reasoning_method'):
            section.append(f"**Anvendt metode:** {legal_analysis.reasoning_method}")
    
    return section
```

### **Påvirkningspunkter**:
- **Section Structure**: Tilføj/fjern/omorganiser sektioner
- **Formatting Style**: Ændre markdown styling og emojis
- **Content Detail**: Kontroller hvor detaljeret hver sektion er
- **Language/Tone**: Juster sprog og tone for forskellige audiences
- **Custom Templates**: Implementer templates for specifikke case types

---

## 🎛️ **GLOBAL CONFIGURATION POINTS**

### **System-wide Settings**

#### **LLM Configuration**:
```python
# core/ai_agent/config/llm_config.py
LLM_CONFIG = {
    'model': 'gpt-4o-2024-08-06',  # PÅVIRKNINGSPUNKT: Model selection
    'temperature': 0.1,            # PÅVIRKNINGSPUNKT: Creativity vs consistency
    'max_tokens': 4000,           # PÅVIRKNINGSPUNKT: Response length
    'timeout': 60,                # PÅVIRKNINGSPUNKT: Request timeout
    'retry_attempts': 3           # PÅVIRKNINGSPUNKT: Error recovery
}
```

#### **Processing Timeouts**:
```python
# core/ai_agent/config/processing_config.py
PROCESSING_CONFIG = {
    'document_processing_timeout': 30,    # PÅVIRKNINGSPUNKT: Phase 1 timeout
    'problem_decomposition_timeout': 20,  # PÅVIRKNINGSPUNKT: Phase 2 timeout
    'research_orchestration_timeout': 300, # PÅVIRKNINGSPUNKT: Phase 3 timeout
    'legal_reasoning_timeout': 60,        # PÅVIRKNINGSPUNKT: Phase 4 timeout
    'max_concurrent_requests': 5          # PÅVIRKNINGSPUNKT: Parallel processing
}
```

#### **Quality Thresholds**:
```python
# core/ai_agent/config/quality_config.py
QUALITY_CONFIG = {
    'minimum_fact_confidence': 0.7,      # PÅVIRKNINGSPUNKT: Fact acceptance
    'minimum_entity_confidence': 0.8,    # PÅVIRKNINGSPUNKT: Entity acceptance
    'minimum_issue_confidence': 0.6,     # PÅVIRKNINGSPUNKT: Issue acceptance
    'minimum_research_confidence': 0.5,  # PÅVIRKNINGSPUNKT: Research acceptance
    'minimum_final_confidence': 0.4      # PÅVIRKNINGSPUNKT: Final output acceptance
}
```

---

## 🧪 **TESTING AND VALIDATION POINTS**

### **Unit Test Configuration**:
```python
# tests/test_ai_agent/config/test_config.py
TEST_CONFIG = {
    'mock_llm_responses': True,           # PÅVIRKNINGSPUNKT: Use mock vs real LLM
    'test_timeout': 10,                   # PÅVIRKNINGSPUNKT: Test execution timeout
    'assertion_tolerance': 0.05,         # PÅVIRKNINGSPUNKT: Confidence tolerance
    'test_data_path': 'tests/data/',     # PÅVIRKNINGSPUNKT: Test data location
}
```

### **Performance Benchmarks**:
```python
# tests/test_ai_agent/performance/benchmarks.py
PERFORMANCE_BENCHMARKS = {
    'phase1_max_time': 10,    # PÅVIRKNINGSPUNKT: Document processing benchmark
    'phase2_max_time': 5,     # PÅVIRKNINGSPUNKT: Problem decomposition benchmark
    'phase3_max_time': 120,   # PÅVIRKNINGSPUNKT: Research orchestration benchmark
    'phase4_max_time': 30,    # PÅVIRKNINGSPUNKT: Legal reasoning benchmark
    'total_max_time': 300,    # PÅVIRKNINGSPUNKT: Total analysis benchmark
}
```

---

## 🚀 **DEPLOYMENT CONFIGURATION POINTS**

### **Production Settings**:
```python
# core/ai_agent/config/production_config.py
PRODUCTION_CONFIG = {
    'enable_caching': True,               # PÅVIRKNINGSPUNKT: Response caching
    'cache_ttl': 3600,                   # PÅVIRKNINGSPUNKT: Cache lifetime
    'enable_monitoring': True,           # PÅVIRKNINGSPUNKT: Performance monitoring
    'log_level': 'INFO',                 # PÅVIRKNINGSPUNKT: Logging detail
    'max_file_size': 50 * 1024 * 1024,  # PÅVIRKNINGSPUNKT: File size limits
    'concurrent_analyses': 3             # PÅVIRKNINGSPUNKT: Parallel processing
}
```

### **Error Handling Configuration**:
```python
# core/ai_agent/config/error_config.py
ERROR_CONFIG = {
    'retry_on_failure': True,            # PÅVIRKNINGSPUNKT: Automatic retry
    'max_retries': 3,                    # PÅVIRKNINGSPUNKT: Retry attempts
    'fallback_to_simple': True,          # PÅVIRKNINGSPUNKT: Graceful degradation
    'continue_on_phase_failure': True,   # PÅVIRKNINGSPUNKT: Partial completion
    'detailed_error_logging': True       # PÅVIRKNINGSPUNKT: Error detail level
}
```

---

## 📊 **MONITORING AND METRICS POINTS**

### **Performance Metrics**:
```python
# core/ai_agent/monitoring/metrics.py
METRICS_CONFIG = {
    'track_processing_time': True,       # PÅVIRKNINGSPUNKT: Time tracking
    'track_confidence_scores': True,     # PÅVIRKNINGSPUNKT: Quality tracking
    'track_token_usage': True,           # PÅVIRKNINGSPUNKT: Cost tracking
    'track_error_rates': True,           # PÅVIRKNINGSPUNKT: Reliability tracking
    'export_metrics': True,              # PÅVIRKNINGSPUNKT: Metrics export
    'metrics_retention_days': 30         # PÅVIRKNINGSPUNKT: Data retention
}
```

---

## 🔧 **CUSTOMIZATION EXAMPLES**

### **Example 1: Adding New Legal Domain**
```python
# Add to problem_decomposer.py
'EMPLOYMENT_LAW': {
    'patterns': ['ansættelse', 'opsigelse', 'løn', 'arbejdstid', 'funktionærloven'],
    'priority': 'high',
    'legal_area': 'arbejdsretlige'
}

# Add to legal_areas
'arbejdsretlige': ['Funktionærloven', 'Ferieloven', 'Arbejdsmiljøloven']
```

### **Example 2: Custom Report Section**
```python
def _generate_risk_assessment_section(self, result: CaseAnalysisResult) -> List[str]:
    """Custom section for risk assessment"""
    section = []
    section.append("### ⚠️ Risikovurdering")
    
    # Custom risk analysis logic
    if hasattr(result, 'legal_analysis') and result.legal_analysis:
        confidence = result.legal_analysis.confidence_score
        if confidence < 0.6:
            section.append("🔴 **HØJ RISIKO**: Lav konfidenscore - anbefaler juridisk rådgivning")
        elif confidence < 0.8:
            section.append("🟡 **MEDIUM RISIKO**: Moderat konfidenscore - overvej ekspert konsultation")
        else:
            section.append("🟢 **LAV RISIKO**: Høj konfidenscore - konklusion er solid")
    
    return section
```

### **Example 3: Custom Tool Selection**
```python
def select_tool_for_employment_cases(self, query: str, context: Dict) -> str:
    """Custom tool selection for employment law cases"""
    employment_keywords = ['ansættelse', 'opsigelse', 'løn', 'arbejdsret']
    
    if any(keyword in query.lower() for keyword in employment_keywords):
        return 'employment_specialized_rag'  # Custom RAG tool
    
    return self.select_optimal_tool(query, context)  # Default selection
```

---

## 🎯 **BEST PRACTICES FOR CONTROL**

### **1. Prompt Engineering**
- **Specific Instructions**: Vær præcis i instruktioner til LLM
- **Output Format Control**: Definer klart JSON struktur og format
- **Context Management**: Kontroller hvor meget context der inkluderes
- **Error Handling**: Inkluder fallback instruktioner i prompts

### **2. Configuration Management**
- **Environment-specific**: Forskellige configs for test/staging/production
- **Version Control**: Track alle configuration changes
- **Documentation**: Dokumenter effekten af hver configuration
- **Testing**: Test configuration changes thoroughly

### **3. Quality Control**
- **Confidence Thresholds**: Sæt passende grænser for acceptance
- **Validation Logic**: Implementer validation af alle outputs
- **Fallback Mechanisms**: Sørg for graceful degradation
- **Monitoring**: Track performance og quality metrics

### **4. Customization Strategy**
- **Modular Design**: Gør det nemt at tilføje nye komponenter
- **Plugin Architecture**: Understøt custom plugins for specialiserede needs
- **Template System**: Brug templates for nem customization
- **Configuration Inheritance**: Lad specialized configs inherit fra base configs

---

## ✅ **SAMMENFATNING**

Dette dokument viser **ALLE** steder i JAILA AI-Agent systemet hvor logikken kan kontrolleres og påvirkes:

### **10 Hovedkontrolpunkter**:
1. **Document Processing Configuration** - Fil formater og preprocessing
2. **Entity Recognition Patterns** - Entity types og patterns
3. **Fact Extraction Prompts** - Hvordan fakta ekstrakteres
4. **Legal Issue Classification** - Juridiske problemtyper og patterns
5. **Research Question Generation** - Hvordan research spørgsmål skabes
6. **Tool Selection Logic** - Valg mellem RAG tools
7. **RAG Query Construction** - Optimering af queries til RAG
8. **Reasoning Mode Selection** - Valg af reasoning kompleksitet
9. **Legal Reasoning Prompts** - Juridisk analyse og subsumption
10. **Report Generation Templates** - Output formatering og struktur

### **Global Konfigurationspunkter**:
- LLM settings (model, temperature, tokens)
- Processing timeouts og limits
- Quality thresholds og acceptance criteria
- Error handling og retry logic
- Performance monitoring og metrics

Med denne guide har du **FULD KONTROL** over hele Agent systemets adfærd og kan tilpasse det til præcis dine behov! 🎛️

---
*Komplet Kontrol Guide - Juni 2025*  
*JAILA AI-Agent System v1.0*