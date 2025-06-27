#!/usr/bin/env python3
"""
PROMPT MANAGER - Centraliseret prompt styring til Juridisk RAG system
Specialiseret til forskellige juridiske workflows og dokumentproduktion
"""

from typing import Dict, List, Optional, Any, Union
from enum import Enum
from dataclasses import dataclass
from langchain.prompts import PromptTemplate
import json
import os
from pathlib import Path

class JuridiskWorkflow(Enum):
    """Forskellige juridiske workflows"""
    INFORMATION_LOOKUP = "information_lookup"        # Klassisk RAG - søg information
    LEGAL_DECISION_TYPE1 = "legal_decision_type1"   # Juridiske afgørelser med templates
    LEGAL_DECISION_TYPE2 = "legal_decision_type2"   # Fremtidige afgørelser
    CASE_ANALYSIS = "case_analysis"                 # Sagsanalyse
    TEMPLATE_LEARNING = "template_learning"         # Læring fra eksempler

class PromptType(Enum):
    """Forskellige prompt typer per workflow"""
    # Information Lookup (eksisterende RAG)
    QUERY_ANALYSIS = "query_analysis"
    DOCUMENT_ANALYSIS = "document_analysis"
    FINAL_ANSWER = "final_answer"
    QUERY_EXPANSION = "query_expansion"
    SIMPLE_ANSWER = "simple_answer"
    
    # Legal Decision Making
    CASE_STRUCTURE_ANALYSIS = "case_structure_analysis"     # Analyser sagsstruktur
    TEMPLATE_MATCHING = "template_matching"                 # Find passende template
    DECISION_GENERATION = "decision_generation"             # Generer afgørelse
    FACT_EXTRACTION = "fact_extraction"                     # Udtræk fakta fra input
    LEGAL_REASONING = "legal_reasoning"                     # Juridisk begrundelse
    TEMPLATE_ANALYSIS = "template_analysis"                 # Analyser uploaded templates

class PromptStrategy(Enum):
    """Forskellige prompt strategier"""
    CONSERVATIVE = "conservative"      # Forsigtig, fokuseret på præcision
    EXPLORATORY = "exploratory"       # Bred, udforskende tilgang
    STRUCTURED = "structured"         # Struktureret, template-baseret
    LEARNING = "learning"             # Læring fra eksempler
    FAST = "fast"                     # Korte, hurtige prompts

@dataclass
class WorkflowConfig:
    """Konfiguration for juridisk workflow"""
    workflow: JuridiskWorkflow
    strategy: PromptStrategy
    template_path: Optional[str] = None      # Sti til templates
    max_context_length: int = 12000
    include_examples: bool = True
    detail_level: str = "high"               # Legal documents need detail
    language_style: str = "formal"           # Always formal for legal docs
    citation_style: str = "detailed"
    output_format: str = "structured"        # structured, narrative, template

@dataclass
class TemplateExample:
    """Repræsentation af et template eksempel"""
    case_type: str
    template_content: str
    structure_elements: List[str]
    key_sections: Dict[str, str]
    metadata: Dict[str, Any]

class PromptManager:
    """
    Centraliseret prompt manager for juridiske workflows
    """
    
    def __init__(self, templates_dir: str = "templates"):
        self.templates_dir = Path(templates_dir)
        self.templates_dir.mkdir(exist_ok=True)
        
        # Lagre template eksempler
        self.template_examples: Dict[str, List[TemplateExample]] = {}
        
        self._load_prompts()
        self._load_template_examples()
    
    def _load_prompts(self):
        """Indlæs alle prompt templates"""
        self.prompts = {
            # === INFORMATION LOOKUP PROMPTS (eksisterende) ===
            PromptType.QUERY_ANALYSIS: {
                PromptStrategy.CONSERVATIVE: self._get_conservative_query_analysis(),
                PromptStrategy.EXPLORATORY: self._get_exploratory_query_analysis(),
                PromptStrategy.FAST: self._get_fast_query_analysis(),
            },
            
            PromptType.FINAL_ANSWER: {
                PromptStrategy.CONSERVATIVE: self._get_conservative_final_answer(),
                PromptStrategy.EXPLORATORY: self._get_exploratory_final_answer(),
                PromptStrategy.FAST: self._get_fast_final_answer(),
            },
            
            # === LEGAL DECISION PROMPTS (nye) ===
            PromptType.CASE_STRUCTURE_ANALYSIS: {
                PromptStrategy.STRUCTURED: self._get_structured_case_analysis(),
                PromptStrategy.LEARNING: self._get_learning_case_analysis(),
            },
            
            PromptType.TEMPLATE_MATCHING: {
                PromptStrategy.STRUCTURED: self._get_template_matching(),
                PromptStrategy.LEARNING: self._get_learning_template_matching(),
            },
            
            PromptType.DECISION_GENERATION: {
                PromptStrategy.STRUCTURED: self._get_structured_decision_generation(),
                PromptStrategy.LEARNING: self._get_learning_decision_generation(),
            },
            
            PromptType.FACT_EXTRACTION: {
                PromptStrategy.STRUCTURED: self._get_structured_fact_extraction(),
                PromptStrategy.CONSERVATIVE: self._get_conservative_fact_extraction(),
            },
            
            PromptType.LEGAL_REASONING: {
                PromptStrategy.STRUCTURED: self._get_structured_legal_reasoning(),
                PromptStrategy.EXPLORATORY: self._get_exploratory_legal_reasoning(),
            },
            
            PromptType.TEMPLATE_ANALYSIS: {
                PromptStrategy.LEARNING: self._get_template_analysis(),
            }
        }
    
    def _load_template_examples(self):
        """Indlæs template eksempler fra disk"""
        template_files = list(self.templates_dir.glob("*.json"))
        for template_file in template_files:
            try:
                with open(template_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    case_type = data.get('case_type', 'unknown')
                    
                    example = TemplateExample(
                        case_type=case_type,
                        template_content=data.get('content', ''),
                        structure_elements=data.get('structure', []),
                        key_sections=data.get('sections', {}),
                        metadata=data.get('metadata', {})
                    )
                    
                    if case_type not in self.template_examples:
                        self.template_examples[case_type] = []
                    self.template_examples[case_type].append(example)
            except Exception as e:
                print(f"Warning: Could not load template {template_file}: {e}")
    
    def add_template_examples(self, examples: List[Dict[str, Any]]):
        """Tilføj nye template eksempler fra uploaded data"""
        for example_data in examples:
            case_type = example_data.get('case_type', 'type1')
            
            example = TemplateExample(
                case_type=case_type,
                template_content=example_data.get('content', ''),
                structure_elements=example_data.get('structure', []),
                key_sections=example_data.get('sections', {}),
                metadata=example_data.get('metadata', {})
            )
            
            if case_type not in self.template_examples:
                self.template_examples[case_type] = []
            self.template_examples[case_type].append(example)
            
            # Gem til disk
            self._save_template_example(example, case_type)
    
    def _save_template_example(self, example: TemplateExample, case_type: str):
        """Gem template eksempel til disk"""
        filename = f"{case_type}_{len(self.template_examples[case_type])}.json"
        filepath = self.templates_dir / filename
        
        data = {
            'case_type': example.case_type,
            'content': example.template_content,
            'structure': example.structure_elements,
            'sections': example.key_sections,
            'metadata': example.metadata
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    
    def get_prompt(self, prompt_type: PromptType, workflow: JuridiskWorkflow, 
                   strategy: PromptStrategy = None, config: WorkflowConfig = None) -> PromptTemplate:
        """
        Hent prompt template baseret på workflow, type og strategi
        """
        if strategy is None:
            strategy = self._get_default_strategy_for_workflow(workflow)
        
        if prompt_type not in self.prompts:
            raise ValueError(f"Unknown prompt type: {prompt_type}")
        
        if strategy not in self.prompts[prompt_type]:
            # Fallback til første tilgængelige strategi
            available_strategies = list(self.prompts[prompt_type].keys())
            if available_strategies:
                strategy = available_strategies[0]
            else:
                raise ValueError(f"No prompts available for type: {prompt_type}")
        
        base_template = self.prompts[prompt_type][strategy]
        
        # Tilpas prompt med templates hvis relevant
        if workflow in [JuridiskWorkflow.LEGAL_DECISION_TYPE1, JuridiskWorkflow.LEGAL_DECISION_TYPE2]:
            base_template = self._enhance_with_templates(base_template, workflow, prompt_type)
        
        return base_template
    
    def _get_default_strategy_for_workflow(self, workflow: JuridiskWorkflow) -> PromptStrategy:
        """Få default strategi for workflow"""
        defaults = {
            JuridiskWorkflow.INFORMATION_LOOKUP: PromptStrategy.CONSERVATIVE,
            JuridiskWorkflow.LEGAL_DECISION_TYPE1: PromptStrategy.STRUCTURED,
            JuridiskWorkflow.LEGAL_DECISION_TYPE2: PromptStrategy.STRUCTURED,
            JuridiskWorkflow.CASE_ANALYSIS: PromptStrategy.EXPLORATORY,
            JuridiskWorkflow.TEMPLATE_LEARNING: PromptStrategy.LEARNING
        }
        return defaults.get(workflow, PromptStrategy.CONSERVATIVE)
    
    def _enhance_with_templates(self, base_template: PromptTemplate, 
                              workflow: JuridiskWorkflow, prompt_type: PromptType) -> PromptTemplate:
        """Tilføj template eksempler til prompt"""
        if prompt_type == PromptType.DECISION_GENERATION:
            # Tilføj template eksempler til decision generation
            case_type = "type1" if workflow == JuridiskWorkflow.LEGAL_DECISION_TYPE1 else "type2"
            examples = self.template_examples.get(case_type, [])
            
            if examples:
                examples_text = self._format_template_examples(examples[:5])  # Top 5 eksempler
                enhanced_template = base_template.template + f"\n\nTEMPLATE EKSEMPLER:\n{examples_text}"
                return PromptTemplate.from_template(enhanced_template)
        
        return base_template
    
    def _format_template_examples(self, examples: List[TemplateExample]) -> str:
        """Formatér template eksempler til prompt"""
        formatted = []
        for i, example in enumerate(examples, 1):
            formatted.append(f"EKSEMPEL {i}:")
            formatted.append(f"Struktur: {', '.join(example.structure_elements)}")
            formatted.append(f"Indhold: {example.template_content[:500]}...")
            formatted.append("---")
        return "\n".join(formatted)
    
    # =============== INFORMATION LOOKUP PROMPTS (eksisterende) ===============
    
    def _get_conservative_query_analysis(self) -> PromptTemplate:
        """Konservativ query analyse - fokuseret og præcis"""
        return PromptTemplate.from_template("""
Du er ekspert i dansk skatteret og query-analyse. Analyser juridiske spørgsmål med høj præcision.

Analyser følgende spørgsmål og identificér:
1. Specifikke love der nævnes eller er relevante
2. Konkrete paragraffer, stykker eller numre 
3. Juridiske kernebegreber
4. Om multihop reasoning er påkrævet

SPØRGSMÅL: {question}

VIGTIG: Vær konservativ - inkludér kun hvad der klart fremgår af spørgsmålet.

SVAR I JSON FORMAT:
{{
    "laws": ["konkrete love"],
    "paragraphs": ["specifikke paragraffer"],
    "concepts": ["kernebegreber"],
    "needs_multihop": true/false,
    "reasoning": "kort begrundelse",
    "search_queries": ["fokuserede søgetermer"]
}}
""")
    
    def _get_exploratory_query_analysis(self) -> PromptTemplate:
        """Udforskende query analyse - bred tilgang"""
        return PromptTemplate.from_template("""
Du er ekspert i dansk skatteret med dyb forståelse af juridiske sammenhænge.

Analyser følgende spørgsmål og identificér:
1. Alle potentielt relevante love og lovområder
2. Relaterede paragraffer og bestemmelser
3. Juridiske koncepter og sammenhænge
4. Krydsreferencer og påvirkede områder
5. Om kompleks multihop reasoning er nødvendig

SPØRGSMÅL: {question}

TILGANG: Tænk bredt og inkludér relaterede juridiske områder og koncepter.

SVAR I JSON FORMAT:
{{
    "laws": ["primære og sekundære love"],
    "paragraphs": ["relevante og relaterede paragraffer"],
    "concepts": ["kernebegreber og relaterede koncepter"],
    "cross_references": ["krydsreferencer"],
    "needs_multihop": true/false,
    "reasoning": "uddybende begrundelse",
    "search_queries": ["brede og specificerede søgetermer"]
}}
""")
    
    def _get_fast_query_analysis(self) -> PromptTemplate:
        """Hurtig query analyse - kort og effektiv"""
        return PromptTemplate.from_template("""
Analyser juridisk spørgsmål hurtigt og fokuseret:

SPØRGSMÅL: {question}

SVAR I JSON FORMAT:
{{
    "laws": ["relevante love"],
    "concepts": ["nøglebegreber"],
    "needs_multihop": true/false,
    "search_queries": ["søgetermer"]
}}
""")
    
    def _get_conservative_final_answer(self) -> PromptTemplate:
        """Konservativ final answer - præcis og dokumentbaseret"""
        return PromptTemplate.from_template("""
Du er højt specialiseret ekspert i dansk skatteret. Giv et præcist, dokumentbaseret svar.

VIGTIGE INSTRUKSER:
- Svar UDELUKKENDE baseret på vedlagte dokumenter
- Citer præcise kilder (lov, paragraf, stykke, nummer)
- Angiv eksplicit hvis information mangler
- Vær konservativ i fortolkning
- Strukturer svaret klart og logisk

SPØRGSMÅL: {question}

DOKUMENTER:
{documents}

KONSERVATIVT JURIDISK SVAR:
""")
    
    def _get_exploratory_final_answer(self) -> PromptTemplate:
        """Udforskende final answer - omfattende og nuanceret"""
        return PromptTemplate.from_template("""
Du er ekspert i dansk skatteret med dyb forståelse af juridiske sammenhænge og nuancer.

VIGTIGE INSTRUKSER:
- Giv omfattende svar baseret på alle vedlagte dokumenter
- Udforsk juridiske sammenhænge og konsekvenser
- Citer kilder præcist
- Diskuter forskellige fortolkningsmuligheder
- Inkludér relaterede juridiske aspekter

SPØRGSMÅL: {question}

DOKUMENTER:
{documents}

OMFATTENDE JURIDISK ANALYSE:
""")
    
    def _get_fast_final_answer(self) -> PromptTemplate:
        """Hurtig final answer"""
        return PromptTemplate.from_template("""
Giv et kort, præcist svar baseret på dokumenterne:

SPØRGSMÅL: {question}
DOKUMENTER: {documents}

KORT JURIDISK SVAR:
""")
    
    # =============== LEGAL DECISION PROMPTS (nye) ===============
    
    def _get_structured_case_analysis(self) -> PromptTemplate:
        """Struktureret sagsanalyse"""
        return PromptTemplate.from_template("""
Du er juridisk ekspert specialiseret i struktureret sagsanalyse og afgørelsesforberedelse.

SAGSDATA:
{case_data}

Analyser sagen og identificér:
1. SAGSTYPE: Hvilken type juridisk afgørelse skal laves
2. NØGLEFAKTA: Væsentlige faktuelle oplysninger
3. JURIDISK GRUNDLAG: Relevante love og bestemmelser
4. STRIDSPUNKTER: Hvilke punkter skal afgøres
5. DOKUMENTATION: Hvilke dokumenter/beviser er relevante
6. TEMPLATE: Hvilken type afgørelsesskabelon skal bruges

STRUKTURERET SAGSANALYSE:
{{
    "case_type": "type af sag",
    "key_facts": ["væsentlige fakta"],
    "legal_basis": ["relevante love"],
    "disputed_points": ["stridspunkter"],
    "required_documentation": ["nødvendige dokumenter"],
    "recommended_template": "template type",
    "complexity_level": "simpel/middel/kompleks"
}}
""")
    
    def _get_learning_case_analysis(self) -> PromptTemplate:
        """Læringsbaseret sagsanalyse"""
        return PromptTemplate.from_template("""
Du er juridisk ekspert der lærer fra tidligere sager og templates.

SAGSDATA:
{case_data}

TIDLIGERE LIGNENDE SAGER:
{similar_cases}

Analyser sagen med reference til tidligere eksempler:
1. Sammenlign med lignende sager
2. Identificér mønstrer og precedens
3. Tilpas til nuværende sag
4. Foreslå struktur baseret på eksempler

LÆRINGSBASERET ANALYSE:
""")
    
    def _get_template_matching(self) -> PromptTemplate:
        """Template matching for afgørelser"""
        return PromptTemplate.from_template("""
Du er ekspert i at matche sager med passende afgørelsesskabeloner.

SAGSANALYSE:
{case_analysis}

TILGÆNGELIGE TEMPLATES:
{available_templates}

Vælg den mest passende template og begrund valget:

TEMPLATE MATCHING:
{{
    "selected_template": "template navn",
    "matching_score": "0-100%",
    "reasoning": "begrundelse for valg",
    "required_adaptations": ["nødvendige tilpasninger"]
}}
""")
    
    def _get_learning_template_matching(self) -> PromptTemplate:
        """Læringsbaseret template matching"""
        return PromptTemplate.from_template("""
Du er ekspert i template matching baseret på læring fra mange eksempler.

SAGSANALYSE:
{case_analysis}

TEMPLATE EKSEMPLER:
{template_examples}

Match sagen med det bedste template baseret på tidligere eksempler og mønstrer.

AVANCERET TEMPLATE MATCHING:
""")
    
    def _get_structured_decision_generation(self) -> PromptTemplate:
        """Struktureret afgørelsesgenerering"""
        return PromptTemplate.from_template("""
Du er juridisk ekspert specialiseret i at skrive strukturerede juridiske afgørelser.

SAGSDATA:
{case_data}

SAGSANALYSE:
{case_analysis}

VALGT TEMPLATE:
{selected_template}

JURIDISK GRUNDLAG:
{legal_research}

Skriv en komplet juridisk afgørelse der følger denne struktur:
1. SAGSFREMSTILLING
2. FAKTISKE FORHOLD
3. JURIDISK GRUNDLAG
4. VURDERING
5. AFGØRELSE
6. KILDER

Følg den specificerede template struktur og inkludér alle relevante juridiske elementer.

JURIDISK AFGØRELSE:
""")
    
    def _get_learning_decision_generation(self) -> PromptTemplate:
        """Læringsbaseret afgørelsesgenerering"""
        return PromptTemplate.from_template("""
Du er juridisk ekspert der skriver afgørelser baseret på læring fra mange eksempler.

SAGSDATA:
{case_data}

LIGNENDE AFGØRELSER:
{similar_decisions}

TEMPLATE EKSEMPLER:
{template_examples}

Skriv en afgørelse der følger mønstrene fra de bedste eksempler, tilpasset til denne specifikke sag.

LÆRINGSBASERET AFGØRELSE:
""")
    
    def _get_structured_fact_extraction(self) -> PromptTemplate:
        """Struktureret faktaudtræk"""
        return PromptTemplate.from_template("""
Du er ekspert i juridisk faktaanalyse. Udtræk struktureret information fra sagsdata.

RÅDATA:
{raw_data}

Udtræk og strukturér følgende information:
1. PARTER: Involverede personer/organisationer
2. DATOER: Relevante tidspunkter
3. BELØB: Økonomiske forhold
4. HANDLINGER: Hvad der er sket
5. DOKUMENTER: Relevante dokumenter
6. KONTEKST: Baggrund og omstændigheder

STRUKTURERET FAKTAUPTRÆK:
{{
    "parties": {{"name": "rolle"}},
    "dates": {{"event": "dato"}},
    "amounts": {{"description": "beløb"}},
    "actions": ["beskrivelse af handlinger"],
    "documents": ["dokumenttyper"],
    "context": "baggrund"
}}
""")
    
    def _get_conservative_fact_extraction(self) -> PromptTemplate:
        """Forsigtig faktauptræk"""
        return PromptTemplate.from_template("""
Du er juridisk ekspert. Udtræk kun fakta der er eksplicit angivet.

RÅDATA:
{raw_data}

Udtræk kun verificerbare, eksplicit angivne fakta:

VERIFICEREDE FAKTA:
""")
    
    def _get_structured_legal_reasoning(self) -> PromptTemplate:
        """Struktureret juridisk argumentation"""
        return PromptTemplate.from_template("""
Du er juridisk ekspert specialiseret i juridisk argumentation.

FAKTISKE FORHOLD:
{facts}

JURIDISK GRUNDLAG:
{legal_basis}

STRIDSPUNKTER:
{disputed_points}

Lav en struktureret juridisk argumentation:
1. RETLIGT GRUNDLAG (love og bestemmelser)
2. FAKTISK SUBSUMPTION (anvendelse på faktum)
3. RETLIG VURDERING (argumentation)
4. KONKLUSION (resultat)

JURIDISK ARGUMENTATION:
""")
    
    def _get_exploratory_legal_reasoning(self) -> PromptTemplate:
        """Udforskende juridisk argumentation"""
        return PromptTemplate.from_template("""
Du er juridisk ekspert med dyb forståelse af juridiske argumentationsteknikker.

FAKTISKE FORHOLD:
{facts}

JURIDISK GRUNDLAG:
{legal_basis}

Lav en omfattende juridisk argumentation der:
- Udforsker forskellige juridiske vinkler
- Diskuterer alternative fortolkninger
- Inkluderer præcedensbetragtninger
- Vurderer modargumenter

OMFATTENDE JURIDISK ARGUMENTATION:
""")
    
    def _get_template_analysis(self) -> PromptTemplate:
        """Analyse af uploaded templates"""
        return PromptTemplate.from_template("""
Du er ekspert i analyse af juridiske dokumenter og templates.

TEMPLATE DOKUMENT:
{template_document}

Analyser dokumentet og identificér:
1. DOKUMENTTYPE: Hvilken type juridisk dokument
2. STRUKTUR: Hovedafsnit og underafsnit
3. NØGLESEKTIONER: Vigtige juridiske elementer
4. SPROGMØNSTRE: Karakteristiske formuleringer
5. JURIDISKE ELEMENTER: Specifikke juridiske komponenter

TEMPLATE ANALYSE:
{{
    "document_type": "type af dokument",
    "structure_elements": ["hovedafsnit"],
    "key_sections": {{"section": "beskrivelse"}},
    "language_patterns": ["karakteristiske formuleringer"],
    "legal_components": ["juridiske elementer"],
    "quality_indicators": ["kvalitetsmarkører"]
}}
""")


# =============== UTILITY FUNCTIONS ===============

def get_workflow_prompt_manager(templates_dir: str = "templates") -> PromptManager:
    """Get a configured prompt manager instance for workflows"""
    return PromptManager(templates_dir=templates_dir)

def create_workflow_config(
    workflow: JuridiskWorkflow,
    strategy: PromptStrategy = None,
    template_path: str = None
) -> WorkflowConfig:
    """Create a workflow configuration"""
    if strategy is None:
        strategy = PromptStrategy.STRUCTURED if workflow in [
            JuridiskWorkflow.LEGAL_DECISION_TYPE1, 
            JuridiskWorkflow.LEGAL_DECISION_TYPE2
        ] else PromptStrategy.CONSERVATIVE
    
    return WorkflowConfig(
        workflow=workflow,
        strategy=strategy,
        template_path=template_path
    )

# Global instance
default_prompt_manager = PromptManager()

def get_prompt_for_workflow(
    prompt_type: PromptType, 
    workflow: JuridiskWorkflow, 
    strategy: PromptStrategy = None
) -> PromptTemplate:
    """Convenience function to get prompts for workflows"""
    return default_prompt_manager.get_prompt(prompt_type, workflow, strategy) 