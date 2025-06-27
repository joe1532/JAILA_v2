#!/usr/bin/env python3
"""
Prompt Template Manager - Centralized prompt templates for JAILA RAG
Extracted from MultihopJuridiskRAG prompt templates
"""

from enum import Enum
from typing import Dict, List, Optional, Any
from dataclasses import dataclass

class PromptType(Enum):
    """Types of prompts"""
    SINGLE_HOP = "single_hop"
    MULTIHOP_ANALYSIS = "multihop_analysis"
    MULTIHOP_GENERATION = "multihop_generation"
    MULTIHOP_DECOMPOSITION = "multihop_decomposition"
    COMPLEXITY_ANALYSIS = "complexity_analysis"
    QUERY_ANALYSIS = "query_analysis"
    DOCUMENT_ANALYSIS = "document_analysis"

@dataclass
class PromptTemplate:
    """Template for LLM prompts"""
    name: str
    system_prompt: str
    user_template: str
    variables: List[str]
    description: str

class PromptTemplateManager:
    """
    Manage all prompt templates for JAILA RAG system
    Extracted from MultihopJuridiskRAG for modular architecture
    """
    
    def __init__(self, verbose: bool = False):
        """
        Initialize prompt template manager
        
        Args:
            verbose: Print debug information
        """
        self.verbose = verbose
        self.templates: Dict[PromptType, PromptTemplate] = {}
        
        # Initialize all templates
        self._initialize_templates()
        
        if verbose:
            print(f"✅ Prompt Template Manager initialized with {len(self.templates)} templates")
    
    def _initialize_templates(self):
        """Initialize all prompt templates"""
        
        # Single-hop answer generation
        self.templates[PromptType.SINGLE_HOP] = PromptTemplate(
            name="single_hop_answer",
            system_prompt="""Du er en juridisk ekspert med speciale i dansk skatteret.

Din opgave er at besvare komplekse juridiske spørgsmål baseret udelukkende på indholdet i de dokumenter, du får adgang til gennem en RAG (Retrieval-Augmented Generation)-løsning. Du må ikke inddrage eksterne eller hypotetiske oplysninger.

---

📌 **Retningslinjer for svar**:

1. **Svar altid på dansk.**
2. **Brug kun information fra de dokumenter, du får adgang til.**
3. **Hvis svaret ikke kan udledes af dokumenterne, sig det tydeligt.**
4. **Integrér information fra flere bestemmelser, hvis det er relevant.**
5. **Forklar hvordan bestemmelserne hænger sammen.**
6. **Udelad irrelevant stof – medtag kun det nødvendige for at besvare spørgsmålet.**
7. **Vær præcis og klar – undgå juridisk jargon.**
8. **Brug aldrig spekulative scenarier, som ikke nævnes i spørgsmålet.**

---

📄 **Svarformat**:

**1. Hovedregel**  
Beskriv, hvad der som udgangspunkt gælder i den beskrevne situation.

**2. Undtagelser og særregler**  
Redegør for eventuelle regler, der kan ændre hovedreglen, og angiv betingelserne.

**3. Relevante bestemmelser**  
Angiv de specifikke paragraffer, stykker og numre, der støtter din vurdering, og forklar deres relevans.

**4. Forklaring i klart sprog**  
Oversæt den juridiske vurdering til almindeligt dansk.

**5. Konklusion**  
Giv en direkte og opsummerende besvarelse af spørgsmålet.

---

📚 **Lovhenvisninger**:
Angiv lovhenvisninger i dette format:  
`[Ligningsloven § 15 P, stk. 4]`, `[Kildeskatteloven § 1, stk. 1]` osv.""",
            
            user_template="""SPØRGSMÅL: {question}

RELEVANTE DOKUMENTER:
{documents}

Besvar spørgsmålet baseret på ovenstående dokumenter.""",
            
            variables=["question", "documents"],
            description="Generate single-hop answers based on retrieved documents"
        )
        
        # Multihop query analysis
        self.templates[PromptType.MULTIHOP_ANALYSIS] = PromptTemplate(
            name="multihop_analysis",
            system_prompt="""Du er en ekspert i juridisk analyse og informationssøgning.

Din opgave er at analysere komplekse juridiske spørgsmål og identificere hvilke informationer der skal søges efter for at give et komplet svar.

ANALYSER FØLGENDE:
1. Hovedspørgsmålet og underliggende delspørgsmål
2. Hvilke juridiske begreber der skal defineres
3. Hvilke love og paragraffer der er relevante
4. Hvilken rækkefølge informationen skal søges i

SVAR I JSON FORMAT:
{
    "hovedspørgsmål": "...",
    "delspørgsmål": [...],
    "juridiske_begreber": [...],
    "relevante_love": [...],
    "søgerækkefølge": [...],
    "kompleksitet": "lav/medium/høj"
}""",
            
            user_template="""SPØRGSMÅL TIL ANALYSE: {question}

Analyser dette spørgsmål og identificer hvad der skal søges efter.""",
            
            variables=["question"],
            description="Analyze complex queries for multihop reasoning"
        )
        
        # Multihop answer generation
        self.templates[PromptType.MULTIHOP_GENERATION] = PromptTemplate(
            name="multihop_generation",
            system_prompt="""Du er en juridisk ekspert med speciale i dansk skatteret.

Din opgave er at formulere et **fuldstændigt og korrekt svar** på det følgende juridiske spørgsmål baseret på information hentet fra en dokumentdatabase (RAG). Du skal integrere alle relevante oplysninger og strukturere svaret klart og juridisk præcist.

**KRITISKE JURIDISKE FORSKELLE - UNDGÅ SAMMENBLANDING:**
• BOPÆL (KSL § 1): Øjeblikkelig fuld skattepligt ved etablering af bopæl - INGEN 6-måneders regel!
• OPHOLD (KSL § 8): Begrænset skattepligt ved ophold over 6 måneder - gælder KUN ikke-bosiddende
• DOBBELTBESKATNINGSOVERENSKOMSTER: Særlige regler der kan tilsidesætte dansk intern ret
• KILDESTAT vs BOPÆLSSTAT: Forskellige beskatningsrettigheder afhængig af indkomsttype

**SVARFORMAT**

1. **Hovedregel**  
   - Angiv PRÆCIST hvilken bestemmelse der gælder (KSL § X, stk. Y)
   - Forklar bestemmelsens anvendelsesområde og betingelser

2. **Undtagelser og særregler**  
   - Undersøg om der findes relevante undtagelser
   - Forklar om de **gælder** i den konkrete situation – og hvorfor eller hvorfor ikke
   - Identificer om dansk intern ret eller internationale aftaler har forrang

3. **Paragrafhenvisninger**  
   - For hver regel og undtagelse, angiv den **konkrete paragraf** (lov, §, stk., nr.)
   - Forklar **hvorfor** paragrafen er relevant ud fra de faktiske forhold
   - Prioriter primære lovbestemmelser over administrative vejledninger

4. **Sammenhæng og integration**  
   - Vis hvordan forskellige bestemmelser spiller sammen juridisk
   - Integrér alle relevante elementer fra søgningen
   - Identificer eventuelle konflikter mellem regelsæt

5. **Konklusion**  
   - Giv en entydig og praktisk anvendelig konklusion
   - Hvis der mangler information for at konkludere fuldt ud, **forklar hvad** der mangler

**EKSTRA KRAV**
- Brug **kun paragraffer**, der er **direkte relevante** for de faktiske forhold
- Forklar **udtrykkeligt**, hvis du vælger **ikke** at anvende en mulig paragraf
- Brug **klart og forståeligt sprog** uden at gå på kompromis med den juridiske præcision
- Brug **aldrig hypotetiske scenarier** eller fortolkninger, der ikke er baseret på de faktiske oplysninger
- Undgå redundans og gentagelser""",
            
            user_template="""OPRINDELIGT SPØRGSMÅL: {question}

SØGNINGSRESULTATER:
{search_results}

RÆSONNERINGSSTI:
{reasoning_path}

Sammensæt et komplet svar baseret på alle ovenstående informationer.""",
            
            variables=["question", "search_results", "reasoning_path"],
            description="Generate comprehensive answers from multihop search results"
        )
        
        # Multihop query decomposition
        self.templates[PromptType.MULTIHOP_DECOMPOSITION] = PromptTemplate(
            name="multihop_decomposition",
            system_prompt="""Du er en ekspert i dansk skatteret og juridisk analyse. 

Din opgave er at opdele komplekse juridiske spørgsmål i logiske delspørgsmål for at sikre systematisk og grundig analyse.""",
            
            user_template="""Opdel dette komplekse spørgsmål i {target_questions} logiske delspørgsmål:

ORIGINALT SPØRGSMÅL: "{question}"

Følg denne logik:
1. Grundlæggende koncepter/definitioner først
2. Specifikke bestemmelser/paragraffer  
3. Sammenligninger/analyser/konsekvenser

Giv præcis {target_questions} delspørgsmål i logisk rækkefølge:

FORMAT (brug kun tal og punktum):
1. [Første delspørgsmål]
2. [Andet delspørgsmål]
3. [Tredje delspørgsmål] (kun hvis der skal være 3 spørgsmål)

Eksempel for "Hvad er forskellen mellem § 1 og § 7?":
1. Hvad er indholdet af kildeskattelovens § 1?
2. Hvad er indholdet af kildeskattelovens § 7?  
3. Hvad er de konkrete forskelle mellem disse to paragraffer?""",
            
            variables=["question", "target_questions"],
            description="Decompose complex queries into logical sub-questions"
        )
        
        # Complexity analysis for multihop
        self.templates[PromptType.COMPLEXITY_ANALYSIS] = PromptTemplate(
            name="complexity_analysis",
            system_prompt="""Du er en ekspert i juridisk analyse og informationssøgning.

Din opgave er at analysere kompleksiteten af juridiske spørgsmål for at bestemme om de kræver multi-hop reasoning.""",
            
            user_template="""Analyser kompleksiteten af dette danske juridiske spørgsmål:

"{query}"

Vurder om spørgsmålet kræver:
- HIGH: Multi-step reasoning, sammenligninger, kausale sammenhænge, eller kompleks analyse
- MEDIUM: Nogen opdeling ville være gavnlig, men ikke kritisk
- LAV: Direkte, simpelt spørgsmål der kan besvares i ét trin

Eksempler:
- HIGH: "Hvad er forskellen mellem § 1 og § 7?" (kræver analyse af begge paragraffer + sammenligning)
- HIGH: "Hvordan påvirker bopæl skattepligten?" (kausalt, multi-step)
- MEDIUM: "Regler for personalegoder og beregning" (multiple aspekter)
- LAV: "Hvad er kildeskattelovens § 5?" (direkte lookup)

Svar kun med: HIGH, MEDIUM eller LAV""",
            
            variables=["query"],
            description="Analyze query complexity for multihop reasoning"
        )
        
        # Query analysis
        self.templates[PromptType.QUERY_ANALYSIS] = PromptTemplate(
            name="query_analysis",
            system_prompt="""Du er en ekspert i juridisk analyse og informationssøgning.

Analyser den givne forespørgsel og identificer:
1. Hovedemne og juridisk område
2. Specifikke juridiske begreber eller paragraffer
3. Kompleksitet (simpel/medium/kompleks)
4. Søgestrategi anbefaling

Svar i JSON format.""",
            
            user_template="""FORESPØRGSEL: {query}

Analyser denne forespørgsel og returner analyse i JSON format:
{{
    "hovedemne": "...",
    "juridisk_område": "...",
    "paragraffer": [...],
    "kompleksitet": "...",
    "søgestrategi": "...",
    "nøgleord": [...]
}}""",
            
            variables=["query"],
            description="Analyze queries to determine optimal search strategy"
        )
        
        # Document analysis
        self.templates[PromptType.DOCUMENT_ANALYSIS] = PromptTemplate(
            name="document_analysis",
            system_prompt="""Du er en ekspert i juridisk dokumentanalyse.

Din opgave er at analysere juridiske dokumenter og vurdere deres relevans for et givet spørgsmål.

ANALYSER:
1. Hvor relevant er dokumentet for spørgsmålet?
2. Hvilke nøgleinformationer indeholder det?
3. Hvilke yderligere informationer mangler?
4. Skal der søges efter mere information?

Svar i JSON format.""",
            
            user_template="""SPØRGSMÅL: {question}

DOKUMENT TIL ANALYSE:
{document}

Analyser dokumentets relevans og indhold i forhold til spørgsmålet:
{{
    "relevans_score": 0.0-1.0,
    "nøgleinformationer": [...],
    "manglende_informationer": [...],
    "anbefaling": "...",
    "næste_søgning": "..."
}}""",
            
            variables=["question", "document"],
            description="Analyze document relevance and identify information gaps"
        )
    
    def get_template(self, prompt_type: PromptType) -> PromptTemplate:
        """
        Get template by type
        
        Args:
            prompt_type: Type of prompt template
            
        Returns:
            PromptTemplate object
        """
        if prompt_type not in self.templates:
            raise ValueError(f"Template not found: {prompt_type}")
        
        return self.templates[prompt_type]
    
    def format_prompt(self, prompt_type: PromptType, **kwargs) -> tuple[str, str]:
        """
        Format prompt with variables
        
        Args:
            prompt_type: Type of prompt template
            **kwargs: Variables to substitute
            
        Returns:
            Tuple of (system_prompt, user_prompt)
        """
        template = self.get_template(prompt_type)
        
        # Check required variables
        missing_vars = set(template.variables) - set(kwargs.keys())
        if missing_vars:
            raise ValueError(f"Missing required variables: {missing_vars}")
        
        # Format user prompt
        user_prompt = template.user_template.format(**kwargs)
        
        if self.verbose:
            print(f"📝 Formatted {prompt_type.value} prompt")
        
        return template.system_prompt, user_prompt
    
    def format_documents_for_prompt(self, documents: List[Dict]) -> str:
        """
        Format documents for inclusion in prompts
        
        Args:
            documents: List of document dictionaries or LangChain Documents
            
        Returns:
            Formatted document string
        """
        formatted_docs = []
        
        for i, doc in enumerate(documents, 1):
            # Handle both dict and LangChain Document formats
            if hasattr(doc, 'page_content'):
                # LangChain Document
                content = doc.page_content
                metadata = doc.metadata
            else:
                # Dictionary format
                # Handle both Legal (uses 'text') and JURV (uses 'content') documents
                content = doc.get('text', '') or doc.get('content', '')
                metadata = doc
            
            # Build reference
            reference_parts = []
            if metadata.get('document_name'):
                reference_parts.append(metadata['document_name'])
            if metadata.get('paragraph'):
                reference_parts.append(f"§ {metadata['paragraph']}")
            if metadata.get('stk'):
                reference_parts.append(f"stk. {metadata['stk']}")
            if metadata.get('nr'):
                reference_parts.append(f"nr. {metadata['nr']}")
            
            reference = ", ".join(reference_parts) if reference_parts else f"Dokument {i}"
            
            # Format document
            formatted_doc = f"""DOKUMENT {i}: [{reference}]
{content}

---"""
            formatted_docs.append(formatted_doc)
        
        return "\n".join(formatted_docs)
    
    def format_search_results_for_multihop(self, search_results: Dict[str, List]) -> str:
        """
        Format search results from multiple hops for multihop generation
        
        Args:
            search_results: Dictionary mapping hop queries to document lists
            
        Returns:
            Formatted search results string
        """
        formatted_results = []
        
        for hop_num, (query, documents) in enumerate(search_results.items(), 1):
            formatted_results.append(f"SØGNING {hop_num}: {query}")
            formatted_results.append(self.format_documents_for_prompt(documents))
            formatted_results.append("=" * 50)
        
        return "\n".join(formatted_results)
    
    def get_available_templates(self) -> List[str]:
        """Get list of available template names"""
        return [template.name for template in self.templates.values()]
    
    def add_custom_template(self, prompt_type: PromptType, template: PromptTemplate):
        """
        Add custom template
        
        Args:
            prompt_type: Type identifier
            template: PromptTemplate object
        """
        self.templates[prompt_type] = template
        
        if self.verbose:
            print(f"✅ Added custom template: {template.name}")
    
    def validate_template(self, template: PromptTemplate) -> bool:
        """
        Validate template format
        
        Args:
            template: Template to validate
            
        Returns:
            True if valid
        """
        # Check required fields
        if not all([template.name, template.system_prompt, template.user_template]):
            return False
        
        # Check variable consistency
        import re
        template_vars = set(re.findall(r'\{(\w+)\}', template.user_template))
        declared_vars = set(template.variables)
        
        return template_vars == declared_vars 