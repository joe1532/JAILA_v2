"""
MCP Phase 2: Cross-source Reasoning Engine
Intelligent juridisk hierarkisk analyse og subsumption chains
Opdateret til dansk juridisk metode: National ret først → Retspraksis → DJV validering
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any, Tuple
from enum import Enum
import re
from datetime import datetime

class LegalSourceType(Enum):
    """Juridiske kildetyper med dansk juridisk hierarki"""
    STATUTORY_LAW = "statutory_law"  # Prioritet 1 - Primær hjemmel (love)
    CASE_LAW = "case_law"           # Prioritet 2 - Fortolkning (retspraksis)
    TREATY_LAW = "treaty_law"       # Prioritet 3 - International koordination (DBO)
    ADMINISTRATIVE_GUIDANCE = "administrative_guidance"  # Prioritet 4 - Støtte/validering (DJV)

class LegalDomain(Enum):
    """Juridiske domæner"""
    TAX_LAW = "tax_law"
    INTERNATIONAL_TAX = "international_tax"
    PROPERTY_LAW = "property_law"

class CaseDimension(Enum):
    """Sagens dimension"""
    NATIONAL = "national"           # Kun danske forhold
    INTERNATIONAL = "international" # Flere lande involveret

class DJVStatus(Enum):
    """DJV's position i forhold til juridisk konklusion"""
    AGREES = "agrees"               # DJV støtter konklusionen
    SILENT = "silent"               # DJV omtaler ikke emnet
    DISAGREES = "disagrees"         # DJV er uenig - kræver undersøgelse

@dataclass
class LegalSource:
    """Juridisk kilde med metadata"""
    source_id: str
    title: str
    source_type: LegalSourceType
    domain: LegalDomain
    priority: int
    authority_level: float  # 0.0-1.0
    jurisdiction: str = "DK"

@dataclass
class CaseDimensionAnalysis:
    """Analyse af sagens dimension"""
    scope: CaseDimension
    primary_jurisdiction: str
    secondary_jurisdictions: List[str] = field(default_factory=list)
    international_indicators: List[str] = field(default_factory=list)

@dataclass
class DJVValidation:
    """DJV validering af juridisk konklusion"""
    status: DJVStatus
    confidence: float
    djv_position: Optional[str] = None
    conflict_description: Optional[str] = None
    investigation_required: bool = False

@dataclass
class SubsumptionLink:
    """Link i juridisk subsumptionskæde"""
    rule: str
    facts: List[str]
    conclusion: str
    confidence: float
    source: LegalSource
    reasoning: str = ""

@dataclass
class SubsumptionChain:
    """Komplet juridisk subsumptionskæde"""
    links: List[SubsumptionLink]
    primary_conclusion: str
    overall_confidence: float
    reasoning_path: List[str] = field(default_factory=list)
    
    def add_link(self, link: SubsumptionLink):
        """Add link to subsumption chain"""
        self.links.append(link)
        self.reasoning_path.append(f"{link.rule} → {link.conclusion}")
        # Recalculate overall confidence
        if self.links:
            self.overall_confidence = sum(link.confidence for link in self.links) / len(self.links)

@dataclass
class LegalConflict:
    """Konflikt mellem juridiske kilder"""
    source1: LegalSource
    source2: LegalSource
    conflict_type: str
    description: str
    resolution: Optional[str] = None
    resolution_rationale: Optional[str] = None

@dataclass
class NationalLegalAnalysis:
    """Analyse af national ret (dansk metode)"""
    primary_statutory_authority: Optional[LegalSource]
    interpretive_case_law: List[LegalSource] = field(default_factory=list)
    djv_validation: Optional[DJVValidation] = None
    legal_conclusion: str = ""
    confidence_score: float = 0.0

@dataclass
class CrossSourceAnalysis:
    """Resultat af cross-source reasoning analyse (opdateret dansk metode)"""
    case_dimension: CaseDimensionAnalysis
    national_analysis: NationalLegalAnalysis
    treaty_coordination: Optional[LegalSource] = None
    conflicts_identified: List[LegalConflict] = field(default_factory=list)
    resolution_rationale: str = ""
    subsumption_chain: SubsumptionChain = None
    confidence_score: float = 0.0
    applicable_domains: List[LegalDomain] = field(default_factory=list)
    cross_references: List[str] = field(default_factory=list)

class CrossSourceReasoningEngine:
    """
    MCP Phase 2: Cross-source Reasoning Engine
    
    Implementerer dansk juridisk metode:
    1. Dimensionsanalyse (National vs International)
    2. National ret klarlægning (Lov → Retspraksis → DJV)
    3. International koordination (hvis relevant)
    4. DJV validering og konfliktløsning
    """
    
    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        
        # Dansk juridisk hierarki (uden EU-ret)
        self.legal_hierarchy = {
            LegalSourceType.STATUTORY_LAW: {"priority": 1, "authority": 1.0},
            LegalSourceType.CASE_LAW: {"priority": 2, "authority": 0.9},
            LegalSourceType.TREATY_LAW: {"priority": 3, "authority": 0.85},
            LegalSourceType.ADMINISTRATIVE_GUIDANCE: {"priority": 4, "authority": 0.7}
        }
        
        # Known legal sources
        self.legal_sources = self._initialize_legal_sources()
        
        # International indicators
        self.international_indicators = [
            'grænsegænger', 'udland', 'international', 'dbo', 
            'dobbeltbeskatning', 'udenlandsk', 'treaty', 'foreign',
            'grænsearbejder', 'cross-border', 'bilateral'
        ]
    
    def _initialize_legal_sources(self) -> Dict[str, LegalSource]:
        """Initialize known legal sources"""
        sources = {}
        
        # Danish statutory law (Prioritet 1)
        sources["ligningsloven"] = LegalSource(
            source_id="LL",
            title="Ligningsloven",
            source_type=LegalSourceType.STATUTORY_LAW,
            domain=LegalDomain.TAX_LAW,
            priority=1,
            authority_level=1.0,
            jurisdiction="DK"
        )
        
        sources["kildeskatteloven"] = LegalSource(
            source_id="KSL",
            title="Kildeskatteloven",
            source_type=LegalSourceType.STATUTORY_LAW,
            domain=LegalDomain.TAX_LAW,
            priority=1,
            authority_level=1.0,
            jurisdiction="DK"
        )
        
        # Case law (Prioritet 2)
        sources["skm_decisions"] = LegalSource(
            source_id="SKM",
            title="SKM Afgørelser",
            source_type=LegalSourceType.CASE_LAW,
            domain=LegalDomain.TAX_LAW,
            priority=2,
            authority_level=0.9,
            jurisdiction="DK"
        )
        
        # Treaty law (Prioritet 3 - kun hvis international)
        sources["dbo_austria"] = LegalSource(
            source_id="DBO_AT",
            title="Dobbeltbeskatningsoverenskomst Danmark-Østrig",
            source_type=LegalSourceType.TREATY_LAW,
            domain=LegalDomain.INTERNATIONAL_TAX,
            priority=3,
            authority_level=0.85,
            jurisdiction="DK-AT"
        )
        
        # Administrative guidance (Prioritet 4 - DJV)
        sources["djv"] = LegalSource(
            source_id="DJV",
            title="Den Juridiske Vejledning",
            source_type=LegalSourceType.ADMINISTRATIVE_GUIDANCE,
            domain=LegalDomain.TAX_LAW,
            priority=4,
            authority_level=0.7,
            jurisdiction="DK"
        )
        
        return sources
    
    def analyze_cross_source_hierarchy(
        self, 
        search_results: List[Dict[str, Any]], 
        query_context: Dict[str, Any]
    ) -> CrossSourceAnalysis:
        """
        Perform comprehensive cross-source legal hierarchy analysis
        Følger dansk juridisk metode
        """
        if self.verbose:
            print(f"🏛️ Dansk juridisk analyse for {len(search_results)} kilder...")
        
        # Step 1: Analyser sagens dimension
        case_dimension = self._analyze_case_dimension(query_context)
        
        # Step 2: Klassificer søgeresultater efter kildetype
        classified_results = self._classify_results_by_source(search_results)
        
        # Step 3: Analyser national ret FØRST (dansk metode)
        national_analysis = self._analyze_national_law_first(
            classified_results, query_context
        )
        
        # Step 4: International koordination (kun hvis relevant)
        treaty_coordination = None
        if case_dimension.scope == CaseDimension.INTERNATIONAL:
            treaty_coordination = self._coordinate_international_aspects(
                national_analysis, classified_results
            )
        
        # Step 5: Identificer juridiske domæner
        involved_domains = self._identify_legal_domains(search_results, query_context)
        
        # Step 6: Byg subsumptionskæde
        subsumption_chain = self._build_subsumption_chain(
            national_analysis, query_context, involved_domains
        )
        
        # Step 7: Identificer og løs konflikter
        conflicts = self._identify_legal_conflicts(classified_results)
        resolved_conflicts = self._resolve_legal_conflicts(conflicts)
        
        # Step 8: Generer krydshenvinsinger
        cross_references = self._generate_cross_references(classified_results, query_context)
        
        # Step 9: Beregn samlet konfidenceniveau
        confidence = self._calculate_legal_confidence(
            national_analysis, subsumption_chain, resolved_conflicts
        )
        
        return CrossSourceAnalysis(
            case_dimension=case_dimension,
            national_analysis=national_analysis,
            treaty_coordination=treaty_coordination,
            conflicts_identified=resolved_conflicts,
            resolution_rationale=self._generate_resolution_rationale(
                national_analysis, resolved_conflicts
            ),
            subsumption_chain=subsumption_chain,
            confidence_score=confidence,
            applicable_domains=involved_domains,
            cross_references=cross_references
        )
    
    def _analyze_case_dimension(
        self, 
        query_context: Dict[str, Any]
    ) -> CaseDimensionAnalysis:
        """Analyser om sagen har national eller international dimension"""
        
        query = query_context.get('query', '').lower()
        
        # Check for international indicators
        found_indicators = [
            indicator for indicator in self.international_indicators 
            if indicator in query
        ]
        
        # Extract potential foreign countries
        foreign_countries = self._extract_foreign_countries(query)
        
        scope = CaseDimension.INTERNATIONAL if (found_indicators or foreign_countries) else CaseDimension.NATIONAL
        
        if self.verbose and scope == CaseDimension.INTERNATIONAL:
            print(f"🌍 International dimension detected: {found_indicators}")
        
        return CaseDimensionAnalysis(
            scope=scope,
            primary_jurisdiction="DK",  # Altid Danmark først
            secondary_jurisdictions=foreign_countries,
            international_indicators=found_indicators
        )
    
    def _extract_foreign_countries(self, query: str) -> List[str]:
        """Extract foreign countries from query"""
        countries = {
            'tyskland': 'DE', 'germany': 'DE', 'tysk': 'DE',
            'østrig': 'AT', 'austria': 'AT', 'østrigsk': 'AT',
            'sverige': 'SE', 'sweden': 'SE', 'svensk': 'SE',
            'norge': 'NO', 'norway': 'NO', 'norsk': 'NO'
        }
        
        found_countries = []
        for country_name, country_code in countries.items():
            if country_name in query:
                found_countries.append(country_code)
        
        return found_countries
    
    def _analyze_national_law_first(
        self,
        classified_results: Dict[str, List[Dict[str, Any]]],
        query_context: Dict[str, Any]
    ) -> NationalLegalAnalysis:
        """
        Analyser national ret først (dansk juridisk metode)
        1. Find lovhjemmel (statutory law)
        2. Find fortolkende retspraksis (case law)
        3. Valider med DJV (administrative guidance)
        """
        
        # Step 1: Find primær lovhjemmel
        primary_statutory = self._find_statutory_authority(classified_results)
        
        # Step 2: Find fortolkende retspraksis
        interpretive_case_law = self._find_interpretive_case_law(
            classified_results, primary_statutory
        )
        
        # Step 3: Find DJV position og valider
        djv_validation = self._validate_with_djv(
            classified_results, query_context, primary_statutory
        )
        
        # Step 4: Form legal conclusion
        legal_conclusion = self._form_legal_conclusion(
            primary_statutory, interpretive_case_law, djv_validation, query_context
        )
        
        # Step 5: Calculate confidence
        confidence = self._calculate_national_confidence(
            primary_statutory, interpretive_case_law, djv_validation
        )
        
        return NationalLegalAnalysis(
            primary_statutory_authority=primary_statutory,
            interpretive_case_law=interpretive_case_law,
            djv_validation=djv_validation,
            legal_conclusion=legal_conclusion,
            confidence_score=confidence
        )
    
    def _find_statutory_authority(
        self, 
        classified_results: Dict[str, List[Dict[str, Any]]]
    ) -> Optional[LegalSource]:
        """Find primær lovhjemmel"""
        
        if classified_results.get("statutory"):
            # Prioriter Ligningsloven over andre love
            for result in classified_results["statutory"]:
                title = result.get('title', '').lower()
                if 'ligningsloven' in title:
                    return self.legal_sources["ligningsloven"]
                elif 'kildeskatteloven' in title:
                    return self.legal_sources["kildeskatteloven"]
            
            # Fallback til første statutory source
            return self.legal_sources["ligningsloven"]
        
        return None
    
    def _find_interpretive_case_law(
        self,
        classified_results: Dict[str, List[Dict[str, Any]]],
        primary_statutory: Optional[LegalSource]
    ) -> List[LegalSource]:
        """Find retspraksis der fortolker den primære lovhjemmel"""
        
        case_law_sources = []
        
        if classified_results.get("case_law") and primary_statutory:
            # Find case law relevant to the statutory authority
            case_law_sources.append(self.legal_sources["skm_decisions"])
        
        return case_law_sources
    
    def _validate_with_djv(
        self,
        classified_results: Dict[str, List[Dict[str, Any]]],
        query_context: Dict[str, Any],
        primary_statutory: Optional[LegalSource]
    ) -> Optional[DJVValidation]:
        """Valider juridisk konklusion med DJV"""
        
        djv_results = classified_results.get("administrative", [])
        
        if not djv_results:
            return DJVValidation(
                status=DJVStatus.SILENT,
                confidence=0.7,
                djv_position="DJV omtaler ikke dette emne"
            )
        
        # Analyse DJV's position
        djv_content = " ".join([result.get('text', '') for result in djv_results]).lower()
        query = query_context.get('query', '').lower()
        
        # Simple alignment check (can be enhanced with NLP)
        alignment_score = self._calculate_djv_alignment(query, djv_content)
        
        if alignment_score > 0.8:
            status = DJVStatus.AGREES
            confidence = 0.9
            investigation_required = False
        elif alignment_score < 0.3:
            status = DJVStatus.DISAGREES
            confidence = 0.4
            investigation_required = True
        else:
            status = DJVStatus.SILENT
            confidence = 0.7
            investigation_required = False
        
        return DJVValidation(
            status=status,
            confidence=confidence,
            djv_position=f"DJV alignment score: {alignment_score:.2f}",
            investigation_required=investigation_required
        )
    
    def _calculate_djv_alignment(self, query: str, djv_content: str) -> float:
        """Beregn alignment mellem query og DJV indhold (forbedret)"""
        
        # Normalize text
        query_lower = query.lower()
        djv_lower = djv_content.lower()
        
        # Extract key terms (remove common words)
        common_words = {'og', 'i', 'af', 'til', 'for', 'på', 'med', 'er', 'skal', 'kan', 'der', 'den', 'det', 'som', 'efter', 'ved', 'om', 'fra'}
        
        query_words = set(word for word in query_lower.split() if word not in common_words and len(word) > 2)
        djv_words = set(word for word in djv_lower.split() if word not in common_words and len(word) > 2)
        
        if not query_words or not djv_words:
            return 0.1  # Minimum alignment
        
        # Calculate multiple similarity measures
        
        # 1. Jaccard similarity (word overlap)
        intersection = len(query_words.intersection(djv_words))
        union = len(query_words.union(djv_words))
        jaccard = intersection / union if union > 0 else 0.0
        
        # 2. Substring matching (for legal terms like § 33A)
        substring_matches = 0
        for query_word in query_words:
            if any(query_word in djv_word or djv_word in query_word for djv_word in djv_words):
                substring_matches += 1
        substring_score = substring_matches / len(query_words) if query_words else 0.0
        
        # 3. Legal concept matching (boost for legal terms) - ENHANCED
        legal_terms = {'§', 'stk', 'nr', 'litra', 'lempelse', 'beskatning', 'skat', 'grænsegænger', 'dbo', 'beregning', 'juridisk', 'vejledning', 'administrative', 'guidance', 'efter', 'relevant', 'bestemmelser', 'koordination'}
        legal_matches = sum(1 for term in legal_terms if term in query_lower and term in djv_lower)
        legal_boost = min(legal_matches * 0.25, 0.5)  # Increased from 0.2 to 0.25, max from 0.4 to 0.5
        
        # 4. Special handling for very legal-heavy queries (like § references)
        specialized_legal_boost = 0.0
        if '§' in query_lower and any(legal_word in djv_lower for legal_word in ['juridisk', 'vejledning', 'bestemmelse', 'lov']):
            specialized_legal_boost = 0.15  # Extra boost for legal references with legal context
        
        # 5. Special boost for key legal processes (lempelse, beregning, etc.)
        process_boost = 0.0
        legal_processes = ['lempelse', 'beregning', 'dbo', 'grænsegænger', 'beskatning', 'koordination']
        if any(process in query_lower for process in legal_processes):
            if any(context_word in djv_lower for context_word in ['administrative', 'guidance', 'vejledning', 'juridisk', 'relevant', 'bestemmelser']):
                process_boost = 0.15  # Boost for legal processes in legal context
        
        # 6. Additional boost for recognized legal language patterns
        pattern_boost = 0.0
        if any(legal_context in djv_lower for legal_context in ['relevant bestemmelser', 'juridisk vejledning', 'administrative guidance']):
            pattern_boost = 0.1  # Boost for recognized legal language patterns
        
        # Combine scores with weights
        combined_score = (jaccard * 0.3) + (substring_score * 0.3) + legal_boost + specialized_legal_boost + process_boost + pattern_boost + 0.1
        
        return min(1.0, max(0.1, combined_score))
    
    def _form_legal_conclusion(
        self,
        primary_statutory: Optional[LegalSource],
        interpretive_case_law: List[LegalSource],
        djv_validation: Optional[DJVValidation],
        query_context: Dict[str, Any]
    ) -> str:
        """Form juridisk konklusion baseret på kilder"""
        
        query = query_context.get('query', '')
        conclusion_parts = []
        
        if primary_statutory:
            conclusion_parts.append(f"Hjemmel findes i {primary_statutory.title}")
        
        if interpretive_case_law:
            conclusion_parts.append(f"Fortolket gennem {len(interpretive_case_law)} retspraksis-afgørelse(r)")
        
        if djv_validation:
            if djv_validation.status == DJVStatus.AGREES:
                conclusion_parts.append("DJV støtter konklusionen")
            elif djv_validation.status == DJVStatus.DISAGREES:
                conclusion_parts.append("⚠️ DJV konflikt kræver undersøgelse")
            else:
                conclusion_parts.append("DJV omtaler ikke emnet")
        
        return f"Juridisk analyse af '{query}': " + " | ".join(conclusion_parts)
    
    def _calculate_national_confidence(
        self,
        primary_statutory: Optional[LegalSource],
        interpretive_case_law: List[LegalSource],
        djv_validation: Optional[DJVValidation]
    ) -> float:
        """Beregn konfidence for national ret analyse"""
        
        confidence = 0.0
        
        # Base confidence from statutory authority
        if primary_statutory:
            confidence += 0.6  # Increased from 0.5 to 0.6 - statutory law is strong
        
        # Boost from interpretive case law
        if interpretive_case_law:
            confidence += min(len(interpretive_case_law) * 0.25, 0.4)  # Increased from 0.2 to 0.25, max from 0.3 to 0.4
        
        # DJV validation impact - improved conflict handling
        if djv_validation:
            if djv_validation.status == DJVStatus.AGREES:
                confidence += 0.2
            elif djv_validation.status == DJVStatus.DISAGREES:
                # For conflicts, we rely more on statutory + case law hierarchy
                # Only penalize slightly since Danish hierarchy prioritizes statutory over administrative
                confidence -= 0.1  # Reduced penalty from -0.3 to -0.1
            # SILENT has no impact
        
        return max(0.0, min(1.0, confidence))
    
    def _coordinate_international_aspects(
        self,
        national_analysis: NationalLegalAnalysis,
        classified_results: Dict[str, List[Dict[str, Any]]]
    ) -> Optional[LegalSource]:
        """Koordiner national ret med international ret (kun hvis relevant)"""
        
        if classified_results.get("treaty"):
            # Find relevant DBO
            return self.legal_sources.get("dbo_austria")
        
        return None
    
    def _classify_results_by_source(
        self, 
        search_results: List[Dict[str, Any]]
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Classify search results by legal source type"""
        classified = {
            "statutory": [],
            "case_law": [],
            "treaty": [],
            "administrative": [],
            "unknown": []
        }
        
        for result in search_results:
            source_type = self._identify_source_type(result)
            
            if source_type == LegalSourceType.STATUTORY_LAW:
                classified["statutory"].append(result)
            elif source_type == LegalSourceType.CASE_LAW:
                classified["case_law"].append(result)
            elif source_type == LegalSourceType.TREATY_LAW:
                classified["treaty"].append(result)
            elif source_type == LegalSourceType.ADMINISTRATIVE_GUIDANCE:
                classified["administrative"].append(result)
            else:
                classified["unknown"].append(result)
        
        return classified
    
    def _identify_source_type(self, result: Dict[str, Any]) -> LegalSourceType:
        """Identify legal source type from search result"""
        title = result.get('title', '').lower()
        text = result.get('text', '').lower()
        source = result.get('source', '').lower()
        
        # Case law patterns (højeste prioritet for identifikation)
        if any(pattern in title or pattern in text for pattern in [
            'skm', 'dom', 'kendelse', 'afgørelse', 'sag', 'landsskatteretten',
            'højesteret', 'østre landsret', 'vestre landsret'
        ]):
            return LegalSourceType.CASE_LAW
        
        # Treaty law (DBO) patterns
        if any(pattern in title or pattern in text for pattern in [
            'dobbeltbeskatning', 'dbo', 'overenskomst', 'treaty', 'bilateral'
        ]):
            return LegalSourceType.TREATY_LAW
        
        # Administrative guidance patterns (DJV)
        if any(pattern in title or pattern in source for pattern in [
            'juridiske vejledning', 'djv', 'vejledning', 'administrative'
        ]):
            return LegalSourceType.ADMINISTRATIVE_GUIDANCE
        
        # Statutory law patterns (default for Danish laws)
        if any(pattern in title or pattern in text for pattern in [
            'ligningsloven', 'kildeskatteloven', 'personskatteloven', 
            'aktieavancebeskatningsloven', 'lov', '§'
        ]):
            return LegalSourceType.STATUTORY_LAW
        
        return LegalSourceType.STATUTORY_LAW  # Default
    
    def _identify_legal_domains(
        self, 
        search_results: List[Dict[str, Any]], 
        query_context: Dict[str, Any]
    ) -> List[LegalDomain]:
        """Identify involved legal domains"""
        domains = set()
        
        # Analyze search results
        for result in search_results:
            content = f"{result.get('title', '')} {result.get('text', '')}".lower()
            
            if any(term in content for term in ['skat', 'beskatning', 'indkomst']):
                domains.add(LegalDomain.TAX_LAW)
            
            if any(term in content for term in ['international', 'dbo', 'grænsegænger']):
                domains.add(LegalDomain.INTERNATIONAL_TAX)
            
            if any(term in content for term in ['ejendom', 'bolig', 'fast ejendom']):
                domains.add(LegalDomain.PROPERTY_LAW)
        
        # Analyze query context
        query = query_context.get('query', '').lower()
        if 'international' in query or 'grænsegænger' in query:
            domains.add(LegalDomain.INTERNATIONAL_TAX)
        
        return list(domains)
    
    def _build_subsumption_chain(
        self, 
        national_analysis: NationalLegalAnalysis,
        query_context: Dict[str, Any],
        domains: List[LegalDomain]
    ) -> SubsumptionChain:
        """Build logical subsumption chain baseret på dansk juridisk metode"""
        
        chain = SubsumptionChain(
            links=[],
            primary_conclusion="",
            overall_confidence=0.0
        )
        
        query = query_context.get('query', '')
        entities = query_context.get('entities', [])
        
        # Build subsumption based on national analysis
        if national_analysis.primary_statutory_authority:
            # Primary statutory link
            statutory_link = SubsumptionLink(
                rule=f"{national_analysis.primary_statutory_authority.title} giver hjemmel",
                facts=[f"Juridisk spørgsmål: {query}"],
                conclusion="Lovhjemmel identificeret",
                confidence=0.9,
                source=national_analysis.primary_statutory_authority,
                reasoning="Primær lovgivning giver direkte hjemmel"
            )
            chain.add_link(statutory_link)
        
        # Add interpretive case law if available
        if national_analysis.interpretive_case_law:
            case_law_link = SubsumptionLink(
                rule="Retspraksis fortolker lovbestemmelsen",
                facts=[f"Relevant retspraksis fundet"],
                conclusion="Fortolkning understøttet af retspraksis",
                confidence=0.8,
                source=national_analysis.interpretive_case_law[0],
                reasoning="Retspraksis giver fortolkningsbidrag"
            )
            chain.add_link(case_law_link)
        
        # Add DJV validation
        if national_analysis.djv_validation:
            djv_confidence = 0.7
            djv_conclusion = "DJV position analyseret"
            
            if national_analysis.djv_validation.status == DJVStatus.AGREES:
                djv_conclusion = "DJV støtter konklusionen"
                djv_confidence = 0.8
            elif national_analysis.djv_validation.status == DJVStatus.DISAGREES:
                djv_conclusion = "DJV konflikt identificeret"
                djv_confidence = 0.4
            
            djv_link = SubsumptionLink(
                rule="DJV position evalueret",
                facts=[f"DJV status: {national_analysis.djv_validation.status.value}"],
                conclusion=djv_conclusion,
                confidence=djv_confidence,
                source=self.legal_sources["djv"],
                reasoning=f"DJV validering: {national_analysis.djv_validation.status.value}"
            )
            chain.add_link(djv_link)
        
        # Set primary conclusion
        if chain.links:
            chain.primary_conclusion = national_analysis.legal_conclusion
        else:
            chain.primary_conclusion = f"Juridisk analyse af: {query}"
            chain.overall_confidence = 0.5
        
        return chain
    
    def _identify_legal_conflicts(
        self, 
        classified_results: Dict[str, List[Dict[str, Any]]]
    ) -> List[LegalConflict]:
        """Identify conflicts between legal sources"""
        conflicts = []
        
        # Check for DBO vs national law conflicts
        if classified_results.get("treaty") and classified_results.get("statutory"):
            conflict = LegalConflict(
                source1=self.legal_sources["dbo_austria"],
                source2=self.legal_sources["ligningsloven"],
                conflict_type="coordination",
                description="DBO og national lovgivning skal koordineres"
            )
            conflicts.append(conflict)
        
        # Check for case law vs statutory conflicts
        if classified_results.get("case_law") and classified_results.get("statutory"):
            # This is usually not a conflict but interpretation
            pass
        
        return conflicts
    
    def _resolve_legal_conflicts(
        self, 
        conflicts: List[LegalConflict]
    ) -> List[LegalConflict]:
        """Resolve identified legal conflicts using Danish legal hierarchy"""
        for conflict in conflicts:
            if conflict.source1.priority < conflict.source2.priority:
                # Lower number = higher priority in new system
                conflict.resolution = f"{conflict.source1.title} har forrang"
                conflict.resolution_rationale = "Højere hierarkisk prioritet i dansk ret"
            else:
                conflict.resolution = f"{conflict.source2.title} har forrang"
                conflict.resolution_rationale = "Højere hierarkisk prioritet i dansk ret"
        
        return conflicts
    
    def _generate_cross_references(
        self,
        classified_results: Dict[str, List[Dict[str, Any]]],
        query_context: Dict[str, Any]
    ) -> List[str]:
        """Generate relevant cross-references baseret på dansk juridisk praksis"""
        cross_refs = []
        
        query = query_context.get('query', '').lower()
        
        # International tax cross-references
        if 'grænsegænger' in query or 'international' in query:
            cross_refs.extend([
                "Undersøg relevant DBO artikel",
                "Sammenlign med § 33A lempelsesregler",
                "Tjek kildeskattelovens § 1 om skattepligt"
            ])
        
        # § 33A specific cross-references
        if '33a' in query:
            cross_refs.extend([
                "Se kildeskattelovens § 1 om fuld skattepligt",
                "Overvej DBO-koordination hvis relevant",
                "Tjek beregningsregler i § 33A, stk. 2-4"
            ])
        
        # General tax law cross-references
        if any(term in query for term in ['beskatning', 'skat', 'indkomst']):
            cross_refs.extend([
                "Overvej personskattelovens bestemmelser",
                "Tjek eventuelle overgangsbestemmelser",
                "Se DJV for administrative retningslinjer"
            ])
        
        return cross_refs
    
    def _calculate_legal_confidence(
        self, 
        national_analysis: NationalLegalAnalysis,
        subsumption_chain: SubsumptionChain,
        resolved_conflicts: List[LegalConflict]
    ) -> float:
        """Calculate overall confidence in legal analysis"""
        
        # Base confidence from national analysis
        base_confidence = national_analysis.confidence_score
        
        # Boost from subsumption chain quality
        if subsumption_chain and subsumption_chain.overall_confidence > 0:
            chain_boost = min(subsumption_chain.overall_confidence * 0.2, 0.2)
        else:
            chain_boost = 0.0
        
        # Penalty for unresolved conflicts
        unresolved_conflicts = [c for c in resolved_conflicts if not c.resolution]
        conflict_penalty = len(unresolved_conflicts) * 0.1
        
        # DJV conflict penalty
        djv_penalty = 0.0
        if (national_analysis.djv_validation and 
            national_analysis.djv_validation.status == DJVStatus.DISAGREES):
            djv_penalty = 0.2
        
        confidence = base_confidence + chain_boost - conflict_penalty - djv_penalty
        
        return max(0.0, min(1.0, confidence))
    
    def _generate_resolution_rationale(
        self, 
        national_analysis: NationalLegalAnalysis,
        resolved_conflicts: List[LegalConflict]
    ) -> str:
        """Generate human-readable resolution rationale"""
        
        rationale_parts = []
        
        # Primary statutory authority
        if national_analysis.primary_statutory_authority:
            rationale_parts.append(
                f"{national_analysis.primary_statutory_authority.title} er primær hjemmel"
            )
        
        # Case law interpretation
        if national_analysis.interpretive_case_law:
            rationale_parts.append(
                f"Fortolket gennem {len(national_analysis.interpretive_case_law)} retspraksis-afgørelse(r)"
            )
        
        # DJV validation
        if national_analysis.djv_validation:
            if national_analysis.djv_validation.status == DJVStatus.AGREES:
                rationale_parts.append("DJV støtter konklusionen")
            elif national_analysis.djv_validation.status == DJVStatus.DISAGREES:
                rationale_parts.append("⚠️ DJV uenighed kræver yderligere undersøgelse")
            else:
                rationale_parts.append("DJV omtaler ikke dette emne direkte")
        
        # Conflicts resolution
        if resolved_conflicts:
            rationale_parts.append(
                f"{len(resolved_conflicts)} juridisk(e) koordination(er) løst"
            )
        
        if not rationale_parts:
            return "Juridisk analyse gennemført efter dansk metode"
        
        return "Dansk juridisk metode: " + " | ".join(rationale_parts)

# Export for use in other modules
__all__ = [
    'CrossSourceReasoningEngine', 
    'CrossSourceAnalysis', 
    'NationalLegalAnalysis',
    'CaseDimensionAnalysis',
    'DJVValidation',
    'SubsumptionChain', 
    'LegalConflict',
    'LegalSourceType',
    'LegalDomain',
    'CaseDimension',
    'DJVStatus'
]