# Pure Semantic Subsumption System - Phase 5A
"""
Phase 5A Enhanced Subsumption - ZERO HARDCODING VERSION

PRINCIP:
🚫 INGEN hardcodede synonymer
🚫 INGEN hardcodede juridiske regler  
🚫 INGEN foruddefinerede begrebsrelationer
🚫 INGEN statiske mønstre

✅ ALT bestemmes dynamisk af LLM
✅ Ren semantisk forståelse
✅ Adaptive query generation
✅ Context-aware fact discovery
✅ Self-learning legal reasoning

APPROACH:
1. LLM analyserer regel og identificerer krav
2. LLM vurderer hvilke fakta der mangler
3. LLM genererer intelligente søgestrategier
4. RAG finder nye fakta med LLM-genererede queries
5. LLM re-evaluerer med nye fakta
6. Itererer indtil tilstrækkelig confidence
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Any, Callable
import logging
import json
from datetime import datetime

try:
    import openai
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    logging.error("OpenAI not available - Pure Semantic Subsumption requires LLM")

# =============================================================================
# PURE SEMANTIC DATA STRUCTURES (No hardcoding)
# =============================================================================

@dataclass
class DynamicRequirement:
    """LLM-discovered legal requirement"""
    concept: str
    description: str
    evidence_needed: str
    confidence: float
    legal_basis: str
    discovered_by: str  # "LLM analysis"

@dataclass
class SemanticGap:
    """LLM-identified gap in legal evidence"""
    missing_concept: str
    gap_description: str
    impact_on_conclusion: str
    confidence_penalty: float
    suggested_search_approach: str

@dataclass
class IntelligentSearchStrategy:
    """LLM-generated search strategy"""
    primary_query: str
    alternative_queries: List[str]
    search_rationale: str
    expected_evidence_type: str
    confidence_boost_potential: float

@dataclass
class PureSemanticResult:
    """Complete pure semantic analysis result"""
    rule_analysis: str
    discovered_requirements: List[DynamicRequirement]
    identified_gaps: List[SemanticGap]
    generated_strategies: List[IntelligentSearchStrategy]
    final_assessment: str
    confidence_score: float
    reasoning_chain: List[str]
    facts_discovered: int
    iterations_performed: int
    analysis_timestamp: datetime = field(default_factory=datetime.now)

class PureSemanticSubsumption:
    """
    PURE SEMANTIC SUBSUMPTION SYSTEM
    
    ZERO HARDCODING PRINCIPLES:
    - No predefined legal concepts
    - No hardcoded synonyms or relationships  
    - No specific rule knowledge
    - No static patterns or templates
    
    EVERYTHING is discovered dynamically by LLM:
    - What does this rule require?
    - What evidence is missing?
    - How should we search for missing facts?
    - How do new facts change the analysis?
    """
    
    def __init__(self, openai_api_key: str, rag_search_function: Callable[[str], List[Dict]]):
        if not OPENAI_AVAILABLE:
            raise ImportError("OpenAI required for Pure Semantic Subsumption")
        
        self.logger = logging.getLogger(__name__)
        self.openai_api_key = openai_api_key
        self.rag_search = rag_search_function
        
        # Set up OpenAI client (modern syntax)
        self.openai_client = OpenAI(api_key=openai_api_key)
        
        # NO hardcoded knowledge bases!
        # Everything discovered dynamically
    
    # =========================================================================
    # MAIN PURE SEMANTIC ANALYSIS
    # =========================================================================
    
    def analyze_pure_semantic(self, 
                            initial_facts: List[Dict[str, Any]], 
                            rule: Dict[str, Any],
                            max_iterations: int = 4) -> PureSemanticResult:
        """
        Pure semantic analysis with zero hardcoding
        
        PROCESS:
        1. LLM analyzes rule to discover requirements (no hardcoding)
        2. LLM identifies gaps by comparing facts to requirements
        3. LLM generates search strategies for missing evidence
        4. RAG searches with LLM-generated queries
        5. LLM re-evaluates with new facts
        6. Repeat until confidence threshold or max iterations
        """
        
        reasoning_chain = []
        all_facts = initial_facts.copy()
        iteration = 0
        
        reasoning_chain.append(f"🚀 Starting pure semantic analysis with {len(initial_facts)} initial facts")
        
        # Initialize tracking variables
        discovered_requirements = []
        identified_gaps = []
        search_strategies = []
        
        while iteration < max_iterations:
            self.logger.info(f"Pure semantic iteration {iteration + 1}")
            reasoning_chain.append(f"\n📊 ITERATION {iteration + 1}")
            
            # Step 1: LLM discovers what this rule requires (no hardcoding)
            discovered_requirements = self._llm_discover_requirements(rule, reasoning_chain)
            
            # Step 2: LLM identifies gaps by comparing facts to requirements
            identified_gaps = self._llm_identify_gaps(all_facts, discovered_requirements, reasoning_chain)
            
            # Step 3: Check if we have sufficient confidence
            current_confidence = self._llm_assess_confidence(all_facts, discovered_requirements, identified_gaps, reasoning_chain)
            
            if current_confidence >= 0.85:
                reasoning_chain.append(f"✅ High confidence achieved: {current_confidence:.2f}")
                break
            
            if not identified_gaps:
                reasoning_chain.append("ℹ️ No actionable gaps identified by LLM")
                break
            
            # Step 4: LLM generates search strategies for gaps
            search_strategies = self._llm_generate_search_strategies(identified_gaps, rule, reasoning_chain)
            
            # Step 5: Execute LLM-generated searches
            new_facts = self._execute_llm_strategies(search_strategies, reasoning_chain)
            
            if new_facts:
                all_facts.extend(new_facts)
                reasoning_chain.append(f"📥 Found {len(new_facts)} additional facts")
            else:
                reasoning_chain.append("🔍 No additional facts found - stopping search")
                break
            
            iteration += 1
        
        # Final LLM assessment
        final_assessment = self._llm_final_assessment(all_facts, rule, discovered_requirements, reasoning_chain)
        final_confidence = self._llm_assess_confidence(all_facts, discovered_requirements, identified_gaps, reasoning_chain)
        
        reasoning_chain.append(f"\n🎯 FINAL ASSESSMENT: {final_assessment}")
        reasoning_chain.append(f"📊 FINAL CONFIDENCE: {final_confidence:.2f}")
        
        return PureSemanticResult(
            rule_analysis=self._llm_analyze_rule(rule),
            discovered_requirements=discovered_requirements,
            identified_gaps=identified_gaps,
            generated_strategies=search_strategies,
            final_assessment=final_assessment,
            confidence_score=final_confidence,
            reasoning_chain=reasoning_chain,
            facts_discovered=len(all_facts) - len(initial_facts),
            iterations_performed=iteration
        )
    
    # =========================================================================
    # LLM-BASED REQUIREMENT DISCOVERY (No hardcoding)
    # =========================================================================
    
    def _llm_discover_requirements(self, rule: Dict, reasoning_chain: List[str]) -> List[DynamicRequirement]:
        """LLM discovers what this specific rule requires - no hardcoding"""
        
        rule_text = rule.get('text', rule.get('rule_text', ''))
        paragraph = rule.get('paragraph', '')
        source = rule.get('source', rule.get('law_source', ''))
        
        prompt = f"""
Du er en juridisk ekspert der analyserer danske skatteregler.

Analyser denne regel og identificer PRÆCIST hvad den kræver for at være opfyldt:

Kilde: {source}
Paragraf: {paragraph}
Regel: {rule_text}

For hver betingelse/krav som reglen stiller, specificer:
1. Hvad er det konkrete krav?
2. Hvilken type bevis/dokumentation er nødvendig?
3. Hvor vigtig er denne betingelse? (0.0-1.0)
4. Hvad er den juridiske begrundelse?

Svar i JSON format:
{{
    "requirements": [
        {{
            "concept": "konkret krav (f.eks. 'dansk skattepligt')",
            "description": "detaljeret beskrivelse af kravet",
            "evidence_needed": "præcis type af bevis der kræves",
            "confidence": 0.95,
            "legal_basis": "juridisk begrundelse for dette krav"
        }}
    ]
}}

Vær MEGET specifik og præcis. Identificer også implicitte krav som ikke er eksplicit nævnt.
"""
        
        try:
            response = self.openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1
            )
            
            result = json.loads(response.choices[0].message.content)
            requirements = []
            
            for req in result.get('requirements', []):
                requirement = DynamicRequirement(
                    concept=req['concept'],
                    description=req['description'],
                    evidence_needed=req['evidence_needed'],
                    confidence=req['confidence'],
                    legal_basis=req['legal_basis'],
                    discovered_by="LLM Analysis"
                )
                requirements.append(requirement)
            
            reasoning_chain.append(f"🧠 LLM discovered {len(requirements)} requirements:")
            for req in requirements:
                reasoning_chain.append(f"  - {req.concept}: {req.description}")
            
            return requirements
            
        except Exception as e:
            self.logger.error(f"LLM requirement discovery failed: {e}")
            reasoning_chain.append(f"❌ LLM requirement discovery failed: {e}")
            return []
    
    # =========================================================================
    # LLM-BASED GAP IDENTIFICATION (No hardcoding)
    # =========================================================================
    
    def _llm_identify_gaps(self, facts: List[Dict], requirements: List[DynamicRequirement], reasoning_chain: List[str]) -> List[SemanticGap]:
        """LLM identifies gaps by comparing facts to requirements"""
        
        facts_summary = self._create_facts_summary(facts)
        requirements_summary = "\n".join([f"- {req.concept}: {req.description}" for req in requirements])
        
        prompt = f"""
Du er en juridisk ekspert der vurderer om tilgængelige fakta opfylder juridiske krav.

KRAV DER SKAL OPFYLDES:
{requirements_summary}

TILGÆNGELIGE FAKTA:
{facts_summary}

Analyser om fakta er tilstrækkelige til at opfylde hvert krav. For hvert krav der IKKE er tilstrækkeligt dækket, identificer:

1. Hvad mangler præcist?
2. Hvordan påvirker dette den juridiske konklusion?
3. Hvor meget svækker denne mangel confidence? (0.0-1.0)
4. Hvilken søgestrategi kunne finde den manglende information?

Svar i JSON format:
{{
    "gaps": [
        {{
            "missing_concept": "hvad der mangler",
            "gap_description": "detaljeret beskrivelse af manglen",
            "impact_on_conclusion": "hvordan dette påvirker den juridiske vurdering",
            "confidence_penalty": 0.3,
            "suggested_search_approach": "hvordan man kunne søge efter denne information"
        }}
    ]
}}

Vær meget kritisk - kun accepter krav som fuldt opfyldt hvis der er klar og utvetydig dokumentation.
"""
        
        try:
            response = self.openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1
            )
            
            result = json.loads(response.choices[0].message.content)
            gaps = []
            
            for gap_data in result.get('gaps', []):
                gap = SemanticGap(
                    missing_concept=gap_data['missing_concept'],
                    gap_description=gap_data['gap_description'],
                    impact_on_conclusion=gap_data['impact_on_conclusion'],
                    confidence_penalty=gap_data['confidence_penalty'],
                    suggested_search_approach=gap_data['suggested_search_approach']
                )
                gaps.append(gap)
            
            reasoning_chain.append(f"🔍 LLM identified {len(gaps)} gaps:")
            for gap in gaps:
                reasoning_chain.append(f"  - Missing: {gap.missing_concept}")
                reasoning_chain.append(f"    Impact: {gap.impact_on_conclusion}")
            
            return gaps
            
        except Exception as e:
            self.logger.error(f"LLM gap identification failed: {e}")
            reasoning_chain.append(f"❌ LLM gap identification failed: {e}")
            return []
    
    # =========================================================================
    # LLM-BASED SEARCH STRATEGY GENERATION (No hardcoding)
    # =========================================================================
    
    def _llm_generate_search_strategies(self, gaps: List[SemanticGap], rule: Dict, reasoning_chain: List[str]) -> List[IntelligentSearchStrategy]:
        """LLM generates intelligent search strategies for each gap"""
        
        strategies = []
        
        for gap in gaps:
            rule_context = f"{rule.get('source', '')} {rule.get('paragraph', '')}"
            
            prompt = f"""
Du er en ekspert i juridisk forskning og informationssøgning.

MANGLENDE INFORMATION: {gap.missing_concept}
BESKRIVELSE: {gap.gap_description}
JURIDISK KONTEKST: {rule_context}

Generer intelligente søgestrategier for at finde denne manglende information. 

Overvej:
- Hvilke konkrete spørgsmål ville afdække denne information?
- Hvilke alternative formuleringer kunne dokumentere det samme?
- Hvilke relaterede oplysninger kunne indirekte bevise det?

Svar i JSON format:
{{
    "primary_query": "hovedspørgsmål der direkte søger efter informationen",
    "alternative_queries": [
        "alternativ formulering 1",
        "alternativ formulering 2", 
        "indirekte tilgang"
    ],
    "search_rationale": "begrundelse for denne søgestrategi",
    "expected_evidence_type": "type af bevis vi forventer at finde",
    "confidence_boost_potential": 0.4
}}

Lav konkrete, actionable søgninger der kan udføres i et juridisk dokument-database.
"""
            
            try:
                response = self.openai_client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.2
                )
                
                result = json.loads(response.choices[0].message.content)
                
                strategy = IntelligentSearchStrategy(
                    primary_query=result['primary_query'],
                    alternative_queries=result['alternative_queries'],
                    search_rationale=result['search_rationale'],
                    expected_evidence_type=result['expected_evidence_type'],
                    confidence_boost_potential=result['confidence_boost_potential']
                )
                strategies.append(strategy)
                
                reasoning_chain.append(f"🎯 Generated search strategy for '{gap.missing_concept}':")
                reasoning_chain.append(f"  Primary: {strategy.primary_query}")
                reasoning_chain.append(f"  Alternatives: {len(strategy.alternative_queries)} queries")
                
            except Exception as e:
                self.logger.error(f"LLM search strategy generation failed for {gap.missing_concept}: {e}")
                reasoning_chain.append(f"❌ Search strategy generation failed for {gap.missing_concept}")
        
        return strategies
    
    # =========================================================================
    # RAG INTEGRATION WITH LLM STRATEGIES
    # =========================================================================
    
    def _execute_llm_strategies(self, strategies: List[IntelligentSearchStrategy], reasoning_chain: List[str]) -> List[Dict[str, Any]]:
        """Execute LLM-generated search strategies using RAG"""
        
        if not self.rag_search:
            reasoning_chain.append("⚠️ No RAG search function available")
            return []
        
        new_facts = []
        
        for strategy in strategies:
            try:
                # Execute primary query
                primary_results = self.rag_search(strategy.primary_query)
                reasoning_chain.append(f"🔍 Primary query '{strategy.primary_query}' found {len(primary_results)} results")
                
                # Execute alternative queries
                for alt_query in strategy.alternative_queries:
                    alt_results = self.rag_search(alt_query)
                    primary_results.extend(alt_results)
                    reasoning_chain.append(f"🔍 Alternative query '{alt_query}' found {len(alt_results)} results")
                
                # Convert results to facts
                for result in primary_results:
                    fact = {
                        'text': result.get('text', result.get('content', '')),
                        'source_document': result.get('source', 'RAG Search'),
                        'confidence': result.get('confidence', 0.7),
                        'fact_type': strategy.expected_evidence_type,
                        'discovered_by': f"LLM Strategy: {strategy.primary_query}",
                        'search_rationale': strategy.search_rationale,
                        'metadata': result.get('metadata', {})
                    }
                    
                    # Only add non-empty, meaningful facts
                    if len(fact['text'].strip()) > 20:
                        new_facts.append(fact)
                
            except Exception as e:
                self.logger.error(f"Strategy execution failed: {e}")
                reasoning_chain.append(f"❌ Strategy execution failed: {e}")
        
        # Remove duplicates
        new_facts = self._remove_duplicate_facts(new_facts)
        
        return new_facts
    
    # =========================================================================
    # LLM-BASED CONFIDENCE ASSESSMENT (No hardcoding)
    # =========================================================================
    
    def _llm_assess_confidence(self, facts: List[Dict], requirements: List[DynamicRequirement], gaps: List[SemanticGap], reasoning_chain: List[str]) -> float:
        """LLM assesses overall confidence in legal conclusion"""
        
        facts_summary = self._create_facts_summary(facts)
        requirements_summary = "\n".join([f"- {req.concept}: {req.description} (importance: {req.confidence})" for req in requirements])
        gaps_summary = "\n".join([f"- {gap.missing_concept}: {gap.gap_description}" for gap in gaps])
        
        prompt = f"""
Du er en juridisk ekspert der vurderer styrken af juridiske argumenter.

JURIDISKE KRAV:
{requirements_summary}

TILGÆNGELIGE FAKTA:
{facts_summary}

IDENTIFICEREDE MANGLER:
{gaps_summary}

Vurder hvor confident du er i at kunne nå til en juridisk konklusion baseret på de tilgængelige fakta.

Overvej:
- Hvor godt dækker fakta de juridiske krav?
- Hvor kritiske er de manglende elementer?
- Kan man træffe en forsvarlig juridisk afgørelse?

Svar med et tal mellem 0.0 og 1.0 hvor:
- 1.0 = Alle krav fuldt dokumenteret, sikker konklusion
- 0.8 = Stærk dokumentation, mindre gaps
- 0.6 = Rimelig dokumentation, nogle vigtige gaps  
- 0.4 = Svag dokumentation, betydelige gaps
- 0.2 = Meget svag dokumentation
- 0.0 = Ingen brugbar dokumentation

Svar kun med tallet (f.eks. 0.75)
"""
        
        try:
            response = self.openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1
            )
            
            confidence_str = response.choices[0].message.content.strip()
            confidence = float(confidence_str)
            
            reasoning_chain.append(f"📊 LLM confidence assessment: {confidence:.2f}")
            
            return confidence
            
        except Exception as e:
            self.logger.error(f"LLM confidence assessment failed: {e}")
            reasoning_chain.append(f"❌ LLM confidence assessment failed, using fallback")
            
            # Fallback calculation
            covered_requirements = len(requirements) - len(gaps)
            fallback_confidence = covered_requirements / max(len(requirements), 1) if requirements else 0.0
            return fallback_confidence
    
    # =========================================================================
    # LLM-BASED FINAL ASSESSMENT (No hardcoding)
    # =========================================================================
    
    def _llm_final_assessment(self, facts: List[Dict], rule: Dict, requirements: List[DynamicRequirement], reasoning_chain: List[str]) -> str:
        """LLM provides final legal assessment"""
        
        facts_summary = self._create_facts_summary(facts)
        requirements_summary = "\n".join([f"- {req.concept}: {req.description}" for req in requirements])
        rule_ref = f"{rule.get('source', '')} {rule.get('paragraph', '')}"
        
        prompt = f"""
Du er en juridisk ekspert der konkluderer på juridiske spørgsmål.

REGEL: {rule_ref}
REGEL TEKST: {rule.get('text', '')}

KRAV FOR OPFYLDELSE:
{requirements_summary}

FAKTUELLE OPLYSNINGER:
{facts_summary}

Baseret på de tilgængelige fakta, hvad er din juridiske konklusion?

Svar med:
1. Om reglen er opfyldt (JA/NEJ/DELVIST)
2. Kort begrundelse (1-2 sætninger)
3. Eventuelle vigtige forbehold

Format: "[JA/NEJ/DELVIST] - [Begrundelse]. [Eventuelle forbehold]"

Eksempel: "DELVIST - Dansk skattepligt er dokumenteret, men mangler klar dokumentation for udenlandsk arbejdsudførelse. Anbefaler yderligere undersøgelse af arbejdssted."
"""
        
        try:
            response = self.openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1
            )
            
            assessment = response.choices[0].message.content.strip()
            reasoning_chain.append(f"⚖️ LLM final assessment: {assessment}")
            
            return assessment
            
        except Exception as e:
            self.logger.error(f"LLM final assessment failed: {e}")
            reasoning_chain.append(f"❌ LLM final assessment failed")
            return "UKLAR - Teknisk fejl i vurdering"
    
    # =========================================================================
    # UTILITY METHODS (No hardcoding)
    # =========================================================================
    
    def _llm_analyze_rule(self, rule: Dict) -> str:
        """LLM provides general analysis of the rule"""
        rule_text = rule.get('text', '')
        paragraph = rule.get('paragraph', '')
        
        prompt = f"""
Giv en kort, præcis analyse af denne juridiske regel:

Paragraf: {paragraph}
Regel: {rule_text}

Beskriv kort hvad reglen handler om og hvornår den anvendes.
Maksimalt 2-3 sætninger.
"""
        
        try:
            response = self.openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            self.logger.error(f"LLM rule analysis failed: {e}")
            return f"Rule analysis failed: {rule.get('paragraph', 'Unknown')}"
    
    def _create_facts_summary(self, facts: List[Dict]) -> str:
        """Create human-readable summary of facts"""
        if not facts:
            return "Ingen fakta tilgængelige"
        
        summary_parts = []
        for i, fact in enumerate(facts[:10], 1):  # Limit to 10 facts
            text = fact.get('text', fact.get('content', ''))
            source = fact.get('source_document', 'Unknown')
            summary_parts.append(f"{i}. {text[:150]}... (Kilde: {source})")
        
        if len(facts) > 10:
            summary_parts.append(f"... og {len(facts) - 10} flere fakta")
        
        return "\n".join(summary_parts)
    
    def _remove_duplicate_facts(self, facts: List[Dict]) -> List[Dict]:
        """Remove duplicate facts based on text content"""
        seen_texts = set()
        unique_facts = []
        
        for fact in facts:
            text = fact.get('text', fact.get('content', ''))
            text_key = text[:100].lower().strip()
            
            if text_key not in seen_texts and len(text.strip()) > 20:
                seen_texts.add(text_key)
                unique_facts.append(fact)
        
        return unique_facts

# =============================================================================
# PURE INTERFACE (No hardcoding)
# =============================================================================

def create_pure_semantic_system(openai_api_key: str, rag_search_function: Callable[[str], List[Dict]]) -> PureSemanticSubsumption:
    """
    Create pure semantic subsumption system with ZERO hardcoding
    
    Args:
        openai_api_key: OpenAI API key for LLM analysis
        rag_search_function: Function that searches document database
                           Takes: query string
                           Returns: List of dicts with 'text'/'content' and optional metadata
    
    Returns:
        Pure semantic system that discovers everything dynamically
    """
    return PureSemanticSubsumption(openai_api_key, rag_search_function)

# =============================================================================
# USAGE EXAMPLE - ZERO HARDCODING
# =============================================================================

"""
# ZERO HARDCODING USAGE:

# Your RAG search function (no changes needed)
def my_rag_search(query: str) -> List[Dict]:
    # Your existing RAG implementation
    return search_results

# Create pure system (no hardcoded legal knowledge)
pure_system = create_pure_semantic_system(
    openai_api_key="your_key",
    rag_search_function=my_rag_search
)

# Analyze any rule (system learns what it requires dynamically)
result = pure_system.analyze_pure_semantic(initial_facts, rule)

# WHAT HAPPENS (NO HARDCODING):
# 1. LLM: "This rule requires X, Y, Z" (discovered dynamically)
# 2. LLM: "Available facts don't cover Y sufficiently" 
# 3. LLM: "To find Y, search for: [intelligent queries]"
# 4. RAG searches with LLM-generated queries
# 5. LLM: "New facts change assessment to confident/still gaps"
# 6. LLM: "Final conclusion: Rule APPLIES/DOESN'T APPLY because..."

# BENEFITS:
# ✅ NO hardcoded legal knowledge
# ✅ Works with ANY legal rule
# ✅ Adapts to new legal domains automatically
# ✅ Generates intelligent search strategies dynamically
# ✅ Self-learning and self-improving
# ✅ Complete transparency in reasoning

print(result.final_assessment)
print(f"Confidence: {result.confidence_score:.2f}")
print(f"Facts discovered: {result.facts_discovered}")
print("\nReasoning chain:")
for step in result.reasoning_chain:
    print(step)
""" 