#!/usr/bin/env python3
"""
INTERACTIVE CLARIFICATION MODULE
================================================================================
Håndterer opklarende spørgsmål når RAG'en mangler informationer til at besvare
spørgsmål korrekt. Integreres med juridisk_rag_langchain.py systemet.

Funktioner:
- Gap detection (identificer manglende informationer)
- Question generation (generer relevante opklarende spørgsmål)
- Dialog management (håndter bruger-RAG dialog)
- Context persistence (gem kontekst gennem sessioner)
"""

from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
import json
import time
from enum import Enum
from langchain_openai import ChatOpenAI
from langchain.schema.messages import HumanMessage, SystemMessage
from langchain.prompts import PromptTemplate

class InformationGapType(Enum):
    """Typer af informationshuller"""
    LEGAL_FACTS = "legal_facts"           # Manglende juridiske fakta (INTERN brug - undgå brugerspørgsmål)
    PERSONAL_SITUATION = "personal_situation"  # Personlige forhold  
    TEMPORAL_CONTEXT = "temporal_context" # Tidsmæssig kontekst
    FINANCIAL_DETAILS = "financial_details"  # Økonomiske detaljer
    PROCEDURAL_CONTEXT = "procedural_context"  # Proceduremæssig kontekst
    COMPARATIVE_ELEMENTS = "comparative_elements"  # Sammenlignende elementer
    LEGAL_UNCERTAINTY = "legal_uncertainty"  # Usikkerhed om lovvalg/juridisk korrekthed (INTERN brug)

@dataclass
class InformationGap:
    """Repræsenterer et informationshul"""
    gap_type: InformationGapType
    description: str
    priority: int  # 1-5, hvor 5 er kritisk
    clarifying_question: str
    legal_relevance: str
    example_answers: List[str]

@dataclass
class ClarificationSession:
    """Session til håndtering af opklarende dialog"""
    session_id: str
    original_question: str
    identified_gaps: List[InformationGap]
    user_responses: Dict[str, str]  # gap_id -> user_response
    enhanced_context: str
    creation_time: float
    last_update: float

class InteractiveClarificationEngine:
    """
    Håndterer opklarende spørgsmål i RAG systemet
    """
    
    def __init__(self, llm_model: str = "claude-sonnet-4-20250514", verbose: bool = True):
        """
        Initialize clarification engine
        
        Args:
            llm_model: LLM model til question generation (default: Claude Sonnet 4)
            verbose: Enable verbose output
        """
        self.llm_model = llm_model
        self.verbose = verbose
        
        # Initialize LLM for question generation - Use Claude for analysis
        if llm_model.startswith("claude"):
            try:
                from langchain_anthropic import ChatAnthropic
                self.llm = ChatAnthropic(
                    model=llm_model,
                    temperature=0.1,
                    max_tokens=1000
                )
                if self.verbose:
                    print(f"✅ Using Claude {llm_model} for Interactive Clarification")
            except ImportError:
                if self.verbose:
                    print("⚠️ langchain_anthropic not available, falling back to OpenAI")
                self.llm = ChatOpenAI(
                    model="gpt-4o-2024-08-06",
                    temperature=0.1,
                    max_tokens=1000
                )
        else:
            self.llm = ChatOpenAI(
                model=llm_model,
                temperature=0.1,
                max_tokens=1000
            )
        
        # Active sessions
        self.active_sessions: Dict[str, ClarificationSession] = {}
        
        # Setup prompts
        self._setup_prompts()
        
        if self.verbose:
            print("✅ Interactive Clarification Engine initialized")
    
    def _setup_prompts(self):
        """Setup prompts for gap detection and question generation"""
        
        # Gap Detection Prompt
        self.gap_detection_prompt = PromptTemplate.from_template("""
Du er en ekspert i dansk skatteret og juridisk analyse.

Analyser det følgende RAG-resultat og identificer kritiske informationshuller der forhindrer et præcist juridisk svar.

ORIGINAL SPØRGSMÅL: {original_question}

RAG DOKUMENTER FUNDET:
{rag_documents}

FORELØBIGT RAG SVAR:
{preliminary_answer}

OPGAVE:
Identificer specifikke informationer der mangler for at give et fuldstændigt og juridisk korrekt svar.

**KRITISK: VERIFICER JURIDISK KORREKTHED**
- Vurder om de anvendte lovbestemmelser er korrekte for situationen
- Identificer hvis der kan være tvivl om hvilket regelsæt der gælder
- Flag hvis vigtige juridiske elementer mangler til at afgøre lovvalg
- Overvej om andre bestemmelser kunne være mere relevante

KATEGORIER AF INFORMATIONSHULLER:
1. LEGAL_FACTS: Juridiske fakta eller lovbestemmelser
2. PERSONAL_SITUATION: Personlige/virksomhedsforhold 
3. TEMPORAL_CONTEXT: Tidspunkter, perioder, frister
4. FINANCIAL_DETAILS: Beløb, værdier, økonomiske forhold
5. PROCEDURAL_CONTEXT: Procedurer, ansøgninger, godkendelser
6. COMPARATIVE_ELEMENTS: Sammenligningsgrundlag, alternativer

**SÆRLIGT VIGTIGT - IDENTIFICER POTENTIELLE JURIDISKE FEJL:**
- Er den anvendte lovbestemmelse korrekt for den beskrevne situation?
- Kan andre regelsæt være mere relevante?
- Er der tvivl om lovvalg eller afgrænsning mellem forskellige regler?
- Mangler væsentlige oplysninger til at vurdere hvilket regelsæt der gælder?

RETURNER I JSON FORMAT:
{{
    "has_critical_gaps": true|false,
    "gap_severity": "low"|"medium"|"high",
    "identified_gaps": [
        {{
            "gap_type": "LEGAL_FACTS|PERSONAL_SITUATION|...",
            "description": "Præcis beskrivelse af hvad der mangler",
            "priority": 1-5,
            "legal_relevance": "Hvorfor denne information er juridisk relevant",
            "confidence": 0.0-1.0
        }}
    ],
    "can_provide_partial_answer": true|false,
    "reasoning": "Samlet vurdering af informationsstatus"
}}
""")

        # Question Generation Prompt  
        self.question_generation_prompt = PromptTemplate.from_template("""
Du er ekspert i dansk skatteret og bruger-dialog.

Baseret på identificerede informationshuller, generer præcise og brugervenlige opklarende spørgsmål.

ORIGINAL SPØRGSMÅL: {original_question}

IDENTIFICEREDE HULLER:
{information_gaps}

KRAV TIL SPØRGSMÅL:
1. **FAKTUELLE SPØRGSMÅL KUN** - spørg ALDRIG om lovbestemmelser, paragraffer eller juridiske definitioner
2. **BRUGERENS SITUATION** - fokus på personlige, økonomiske og faktuelle forhold
3. Konkrete og handlingsrettede
4. Forståelige for ikke-jurister
5. Med eksempler hvor relevant
6. Prioriteret efter vigtighed
7. **UNDGÅ OVERLAP** - hvert spørgsmål skal være distinkt og ikke-redundant
8. **KOMBINER RELATEREDE ELEMENTER** - hvis flere gaps handler om samme emne, kombiner dem i ét omfattende spørgsmål

**VIGTIGT - SPØRG IKKE OM:**
- Hvilke lovbestemmelser der gælder
- Juridiske definitioner eller begreber  
- Fortolkning af paragraffer
- Juridiske vurderinger

**SPØRG I STEDET OM:**
- Konkrete beløb, datoer, perioder
- Faktiske handlinger og situationer
- Personlige eller virksomhedsforhold
- Objektive omstændigheder

**EKSEMPLER PÅ GODE SPØRGSMÅL:**
✅ "Hvor længe havde du planlagt at udleje boligen?"
✅ "Hvad var den faktiske udlejningsperiode (fra-til dato)?"
✅ "Hvor store var dine månedlige udgifter til boligen?"
✅ "Havde du bopæl andre steder i samme periode?"
✅ "Hvad var formålet med udlejningen?"

**EKSEMPLER PÅ DÅRLIGE SPØRGSMÅL:**
❌ "Hvilke bestemmelser i Ligningsloven gælder?"
❌ "Kender du forskellen mellem LL § 15A og LL § 16A?"
❌ "Hvordan defineres 'maskeret udbytte' juridisk?"
❌ "Hvilke skattelove er relevante for din situation?"

RETURNER I JSON FORMAT:
{{
    "clarifying_questions": [
        {{
            "question_id": "gap_1",
            "question_text": "Konkret spørgsmål til brugeren",
            "gap_type": "LEGAL_FACTS|PERSONAL_SITUATION|...",
            "priority": 1-5,
            "example_answers": ["Eksempel 1", "Eksempel 2"],
            "legal_context": "Hvorfor dette spørgsmål er juridisk relevant",
            "user_guidance": "Vejledning til hvordan brugeren skal svare"
        }}
    ],
    "question_strategy": "multiple_choice|open_ended|hybrid",
    "estimated_completion_time": "2-5 minutter",
    "legal_areas_clarified": ["Ligningsloven § X", "Procedureregler"]
}}
""")

        # Context Enhancement Prompt
        self.context_enhancement_prompt = PromptTemplate.from_template("""
Du er ekspert i dansk skatteret.

Integrer brugerens svar på opklarende spørgsmål i den juridiske kontekst for at skabe en forbedret søgestrategi.

ORIGINAL SPØRGSMÅL: {original_question}

BRUGERENS SVAR:
{user_responses}

OPGAVE:
Skap en forbedret kontekst og søgestrategi baseret på de nye informationer.

RETURNER I JSON FORMAT:
{{
    "enhanced_context": "Udvidet juridisk kontekst inkl. brugerens oplysninger",
    "refined_search_queries": ["Forbedret søgeforespørgsel 1", "..."],
    "legal_focus_areas": ["Specifikke lovområder der nu er relevante"],
    "confidence_boost": 0.0-1.0,
    "additional_considerations": "Nye juridiske aspekter at undersøge"
}}
""")
    
    def detect_information_gaps(self, 
                               original_question: str,
                               rag_documents: List[Dict],
                               preliminary_answer: str) -> Tuple[bool, List[InformationGap]]:
        """
        Detect critical information gaps in RAG results
        
        Args:
            original_question: User's original question
            rag_documents: Retrieved documents from RAG
            preliminary_answer: Initial RAG answer
            
        Returns:
            (has_gaps, list_of_gaps)
        """
        if self.verbose:
            print("🔍 Detecting information gaps...")
        
        # Format documents for prompt
        docs_text = self._format_documents_for_gap_detection(rag_documents)
        
        try:
            # Call LLM for gap detection
            prompt = self.gap_detection_prompt.format(
                original_question=original_question,
                rag_documents=docs_text,
                preliminary_answer=preliminary_answer
            )
            
            messages = [HumanMessage(content=prompt)]
            response = self.llm.invoke(messages)
            
            # Parse response
            gap_analysis = self._parse_gap_detection_response(response.content)
            
            if not gap_analysis.get('has_critical_gaps', False):
                if self.verbose:
                    print("✅ No critical information gaps detected")
                return False, []
            
            # Convert to InformationGap objects
            gaps = []
            for gap_data in gap_analysis.get('identified_gaps', []):
                # Map from prompt format to enum values
                gap_type_str = gap_data['gap_type'].lower().replace('_', '_')
                if gap_type_str == "personal_situation":
                    gap_type_str = "personal_situation"
                elif gap_type_str == "legal_facts":
                    gap_type_str = "legal_facts"
                elif gap_type_str == "temporal_context":
                    gap_type_str = "temporal_context"
                elif gap_type_str == "financial_details":
                    gap_type_str = "financial_details"
                elif gap_type_str == "procedural_context":
                    gap_type_str = "procedural_context"
                elif gap_type_str == "comparative_elements":
                    gap_type_str = "comparative_elements"
                
                try:
                    gap = InformationGap(
                        gap_type=InformationGapType(gap_type_str),
                        description=gap_data['description'],
                        priority=gap_data['priority'],
                        clarifying_question="",  # Will be generated later
                        legal_relevance=gap_data['legal_relevance'],
                        example_answers=[]
                    )
                    gaps.append(gap)
                except ValueError as e:
                    if self.verbose:
                        print(f"⚠️ Invalid gap type: {gap_data['gap_type']} -> {gap_type_str}")
                    continue
            
            if self.verbose:
                print(f"⚠️ Detected {len(gaps)} critical information gaps")
                print(f"   Severity: {gap_analysis.get('gap_severity', 'unknown')}")
            
            return True, gaps
            
        except Exception as e:
            if self.verbose:
                print(f"⚠️ Gap detection failed: {e}")
            return False, []
    
    def generate_clarifying_questions(self, 
                                    original_question: str,
                                    information_gaps: List[InformationGap]) -> List[InformationGap]:
        """
        Generate clarifying questions for identified gaps
        
        Args:
            original_question: User's original question
            information_gaps: List of identified gaps
            
        Returns:
            Updated gaps with clarifying questions
        """
        if self.verbose:
            print(f"❓ Generating clarifying questions for {len(information_gaps)} gaps...")
        
        # Filter out pure legal gaps and convert them to factual questions
        user_focused_gaps = self._filter_and_convert_gaps(information_gaps)
        
        if not user_focused_gaps:
            if self.verbose:
                print("⚠️ No user-answerable gaps after filtering")
            return information_gaps
        
        try:
            # Format gaps for prompt
            gaps_text = self._format_gaps_for_question_generation(user_focused_gaps)
            
            prompt = self.question_generation_prompt.format(
                original_question=original_question,
                information_gaps=gaps_text
            )
            
            messages = [HumanMessage(content=prompt)]
            response = self.llm.invoke(messages)
            
            # Parse response
            question_data = self._parse_question_generation_response(response.content)
            
            # Update gaps with generated questions
            questions = question_data.get('clarifying_questions', [])
            for i, gap in enumerate(user_focused_gaps):
                if i < len(questions):
                    q = questions[i]
                    gap.clarifying_question = q['question_text']
                    gap.example_answers = q.get('example_answers', [])
            
            if self.verbose:
                print(f"✅ Generated {len(questions)} user-focused clarifying questions")
            
            return user_focused_gaps
            
        except Exception as e:
            if self.verbose:
                print(f"⚠️ Question generation failed: {e}")
            return information_gaps
    
    def _filter_and_convert_gaps(self, gaps: List[InformationGap]) -> List[InformationGap]:
        """
        Filter out pure legal gaps and convert others to user-answerable questions
        
        Args:
            gaps: Original information gaps
            
        Returns:
            Filtered gaps focused on user facts
        """
        user_focused_gaps = []
        
        for gap in gaps:
            if gap.gap_type == InformationGapType.LEGAL_FACTS:
                # Convert legal gap to factual question about user's situation
                if any(keyword in gap.description.lower() for keyword in 
                      ["bestemmelser", "lovgivning", "paragraf", "regler", "fortolkning"]):
                    # Skip pure legal questions - RAG should handle this internally
                    if self.verbose:
                        print(f"   ⚠️ Filtering out pure legal gap: {gap.description[:50]}...")
                    continue
                else:
                    # Keep if it's about factual application
                    user_focused_gaps.append(gap)
                    
            elif gap.gap_type == InformationGapType.LEGAL_UNCERTAINTY:
                # Convert to factual question about circumstances that affect legal choice
                factual_gap = InformationGap(
                    gap_type=InformationGapType.PERSONAL_SITUATION,
                    description=f"Faktuelle omstændigheder der påvirker juridisk vurdering: {gap.description}",
                    priority=gap.priority,
                    clarifying_question="",
                    legal_relevance=gap.legal_relevance,
                    example_answers=[]
                )
                user_focused_gaps.append(factual_gap)
                if self.verbose:
                    print(f"   🔄 Converted legal uncertainty to factual gap")
                
            else:
                # Keep all non-legal gaps (personal, financial, temporal, etc.)
                user_focused_gaps.append(gap)
        
        if self.verbose:
            print(f"   ✅ Filtered {len(gaps)} gaps to {len(user_focused_gaps)} user-focused gaps")
        
        return user_focused_gaps
    
    def create_clarification_session(self, 
                                   original_question: str,
                                   information_gaps: List[InformationGap]) -> str:
        """
        Create a new clarification session
        
        Args:
            original_question: User's original question
            information_gaps: Gaps requiring clarification
            
        Returns:
            Session ID
        """
        session_id = f"clarify_{int(time.time())}_{hash(original_question) % 10000}"
        
        session = ClarificationSession(
            session_id=session_id,
            original_question=original_question,
            identified_gaps=information_gaps,
            user_responses={},
            enhanced_context="",
            creation_time=time.time(),
            last_update=time.time()
        )
        
        self.active_sessions[session_id] = session
        
        if self.verbose:
            print(f"📋 Created clarification session: {session_id}")
        
        return session_id
    
    def collect_user_response(self, 
                             session_id: str, 
                             gap_index: int, 
                             user_response: str) -> bool:
        """
        Collect user response to a clarifying question
        
        Args:
            session_id: Active session ID
            gap_index: Index of the gap being answered
            user_response: User's response
            
        Returns:
            Success status
        """
        if session_id not in self.active_sessions:
            if self.verbose:
                print(f"⚠️ Session {session_id} not found")
            return False
        
        session = self.active_sessions[session_id]
        
        if gap_index >= len(session.identified_gaps):
            if self.verbose:
                print(f"⚠️ Invalid gap index: {gap_index}")
            return False
        
        gap_id = f"gap_{gap_index}"
        session.user_responses[gap_id] = user_response
        session.last_update = time.time()
        
        if self.verbose:
            print(f"✅ Collected response for gap {gap_index}")
        
        return True
    
    def enhance_context_with_responses(self, session_id: str) -> Optional[str]:
        """
        Enhance search context with user responses
        
        Args:
            session_id: Active session ID
            
        Returns:
            Enhanced context string or None if failed
        """
        if session_id not in self.active_sessions:
            return None
        
        session = self.active_sessions[session_id]
        
        if not session.user_responses:
            return None
        
        try:
            # Format user responses
            responses_text = self._format_user_responses(session)
            
            prompt = self.context_enhancement_prompt.format(
                original_question=session.original_question,
                user_responses=responses_text
            )
            
            messages = [HumanMessage(content=prompt)]
            response = self.llm.invoke(messages)
            
            # Parse enhanced context
            context_data = self._parse_context_enhancement_response(response.content)
            
            enhanced_context = context_data.get('enhanced_context', '')
            session.enhanced_context = enhanced_context
            
            if self.verbose:
                print("✅ Enhanced context with user responses")
            
            return enhanced_context
            
        except Exception as e:
            if self.verbose:
                print(f"⚠️ Context enhancement failed: {e}")
            return None
    
    def get_session_status(self, session_id: str) -> Optional[Dict]:
        """Get status of clarification session"""
        if session_id not in self.active_sessions:
            return None
        
        session = self.active_sessions[session_id]
        
        total_gaps = len(session.identified_gaps)
        answered_gaps = len(session.user_responses)
        
        return {
            "session_id": session_id,
            "original_question": session.original_question,
            "total_gaps": total_gaps,
            "answered_gaps": answered_gaps,
            "completion_rate": answered_gaps / total_gaps if total_gaps > 0 else 0.0,
            "remaining_questions": total_gaps - answered_gaps,
            "enhanced_context_ready": bool(session.enhanced_context),
            "creation_time": session.creation_time,
            "last_update": session.last_update
        }
    
    def cleanup_old_sessions(self, max_age_hours: int = 24):
        """Clean up old clarification sessions"""
        current_time = time.time()
        max_age_seconds = max_age_hours * 3600
        
        old_sessions = []
        for session_id, session in self.active_sessions.items():
            if (current_time - session.creation_time) > max_age_seconds:
                old_sessions.append(session_id)
        
        for session_id in old_sessions:
            del self.active_sessions[session_id]
        
        if self.verbose and old_sessions:
            print(f"🧹 Cleaned up {len(old_sessions)} old clarification sessions")
    
    # Helper methods
    def _format_documents_for_gap_detection(self, documents: List[Dict]) -> str:
        """Format RAG documents for gap detection prompt"""
        if not documents:
            return "Ingen dokumenter fundet."
        
        formatted = []
        for i, doc in enumerate(documents[:5], 1):  # Max 5 docs
            if isinstance(doc, dict):
                title = doc.get('title', 'Ukendt titel')
                content = doc.get('text', doc.get('content', ''))[:500]
                formatted.append(f"DOKUMENT {i}: {title}\n{content}...")
            else:
                formatted.append(f"DOKUMENT {i}: {str(doc)[:500]}...")
        
        return "\n\n".join(formatted)
    
    def _format_gaps_for_question_generation(self, gaps: List[InformationGap]) -> str:
        """Format gaps for question generation prompt"""
        formatted = []
        for i, gap in enumerate(gaps, 1):
            formatted.append(f"""
HUL {i}:
Type: {gap.gap_type.value}
Beskrivelse: {gap.description}
Prioritet: {gap.priority}/5
Juridisk relevans: {gap.legal_relevance}
""")
        return "\n".join(formatted)
    
    def _format_user_responses(self, session: ClarificationSession) -> str:
        """Format user responses for context enhancement"""
        formatted = []
        for gap_id, response in session.user_responses.items():
            gap_index = int(gap_id.split('_')[1])
            if gap_index < len(session.identified_gaps):
                gap = session.identified_gaps[gap_index]
                formatted.append(f"""
SPØRGSMÅL: {gap.clarifying_question}
BRUGERENS SVAR: {response}
TYPE: {gap.gap_type.value}
""")
        return "\n".join(formatted)
    
    def _parse_gap_detection_response(self, response: str) -> Dict:
        """Parse gap detection LLM response"""
        try:
            # Find JSON in response
            start_idx = response.find('{')
            end_idx = response.rfind('}') + 1
            if start_idx != -1 and end_idx != -1:
                json_str = response[start_idx:end_idx]
                return json.loads(json_str)
        except Exception as e:
            if self.verbose:
                print(f"⚠️ Failed to parse gap detection response: {e}")
        
        return {"has_critical_gaps": False, "identified_gaps": []}
    
    def _parse_question_generation_response(self, response: str) -> Dict:
        """Parse question generation LLM response"""
        try:
            start_idx = response.find('{')
            end_idx = response.rfind('}') + 1
            if start_idx != -1 and end_idx != -1:
                json_str = response[start_idx:end_idx]
                return json.loads(json_str)
        except Exception as e:
            if self.verbose:
                print(f"⚠️ Failed to parse question generation response: {e}")
        
        return {"clarifying_questions": []}
    
    def _parse_context_enhancement_response(self, response: str) -> Dict:
        """Parse context enhancement LLM response"""
        try:
            start_idx = response.find('{')
            end_idx = response.rfind('}') + 1
            if start_idx != -1 and end_idx != -1:
                json_str = response[start_idx:end_idx]
                return json.loads(json_str)
        except Exception as e:
            if self.verbose:
                print(f"⚠️ Failed to parse context enhancement response: {e}")
        
        return {"enhanced_context": ""}


def demo_interactive_clarification():
    """Demo of interactive clarification system"""
    print("🧪 DEMO: Interactive Clarification Engine")
    print("=" * 50)
    
    # Initialize engine
    engine = InteractiveClarificationEngine(verbose=True)
    
    # Example scenario: RAG with missing information
    original_question = "Skal jeg betale skat af firmabil?"
    
    # Simulate RAG documents (incomplete)
    rag_documents = [
        {
            "title": "Ligningsloven § 16",
            "text": "Værdien af firmabil beskattes som løn...",
            "content": "Generel information om firmabilsbeskatning"
        }
    ]
    
    preliminary_answer = """
    Baseret på Ligningsloven § 16 skal værdien af firmabil som hovedregel beskattes som løn.
    Dog afhænger beskatningen af flere faktorer som ikke fremgår af spørgsmålet.
    """
    
    # Step 1: Detect gaps
    has_gaps, gaps = engine.detect_information_gaps(
        original_question, rag_documents, preliminary_answer
    )
    
    if has_gaps:
        print(f"\n📋 Found {len(gaps)} information gaps")
        
        # Step 2: Generate questions
        gaps_with_questions = engine.generate_clarifying_questions(
            original_question, gaps
        )
        
        # Step 3: Create session
        session_id = engine.create_clarification_session(
            original_question, gaps_with_questions
        )
        
        # Step 4: Display questions
        print(f"\n❓ OPKLARENDE SPØRGSMÅL:")
        for i, gap in enumerate(gaps_with_questions):
            print(f"\n{i+1}. {gap.clarifying_question}")
            if gap.example_answers:
                print(f"   Eksempler: {', '.join(gap.example_answers[:2])}")
        
        # Step 5: Simulate user responses
        example_responses = [
            "Jeg bruger bilen både til arbejde og privat",
            "Bil er leaset af firmaet, jeg betaler ikke selv",
            "Cirka 60% erhvervskørsel, 40% privat"
        ]
        
        print(f"\n💬 SIMULEREDE BRUGER SVAR:")
        for i, response in enumerate(example_responses[:len(gaps_with_questions)]):
            print(f"{i+1}. {response}")
            engine.collect_user_response(session_id, i, response)
        
        # Step 6: Enhance context
        enhanced_context = engine.enhance_context_with_responses(session_id)
        
        if enhanced_context:
            print(f"\n🔄 FORBEDRET KONTEKST:")
            print(enhanced_context[:300] + "...")
        
        # Step 7: Session status
        status = engine.get_session_status(session_id)
        print(f"\n📊 SESSION STATUS:")
        print(f"   Completion: {status['completion_rate']:.1%}")
        print(f"   Enhanced context ready: {status['enhanced_context_ready']}")
    
    else:
        print("✅ No critical gaps detected - RAG can provide complete answer")


if __name__ == "__main__":
    demo_interactive_clarification() 