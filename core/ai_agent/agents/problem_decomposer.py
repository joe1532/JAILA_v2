"""
Problem Decomposer - Identificer juridiske issues og generer research questions
Transformer facts og entities til strukturerede juridiske problemstillinger
"""

import logging
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from enum import Enum

class LegalIssueType(Enum):
    """Types of legal issues"""
    CONTRACT_BREACH = "contract_breach"
    LIABILITY = "liability"
    DAMAGES = "damages"
    PROCEDURAL = "procedural"
    JURISDICTION = "jurisdiction"
    STATUTE_OF_LIMITATIONS = "statute_of_limitations"
    INTERPRETATION = "interpretation"
    COMPLIANCE = "compliance"
    TAX_LIABILITY = "tax_liability"              # NEW: Tax liability issues
    TAX_RESIDENCE = "tax_residence"              # NEW: Tax residence issues
    CROSS_BORDER_TAX = "cross_border_tax"        # NEW: Cross-border taxation
    TAX_PLANNING = "tax_planning"                # NEW: Tax planning issues

class IssuePriority(Enum):
    """Priority levels for legal issues"""
    CRITICAL = "critical"      # Core case issues
    HIGH = "high"             # Important issues
    MEDIUM = "medium"         # Supporting issues
    LOW = "low"               # Background issues

@dataclass
class LegalIssue:
    """Represents an identified legal issue"""
    issue_type: LegalIssueType
    priority: IssuePriority
    description: str
    relevant_facts: List[str]
    relevant_entities: List[str]
    legal_questions: List[str]
    confidence: float

@dataclass
class ResearchQuestion:
    """Represents a research question for RAG tools"""
    question: str
    issue_context: str
    priority: IssuePriority
    suggested_tool: str
    legal_area: str
    confidence: float

class ProblemDecomposer:
    """
    Identificer juridiske issues og generer research questions
    baseret på extracted facts og entities
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
        # Legal issue detection patterns
        self.issue_patterns = {
            LegalIssueType.CONTRACT_BREACH: [
                'købeaftale', 'leveringsforsinkelse', 'misligholdelse',
                'kontraktbrud', 'leveringsfrist', 'aftaleindgåelse'
            ],
            LegalIssueType.LIABILITY: [
                'ansvar', 'erstatning', 'skadeserstatning', 'objektivt ansvar',
                'culpa', 'forsømmelse'
            ],
            LegalIssueType.DAMAGES: [
                'skader', 'tab', 'erstatning', 'procesrente', 'omkostninger',
                'direkte tab', 'indirekte tab'
            ],
            LegalIssueType.PROCEDURAL: [
                'sagsanlæg', 'procedure', 'procesregler', 'påstande',
                'retspleje', 'competence'
            ],
            LegalIssueType.JURISDICTION: [
                'værneting', 'kompetence', 'jurisdiktion', 'landsret',
                'byretten', 'højesteret'
            ],
            # NEW: Tax law patterns
            LegalIssueType.TAX_LIABILITY: [
                'skattepligt', 'fuldt skattepligtig', 'begrænset skattepligtig',
                'skatteansvar', 'skattebetaling', 'indkomstskat'
            ],
            LegalIssueType.TAX_RESIDENCE: [
                'bopæl', 'skattemæssigt hjemsted', 'ophør skattepligt',
                'flytning', 'udland', 'bosiddende', 'hjemmehørende'
            ],
            LegalIssueType.CROSS_BORDER_TAX: [
                'udlandslempelse', 'dobbeltbeskatning', 'international',
                'traktat', 'udstationering', 'arbejde i udlandet'
            ],
            LegalIssueType.TAX_PLANNING: [
                'skatteoptimering', 'skattefordel', 'strukturering',
                'skatteflugt', 'omgåelse', 'skatteunddragelse'
            ]
        }
        
        # Legal areas and relevant laws
        self.legal_areas = {
            'køberetlige': ['Købeloven', 'købeaftaler', 'leveringspligt'],
            'kontraktretlige': ['Aftalelov', 'kontraktindgåelse', 'misligholdelse'],
            'erstatningsretlige': ['Erstatningsloven', 'culpa', 'kausalitet'],
            'procesretlige': ['Retsplejeloven', 'procedure', 'competence'],
            'internationale': ['Traktater', 'EU-ret', 'international privatret'],
            # NEW: Tax law areas
            'skatteretlige': ['Kildeskatteloven', 'Ligningsloven', 'Statsskatteloven', 'skattepligt', 'bopæl'],
            'internationale_skatteretlige': ['Dobbeltbeskatningsaftaler', 'udlandslempelse', 'traktatret'],
            'skatteforvaltningsretlige': ['Skatteforvaltningsloven', 'skatteansættelse', 'klageadgang'],
            'skattestraffretlige': ['Skattekontrolloven', 'skatteunddragelse', 'bøder']
        }
    
    def decompose_case(self, facts: List[Dict], entities: List[Dict]) -> Dict[str, Any]:
        """
        Decompose case into legal issues and research questions
        
        Args:
            facts: List of extracted facts from fact_extractor
            entities: List of recognized entities from entity_recognizer
            
        Returns:
            Dictionary with identified issues and research questions
        """
        self.logger.info("Starting case decomposition")
        
        # Identify legal issues
        legal_issues = self.identify_legal_issues(facts, entities)
        
        # Generate research questions
        research_questions = self.generate_research_questions(legal_issues, facts, entities)
        
        # Analyze case complexity
        complexity = self.assess_case_complexity(legal_issues, facts, entities)
        
        result = {
            'legal_issues': legal_issues,
            'research_questions': research_questions,
            'case_complexity': complexity,
            'total_issues': len(legal_issues),
            'total_questions': len(research_questions),
            'decomposition_confidence': self._calculate_decomposition_confidence(legal_issues)
        }
        
        self.logger.info(f"Case decomposition complete: {len(legal_issues)} issues, {len(research_questions)} questions")
        return result
    
    def identify_legal_issues(self, facts: List[Dict], entities: List[Dict]) -> List[LegalIssue]:
        """Identify legal issues from facts and entities"""
        issues = []
        
        # Combine fact and entity text for analysis
        case_text = ""
        relevant_facts = []
        relevant_entities = []
        
        for fact in facts:
            case_text += f" {fact.get('text', '')}"
            relevant_facts.append(fact.get('text', ''))
        
        for entity in entities:
            case_text += f" {entity.get('text', '')}"
            relevant_entities.append(entity.get('text', ''))
        
        case_text_lower = case_text.lower()
        
        # Detect issues using pattern matching
        for issue_type, patterns in self.issue_patterns.items():
            pattern_matches = []
            confidence = 0.0
            
            for pattern in patterns:
                if pattern.lower() in case_text_lower:
                    pattern_matches.append(pattern)
                    confidence += 0.15
            
            if pattern_matches:
                # Determine priority based on pattern strength
                if confidence > 0.4:
                    priority = IssuePriority.CRITICAL
                elif confidence > 0.25:
                    priority = IssuePriority.HIGH
                elif confidence > 0.15:
                    priority = IssuePriority.MEDIUM
                else:
                    priority = IssuePriority.LOW
                
                # Generate description
                description = self._generate_issue_description(issue_type, pattern_matches)
                
                # Generate legal questions for this issue
                legal_questions = self._generate_legal_questions_for_issue(issue_type, pattern_matches)
                
                issue = LegalIssue(
                    issue_type=issue_type,
                    priority=priority,
                    description=description,
                    relevant_facts=relevant_facts,
                    relevant_entities=relevant_entities,
                    legal_questions=legal_questions,
                    confidence=min(confidence, 0.95)
                )
                
                issues.append(issue)
        
        # Sort by priority and confidence
        issues.sort(key=lambda x: (x.priority.value, -x.confidence))
        
        return issues
    
    def generate_research_questions(self, legal_issues: List[LegalIssue], 
                                  facts: List[Dict], entities: List[Dict]) -> List[ResearchQuestion]:
        """Generate research questions based on legal issues"""
        questions = []
        
        for issue in legal_issues:
            # Generate questions for each legal issue
            for legal_question in issue.legal_questions:
                # Determine appropriate RAG tool
                suggested_tool = self._suggest_rag_tool(legal_question, issue.issue_type)
                
                # Determine legal area
                legal_area = self._determine_legal_area(issue.issue_type, legal_question)
                
                research_question = ResearchQuestion(
                    question=legal_question,
                    issue_context=issue.description,
                    priority=issue.priority,
                    suggested_tool=suggested_tool,
                    legal_area=legal_area,
                    confidence=issue.confidence
                )
                
                questions.append(research_question)
        
        # Add general background questions
        background_questions = self._generate_background_questions(facts, entities)
        questions.extend(background_questions)
        
        return questions
    
    def assess_case_complexity(self, legal_issues: List[LegalIssue], 
                             facts: List[Dict], entities: List[Dict]) -> Dict[str, Any]:
        """Assess overall case complexity"""
        
        # Count different complexity factors
        num_issues = len(legal_issues)
        num_critical_issues = sum(1 for issue in legal_issues if issue.priority == IssuePriority.CRITICAL)
        num_facts = len(facts)
        num_entities = len(entities)
        
        # Assess complexity based on multiple factors
        complexity_score = 0
        
        # Issue complexity
        if num_critical_issues > 2:
            complexity_score += 3
        elif num_critical_issues > 1:
            complexity_score += 2
        elif num_critical_issues > 0:
            complexity_score += 1
        
        # Volume complexity
        if num_facts > 20:
            complexity_score += 2
        elif num_facts > 10:
            complexity_score += 1
        
        if num_entities > 15:
            complexity_score += 2
        elif num_entities > 8:
            complexity_score += 1
        
        # Determine complexity level
        if complexity_score >= 6:
            complexity_level = "høj"
        elif complexity_score >= 3:
            complexity_level = "medium"
        else:
            complexity_level = "lav"
        
        return {
            'level': complexity_level,
            'score': complexity_score,
            'factors': {
                'num_issues': num_issues,
                'num_critical_issues': num_critical_issues,
                'num_facts': num_facts,
                'num_entities': num_entities
            },
            'estimated_research_time': self._estimate_research_time(complexity_score),
            'recommended_approach': self._recommend_approach(complexity_level)
        }
    
    def _generate_issue_description(self, issue_type: LegalIssueType, patterns: List[str]) -> str:
        """Generate description for identified issue"""
        descriptions = {
            LegalIssueType.CONTRACT_BREACH: f"Potentielt kontraktbrud identificeret baseret på: {', '.join(patterns)}",
            LegalIssueType.LIABILITY: f"Ansvarsspørgsmål identificeret vedrørende: {', '.join(patterns)}",
            LegalIssueType.DAMAGES: f"Erstatningsspørgsmål identificeret omkring: {', '.join(patterns)}",
            LegalIssueType.PROCEDURAL: f"Procesretlige spørgsmål vedrørende: {', '.join(patterns)}",
            LegalIssueType.JURISDICTION: f"Kompetence- og værnespørgsmål om: {', '.join(patterns)}",
            # NEW: Tax law descriptions
            LegalIssueType.TAX_LIABILITY: f"Skattepligtsspørgsmål identificeret vedrørende: {', '.join(patterns)}",
            LegalIssueType.TAX_RESIDENCE: f"Skattemæssigt bopælsspørgsmål om: {', '.join(patterns)}",
            LegalIssueType.CROSS_BORDER_TAX: f"International skattespørgsmål vedrørende: {', '.join(patterns)}",
            LegalIssueType.TAX_PLANNING: f"Skatteplanspørgsmål identificeret omkring: {', '.join(patterns)}"
        }
        
        return descriptions.get(issue_type, f"Juridisk spørgsmål om: {', '.join(patterns)}")
    
    def _generate_legal_questions_for_issue(self, issue_type: LegalIssueType, patterns: List[str]) -> List[str]:
        """Generate specific legal questions for issue type"""
        questions = {
            LegalIssueType.CONTRACT_BREACH: [
                "Hvilke bestemmelser regulerer leveringspligt og forsinkelse?",
                "Hvad er betingelserne for misligholdelse?",
                "Hvilke retsmidler har køberen ved leveringsforsinkelse?"
            ],
            LegalIssueType.LIABILITY: [
                "Hvilke ansvarsprincipper gælder for denne situation?",
                "Er der tale om objektivt eller skyldbaseret ansvar?",
                "Hvilke undtagelser findes fra ansvaret?"
            ],
            LegalIssueType.DAMAGES: [
                "Hvordan beregnes erstatning ved kontraktbrud?",
                "Hvilke krav stilles til dokumentation af tab?",
                "Er der adgang til procesrente og sagsomkostninger?"
            ],
            # NEW: Tax law questions
            LegalIssueType.TAX_LIABILITY: [
                "Hvad er betingelserne for fuld skattepligt til Danmark?",
                "Hvilke regler gælder for begrænset skattepligt?",
                "Hvornår indtræder og ophører skattepligt?"
            ],
            LegalIssueType.TAX_RESIDENCE: [
                "Hvad er de juridiske kriterier for skattemæssig bopæl?",
                "Hvornår ophører fuld skattepligt ved flytning til udlandet?",
                "Hvilken betydning har bevarelse af bolig i Danmark?"
            ],
            LegalIssueType.CROSS_BORDER_TAX: [
                "Hvilke regler gælder for udlandslempelse?",
                "Hvordan undgås dobbeltbeskatning?",
                "Hvilke traktater finder anvendelse?"
            ],
            LegalIssueType.TAX_PLANNING: [
                "Hvilke skatteoptimeringmuligheder findes?",
                "Hvad er grænserne for lovlig skattetilrettelæggelse?",
                "Hvilke risici er der ved skattestrukturer?"
            ]
        }
        
        return questions.get(issue_type, ["Hvad siger loven om dette spørgsmål?"])
    
    def _suggest_rag_tool(self, question: str, issue_type: LegalIssueType) -> str:
        """Suggest appropriate RAG tool for question"""
        question_lower = question.lower()
        
        # Simple RAG for specific provisions
        if any(word in question_lower for word in ['§', 'paragraf', 'bestemmelse', 'definition']):
            return 'simple_search'
        
        # AI-Enhanced for coordination questions
        if any(word in question_lower for word in ['koordination', 'samspil', 'mellem love']):
            return 'ai_enhanced_search'
        
        # Multihop for complex research
        if any(word in question_lower for word in ['praksis', 'retspraksis', 'fortolkning', 'anvendelse']):
            return 'multihop_search'
        
        return 'simple_search'  # Default
    
    def _determine_legal_area(self, issue_type: LegalIssueType, question: str) -> str:
        """Determine legal area for question"""
        question_lower = question.lower()
        
        for area, keywords in self.legal_areas.items():
            if any(keyword.lower() in question_lower for keyword in keywords):
                return area
        
        # Default based on issue type
        area_mapping = {
            LegalIssueType.CONTRACT_BREACH: 'kontraktretlige',
            LegalIssueType.LIABILITY: 'erstatningsretlige',
            LegalIssueType.DAMAGES: 'erstatningsretlige',
            LegalIssueType.PROCEDURAL: 'procesretlige',
            # NEW: Tax law area mapping
            LegalIssueType.TAX_LIABILITY: 'skatteretlige',
            LegalIssueType.TAX_RESIDENCE: 'skatteretlige',
            LegalIssueType.CROSS_BORDER_TAX: 'internationale_skatteretlige',
            LegalIssueType.TAX_PLANNING: 'skatteretlige'
        }
        
        return area_mapping.get(issue_type, 'generelle')
    
    def _generate_background_questions(self, facts: List[Dict], entities: List[Dict]) -> List[ResearchQuestion]:
        """Generate general background research questions"""
        background_questions = []
        
        # Look for specific legal areas mentioned
        case_text = ""
        for fact in facts:
            case_text += f" {fact.get('text', '')}"
        for entity in entities:
            case_text += f" {entity.get('text', '')}"
        
        case_text_lower = case_text.lower()
        
        # Add relevant background questions
        if 'købeaftale' in case_text_lower:
            background_questions.append(
                ResearchQuestion(
                    question="Hvad er de generelle regler for købeaftaler?",
                    issue_context="Baggrundsviden om køberetlige regler",
                    priority=IssuePriority.LOW,
                    suggested_tool='simple_search',
                    legal_area='køberetlige',
                    confidence=0.8
                )
            )
        
        return background_questions
    
    def _calculate_decomposition_confidence(self, legal_issues: List[LegalIssue]) -> float:
        """Calculate overall confidence in decomposition"""
        if not legal_issues:
            return 0.0
        
        total_confidence = sum(issue.confidence for issue in legal_issues)
        return min(total_confidence / len(legal_issues), 0.95)
    
    def _estimate_research_time(self, complexity_score: int) -> str:
        """Estimate research time based on complexity"""
        if complexity_score >= 6:
            return "2-3 timer"
        elif complexity_score >= 3:
            return "1-2 timer"
        else:
            return "30-60 minutter"
    
    def _recommend_approach(self, complexity_level: str) -> str:
        """Recommend research approach based on complexity"""
        approaches = {
            'høj': "Systematisk research med multihop RAG og ekspert review",
            'medium': "Standard research med både simple og multihop queries",
            'lav': "Direkte search efter relevante bestemmelser"
        }
        return approaches.get(complexity_level, "Standard approach") 