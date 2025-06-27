"""
Research Orchestrator - Koordinerer RAG tool usage til systematisk research
Implementerer intelligent research strategi med multiple tools
"""

import logging
import time
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from enum import Enum

class ResearchStatus(Enum):
    """Status of research operations"""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"

@dataclass
class ResearchResult:
    """Result from a research operation"""
    question: str
    tool_used: str
    results: Dict[str, Any]
    confidence: float
    execution_time: float
    status: ResearchStatus
    follow_up_needed: bool = False

class ResearchOrchestrator:
    """
    Koordinerer RAG research operations
    Implementerer systematisk research strategi
    """
    
    def __init__(self, rag_adapter, tool_selector):
        self.rag_adapter = rag_adapter
        self.tool_selector = tool_selector
        self.logger = logging.getLogger(__name__)
        
        # Research configuration
        self.max_research_time = 300  # 5 minutes max per case
        self.max_questions_per_session = 20
        self.min_confidence_threshold = 0.7
        
        # Research session tracking
        self.current_session = None
        self.research_history = []
    
    def orchestrate_research(self, research_questions: List[Dict], 
                           case_context: Optional[Dict] = None) -> Dict[str, Any]:
        """
        Orchestrate systematic research for all questions
        
        Args:
            research_questions: List of research questions from problem decomposer
            case_context: Optional context about the case
            
        Returns:
            Dictionary with comprehensive research results
        """
        self.logger.info(f"Starting research orchestration for {len(research_questions)} questions")
        
        session_start = time.time()
        self.current_session = {
            'start_time': session_start,
            'total_questions': len(research_questions),
            'completed_questions': 0,
            'case_context': case_context
        }
        
        # Prioritize research questions
        prioritized_questions = self._prioritize_questions(research_questions)
        
        # Execute research systematically
        research_results = []
        knowledge_base = {}
        
        for i, question_data in enumerate(prioritized_questions):
            if time.time() - session_start > self.max_research_time:
                self.logger.warning("Research time limit reached, stopping")
                break
            
            if i >= self.max_questions_per_session:
                self.logger.warning("Question limit reached, stopping")
                break
            
            # Execute research for this question
            result = self._research_question(question_data, knowledge_base)
            research_results.append(result)
            
            # Update knowledge base with findings
            if result.status == ResearchStatus.COMPLETED:
                self._update_knowledge_base(knowledge_base, result)
                self.current_session['completed_questions'] += 1
        
        # Analyze research completeness
        completeness_analysis = self._analyze_research_completeness(
            research_results, prioritized_questions
        )
        
        # Generate research summary
        research_summary = self._generate_research_summary(
            research_results, knowledge_base, completeness_analysis
        )
        
        session_end = time.time()
        
        orchestration_result = {
            'research_results': research_results,
            'knowledge_base': knowledge_base,
            'research_summary': research_summary,
            'completeness_analysis': completeness_analysis,
            'session_stats': {
                'total_questions': len(research_questions),
                'completed_questions': self.current_session['completed_questions'],
                'total_time': session_end - session_start,
                'average_time_per_question': (session_end - session_start) / max(1, len(research_results)),
                'success_rate': self._calculate_success_rate(research_results)
            }
        }
        
        self.research_history.append(orchestration_result)
        self.logger.info(f"Research orchestration completed: {len(research_results)} questions researched")
        
        return orchestration_result
    
    def _prioritize_questions(self, research_questions: List[Dict]) -> List[Dict]:
        """Prioritize research questions based on importance and dependencies"""
        
        # Sort by priority first
        prioritized = sorted(research_questions, key=lambda q: self._get_priority_score(q))
        
        # Group by legal area to enable efficient research
        grouped = {}
        for question in prioritized:
            legal_area = question.get('legal_area', 'general')
            if legal_area not in grouped:
                grouped[legal_area] = []
            grouped[legal_area].append(question)
        
        # Interleave questions from different areas to build comprehensive knowledge
        final_order = []
        max_area_length = max(len(questions) for questions in grouped.values()) if grouped else 0
        
        for i in range(max_area_length):
            for area_questions in grouped.values():
                if i < len(area_questions):
                    final_order.append(area_questions[i])
        
        return final_order
    
    def _research_question(self, question_data: Dict, 
                          knowledge_base: Dict) -> ResearchResult:
        """Research a single question using appropriate tools"""
        
        question = question_data.get('question', '')
        start_time = time.time()
        
        self.logger.info(f"Researching: {question}")
        
        try:
            # Use tool selector to choose and execute appropriate tool
            execution_result = self.tool_selector.execute_tool_selection(
                query=question,
                context=knowledge_base
            )
            
            execution_time = time.time() - start_time
            
            # Assess result quality
            confidence = self._assess_result_confidence(execution_result)
            follow_up_needed = confidence < self.min_confidence_threshold
            
            result = ResearchResult(
                question=question,
                tool_used=execution_result.get('tool_selection', {}).get('selected_tool', 'unknown'),
                results=execution_result,
                confidence=confidence,
                execution_time=execution_time,
                status=ResearchStatus.COMPLETED if execution_result.get('success') else ResearchStatus.FAILED,
                follow_up_needed=follow_up_needed
            )
            
            # Execute follow-up if needed and time permits
            if follow_up_needed and execution_time < 30:  # Only if quick
                follow_up_result = self._execute_follow_up_research(question, execution_result)
                if follow_up_result:
                    result.results['follow_up'] = follow_up_result
                    result.confidence = max(result.confidence, 
                                          self._assess_result_confidence(follow_up_result))
                    result.follow_up_needed = False
            
            return result
            
        except Exception as e:
            self.logger.error(f"Research failed for question '{question}': {e}")
            return ResearchResult(
                question=question,
                tool_used='failed',
                results={'error': str(e)},
                confidence=0.0,
                execution_time=time.time() - start_time,
                status=ResearchStatus.FAILED
            )
    
    def _execute_follow_up_research(self, question: str, 
                                   initial_result: Dict) -> Optional[Dict]:
        """Execute follow-up research if initial results are insufficient"""
        
        # Determine follow-up strategy
        initial_tool = initial_result.get('tool_selection', {}).get('selected_tool')
        
        if initial_tool == 'simple_search':
            # Try multihop for more comprehensive results
            result = self.rag_adapter.multihop_search(question)
            return result.__dict__ if hasattr(result, '__dict__') else result
        elif initial_tool == 'multihop_search':
            # Try AI-enhanced for cross-law patterns
            result = self.rag_adapter.ai_enhanced_search(question)
            return result.__dict__ if hasattr(result, '__dict__') else result
        
        return None
    
    def _update_knowledge_base(self, knowledge_base: Dict, result: ResearchResult):
        """Update knowledge base with research findings"""
        
        # Extract key information from research results
        if result.results.get('execution_results'):
            exec_results = result.results['execution_results']
            
            # Store by legal area and question type
            legal_area = self._extract_legal_area(result.question)
            
            if legal_area not in knowledge_base:
                knowledge_base[legal_area] = {
                    'findings': [],
                    'sources': [],
                    'confidence_scores': []
                }
            
            # Add findings
            if exec_results.get('results'):
                knowledge_base[legal_area]['findings'].append({
                    'question': result.question,
                    'results': exec_results['results'],
                    'tool': result.tool_used,
                    'confidence': result.confidence
                })
            
            # Extract and store source references
            sources = self._extract_sources(exec_results)
            knowledge_base[legal_area]['sources'].extend(sources)
            knowledge_base[legal_area]['confidence_scores'].append(result.confidence)
    
    def _analyze_research_completeness(self, research_results: List[ResearchResult],
                                     original_questions: List[Dict]) -> Dict[str, Any]:
        """Analyze how complete the research coverage is"""
        
        completed_results = [r for r in research_results if r.status == ResearchStatus.COMPLETED]
        
        # Calculate coverage metrics
        total_questions = len(original_questions)
        completed_questions = len(completed_results)
        high_confidence_results = len([r for r in completed_results if r.confidence > 0.8])
        
        # Analyze by priority
        priority_coverage = {}
        for question in original_questions:
            priority = question.get('priority', 'medium')
            if priority not in priority_coverage:
                priority_coverage[priority] = {'total': 0, 'completed': 0}
            priority_coverage[priority]['total'] += 1
        
        for result in completed_results:
            # Find original question to get priority
            for question in original_questions:
                if question.get('question') == result.question:
                    priority = question.get('priority', 'medium')
                    priority_coverage[priority]['completed'] += 1
                    break
        
        # Identify research gaps
        gaps = []
        for result in research_results:
            if result.status == ResearchStatus.FAILED or result.confidence < 0.6:
                gaps.append({
                    'question': result.question,
                    'issue': 'low_confidence' if result.confidence < 0.6 else 'failed',
                    'suggestion': self._suggest_gap_resolution(result)
                })
        
        return {
            'completion_rate': completed_questions / total_questions if total_questions > 0 else 0,
            'high_confidence_rate': high_confidence_results / completed_questions if completed_questions > 0 else 0,
            'priority_coverage': priority_coverage,
            'research_gaps': gaps,
            'overall_quality': self._calculate_overall_quality(research_results)
        }
    
    def _generate_research_summary(self, research_results: List[ResearchResult],
                                 knowledge_base: Dict, 
                                 completeness_analysis: Dict) -> Dict[str, Any]:
        """Generate comprehensive research summary"""
        
        # Aggregate findings by legal area
        area_summaries = {}
        for area, data in knowledge_base.items():
            if data['findings']:
                avg_confidence = sum(data['confidence_scores']) / len(data['confidence_scores'])
                area_summaries[area] = {
                    'num_findings': len(data['findings']),
                    'avg_confidence': avg_confidence,
                    'key_sources': list(set(data['sources']))[:5],  # Top 5 unique sources
                    'quality': 'høj' if avg_confidence > 0.8 else 'medium' if avg_confidence > 0.6 else 'lav'
                }
        
        # Identify strongest findings
        strongest_findings = sorted(
            [r for r in research_results if r.status == ResearchStatus.COMPLETED],
            key=lambda x: x.confidence,
            reverse=True
        )[:5]
        
        # Generate recommendations
        recommendations = self._generate_research_recommendations(
            research_results, completeness_analysis
        )
        
        return {
            'area_summaries': area_summaries,
            'strongest_findings': [
                {
                    'question': r.question,
                    'confidence': r.confidence,
                    'tool_used': r.tool_used
                } for r in strongest_findings
            ],
            'research_quality': completeness_analysis['overall_quality'],
            'recommendations': recommendations,
            'next_steps': self._suggest_next_steps(completeness_analysis)
        }
    
    def _get_priority_score(self, question: Dict) -> int:
        """Get numerical priority score for sorting"""
        priority_map = {
            'critical': 1,
            'high': 2,
            'medium': 3,
            'low': 4
        }
        priority = question.get('priority', 'medium')
        if hasattr(priority, 'value'):
            priority = priority.value
        return priority_map.get(priority, 3)
    
    def _assess_result_confidence(self, execution_result: Dict) -> float:
        """Assess confidence in research result"""
        if not execution_result.get('success', False):
            return 0.0
        
        exec_results = execution_result.get('execution_results', {})
        
        # Check if we got results
        if not exec_results.get('results'):
            return 0.2
        
        # Check tool confidence
        tool_confidence = exec_results.get('confidence', 'medium')
        confidence_map = {
            'very_high': 0.95,
            'high': 0.85,
            'medium': 0.75,
            'low': 0.6,
            'failed': 0.0
        }
        
        base_confidence = confidence_map.get(tool_confidence, 0.7)
        
        # Adjust based on number of results
        num_results = exec_results.get('num_results', 0)
        if num_results > 3:
            base_confidence += 0.05
        elif num_results == 0:
            base_confidence = 0.3
        
        return min(base_confidence, 0.95)
    
    def _extract_legal_area(self, question: str) -> str:
        """Extract legal area from question"""
        question_lower = question.lower()
        
        if any(word in question_lower for word in ['købe', 'levering', 'mangel']):
            return 'køberetlige'
        elif any(word in question_lower for word in ['erstatning', 'ansvar', 'skade']):
            return 'erstatningsretlige'
        elif any(word in question_lower for word in ['proces', 'procedure', 'competence']):
            return 'procesretlige'
        else:
            return 'generelle'
    
    def _extract_sources(self, execution_result: Dict) -> List[str]:
        """Extract source references from research results"""
        sources = []
        
        results = execution_result.get('results', [])
        if isinstance(results, list):
            for result in results:
                if isinstance(result, dict):
                    # Look for source indicators
                    if 'source' in result:
                        sources.append(result['source'])
                    elif 'title' in result:
                        sources.append(result['title'])
        
        return sources
    
    def _calculate_success_rate(self, research_results: List[ResearchResult]) -> float:
        """Calculate success rate of research operations"""
        if not research_results:
            return 0.0
        
        successful = len([r for r in research_results if r.status == ResearchStatus.COMPLETED])
        return successful / len(research_results)
    
    def _calculate_overall_quality(self, research_results: List[ResearchResult]) -> str:
        """Calculate overall quality assessment"""
        if not research_results:
            return 'ingen data'
        
        completed_results = [r for r in research_results if r.status == ResearchStatus.COMPLETED]
        if not completed_results:
            return 'lav'
        
        avg_confidence = sum(r.confidence for r in completed_results) / len(completed_results)
        
        if avg_confidence > 0.85:
            return 'meget høj'
        elif avg_confidence > 0.75:
            return 'høj'
        elif avg_confidence > 0.65:
            return 'medium'
        else:
            return 'lav'
    
    def _suggest_gap_resolution(self, result: ResearchResult) -> str:
        """Suggest how to resolve research gaps"""
        if result.status == ResearchStatus.FAILED:
            return "Prøv alternativ søgestrategi eller reformulér spørgsmål"
        elif result.confidence < 0.6:
            return "Søg mere specifikt eller brug multihop search"
        else:
            return "Verificer resultater med yderligere kilder"
    
    def _generate_research_recommendations(self, research_results: List[ResearchResult],
                                         completeness_analysis: Dict) -> List[str]:
        """Generate recommendations based on research results"""
        recommendations = []
        
        # Check completion rate
        completion_rate = completeness_analysis['completion_rate']
        if completion_rate < 0.8:
            recommendations.append("Fortsæt research for manglende spørgsmål")
        
        # Check confidence
        high_conf_rate = completeness_analysis['high_confidence_rate']
        if high_conf_rate < 0.7:
            recommendations.append("Verificer resultater med lav confidence")
        
        # Check for failed results
        failed_results = [r for r in research_results if r.status == ResearchStatus.FAILED]
        if failed_results:
            recommendations.append("Reformulér spørgsmål for fejlslagne søgninger")
        
        return recommendations
    
    def _suggest_next_steps(self, completeness_analysis: Dict) -> List[str]:
        """Suggest next steps based on analysis"""
        next_steps = []
        
        if completeness_analysis['research_gaps']:
            next_steps.append("Adresser identificerede research gaps")
        
        overall_quality = completeness_analysis['overall_quality']
        if overall_quality in ['lav', 'medium']:
            next_steps.append("Udfør yderligere research for bedre fundament")
        
        if completeness_analysis['completion_rate'] > 0.8:
            next_steps.append("Fortsæt til legal reasoning fase")
        
        return next_steps 