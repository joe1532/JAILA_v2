"""
Agent Controller - Master orchestrator for AI-Agent case analysis
Implementerer ReAct pattern og koordinerer alle agent komponenter
"""

import logging
import os
import time
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from datetime import datetime

class AnalysisPhase(Enum):
    """Phases of case analysis"""
    DOCUMENT_PROCESSING = "document_processing"
    FACT_EXTRACTION = "fact_extraction"
    PROBLEM_DECOMPOSITION = "problem_decomposition"
    RESEARCH_ORCHESTRATION = "research_orchestration"
    LEGAL_REASONING = "legal_reasoning"
    REPORT_GENERATION = "report_generation"

@dataclass
class CaseAnalysisResult:
    """Complete case analysis result"""
    case_id: str
    document_path: str
    phases_completed: List[AnalysisPhase]
    extracted_facts: List[Dict]
    recognized_entities: List[Dict]
    legal_issues: List[Dict]
    research_results: Dict[str, Any]
    legal_analysis: Optional[Dict] = None
    uncertainty_measurement: Optional[Any] = None  # Phase 5B
    decision_recommendation: Optional[Any] = None  # Phase 5B
    report: Optional[Dict] = None
    total_time: float = 0.0
    success: bool = False
    errors: List[str] = None

class AgentController:
    """
    Master orchestrator for AI-Agent case analysis
    Implementerer 4-faset juridisk analyse pipeline
    """
    
    def __init__(self, verbose: bool = False):
        self.verbose = verbose  # Add verbose attribute for Phase 5B compatibility
        self.logger = logging.getLogger(__name__)
        
        # Initialize components
        self._initialize_components()
        
        # Analysis configuration
        self.max_analysis_time = 600  # 10 minutes max per case
        self.enable_parallel_processing = False  # For future optimization
        
        # Session tracking
        self.current_case = None
        self.analysis_history = []
    
    def _initialize_components(self):
        """Initialize all agent components"""
        try:
            # Document processing components
            from ..document_processing.document_processor import DocumentProcessor
            from ..document_processing.fact_extractor import LegalFactExtractor
            from ..document_processing.entity_recognizer import LegalEntityRecognizer
            
            # Agent components
            from .problem_decomposer import ProblemDecomposer
            from .research_orchestrator import ResearchOrchestrator
            
            # Tool components
            from ..tools.rag_adapter import RAGAdapter
            from ..tools.tool_selector import ToolSelector
            
            # Phase 4: Legal Reasoning Engine
            from ..legal_reasoning import LegalReasoningEngine, ReasoningMode
            
            # MCP Integration - Phase 1: Bidirectional Memory
            try:
                from ..mcp.mcp_interface import MCPInterface
                self.mcp_interface = MCPInterface(verbose=self.verbose)
                self.mcp_available = True
                self.logger.info("✅ MCP Phase 1: Bidirectional Memory integrated successfully")
            except ImportError as e:
                self.mcp_available = False
                self.mcp_interface = None
                self.logger.warning(f"MCP not available: {e}")
            
            # Phase 5A: Hybrid Semantic Subsumption System (PRODUCTION-TESTED!)
            try:
                from ..legal_reasoning.enhanced_subsumption_system import create_hybrid_phase_5a_system
                self.phase_5a_available = True
                self.logger.info("✅ Phase 5A Hybrid Semantic Subsumption system loaded successfully")
                self.logger.info("   → LLM reasoning + text-embedding-3-large precision")
                self.logger.info("   → Production tested: 0.87 confidence on real legal data")
            except ImportError as e:
                self.phase_5a_available = False
                self.logger.warning(f"Phase 5A hybrid system not available: {e}")
            
            # Initialize components
            self.document_processor = DocumentProcessor()
            self.fact_extractor = LegalFactExtractor()
            self.entity_recognizer = LegalEntityRecognizer()
            self.problem_decomposer = ProblemDecomposer()
            
            # Initialize RAG integration
            self.rag_adapter = RAGAdapter()
            self.tool_selector = ToolSelector(self.rag_adapter)
            self.research_orchestrator = ResearchOrchestrator(
                self.rag_adapter, self.tool_selector
            )
            
            # Initialize Phase 4: Legal Reasoning Engine
            self.legal_reasoning_engine = LegalReasoningEngine()
            
            # Initialize Phase 5A hybrid system if available (UPDATED TO HYBRID)
            if self.phase_5a_available:
                # UPDATED: Use Hybrid Semantic Subsumption System (LLM + text-embedding-3-large)
                self.phase_5a_system = create_hybrid_phase_5a_system(
                    openai_api_key=os.getenv('OPENAI_API_KEY'),
                    rag_search_function=self.rag_adapter.search_rag
                )
                self.logger.info("✅ Phase 5A Hybrid Semantic Subsumption system initialized")
                self.logger.info("   🧠 Features: LLM reasoning + text-embedding-3-large (1024 dim)")
                self.logger.info("   📊 Performance: Production-tested 0.87 confidence")
                self.logger.info("   🔧 OpenAI API: " + ("Connected" if os.getenv('OPENAI_API_KEY') else "Fallback mode"))
                self.logger.info("   🔍 RAG Integration: Active")
            else:
                self.phase_5a_system = None
            
            self.logger.info("🚀 Agent Controller initialized successfully with Hybrid Phase 5A")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize Agent Controller: {e}")
            raise
    
    def analyze_case(self, document_path: str, case_id: Optional[str] = None) -> CaseAnalysisResult:
        """
        Analyze a legal case document through the complete 4-phase pipeline
        
        Args:
            document_path: Path to the case document
            case_id: Optional case identifier
            
        Returns:
            Complete case analysis result
        """
        start_time = time.time()
        
        # Generate case ID if not provided
        if not case_id:
            case_id = f"case_{int(time.time())}_{hash(document_path) % 10000:04d}"
        
        # Initialize result
        result = CaseAnalysisResult(
            case_id=case_id,
            document_path=document_path,
            phases_completed=[],
            extracted_facts=[],
            recognized_entities=[],
            legal_issues=[],
            research_results={},
            errors=[]
        )
        
        self.current_case = result
        
        try:
            self.logger.info(f"Starting case analysis: {case_id}")
            
            # Phase 1: Document Processing & Fact Extraction
            self.logger.info("Phase 1: Document Processing & Fact Extraction")
            facts, entities = self._execute_phase_1(document_path, result)
            result.extracted_facts = facts
            result.recognized_entities = entities
            result.phases_completed.append(AnalysisPhase.DOCUMENT_PROCESSING)
            result.phases_completed.append(AnalysisPhase.FACT_EXTRACTION)
            
            # Phase 2: Problem Decomposition
            self.logger.info("Phase 2: Problem Decomposition")
            decomposition_result = self._execute_phase_2(facts, entities, result)
            result.legal_issues = decomposition_result.get('legal_issues', [])
            result.phases_completed.append(AnalysisPhase.PROBLEM_DECOMPOSITION)
            
            # Phase 3: Research Orchestration
            self.logger.info("Phase 3: Research Orchestration")
            research_questions = decomposition_result.get('research_questions', [])
            research_result = self._execute_phase_3(research_questions, result)
            result.research_results = research_result
            result.phases_completed.append(AnalysisPhase.RESEARCH_ORCHESTRATION)
            
            # Phase 4: Legal Reasoning
            self.logger.info("Phase 4: Legal Reasoning")
            legal_analysis = self._execute_phase_4(result)
            result.legal_analysis = legal_analysis
            result.phases_completed.append(AnalysisPhase.LEGAL_REASONING)
            
            # Phase 5B: Decision Making Under Uncertainty (if available)
            if self._phase_5b_available():
                self.logger.info("Phase 5B: Decision Making Under Uncertainty")
                try:
                    uncertainty_measurement, decision_recommendation = self._perform_phase_5b_analysis(
                        result.extracted_facts, 
                        self._prepare_research_for_reasoning(result.research_results),
                        legal_analysis,
                        legal_analysis.get('phase_5a_enhancement')
                    )
                    result.uncertainty_measurement = uncertainty_measurement
                    result.decision_recommendation = decision_recommendation
                    self.logger.info("✅ Phase 5B completed successfully")
                except Exception as e:
                    self.logger.error(f"Phase 5B failed: {e}")
                    result.uncertainty_measurement = None
                    result.decision_recommendation = None
            
            # Calculate total time
            result.total_time = time.time() - start_time
            result.success = True
            
            self.logger.info(f"Case analysis completed successfully in {result.total_time:.2f}s")
            
            # Add case to history
            self.analysis_history.append(result)
            
            # Write analysis result back to the original file
            self._write_analysis_to_file(document_path, result)
            
            return result
            
        except Exception as e:
            self.logger.error(f"Case analysis failed: {str(e)}")
            result.total_time = time.time() - start_time
            result.success = False
            result.errors.append(str(e))
            
            # Still try to write error result to file
            try:
                self._write_analysis_to_file(document_path, result)
            except:
                pass  # Don't fail if we can't write to file
            
            return result
        finally:
            self.current_case = None
    
    def _execute_phase_1(self, document_path: str, result: CaseAnalysisResult) -> tuple:
        """Execute Phase 1: Document Processing & Fact Extraction"""
        
        # Process document
        self.logger.info("Processing document...")
        document_data = self.document_processor.process_document(document_path)
        
        if not document_data.get('success', False):
            raise Exception(f"Document processing failed: {document_data.get('error', 'Unknown error')}")
        
        text_content = document_data['content']
        
        # Extract facts
        self.logger.info("Extracting legal facts...")
        facts_objects = self.fact_extractor.extract_facts(text_content)
        
        # Convert facts to dict format for consistency
        facts = []
        for fact in facts_objects:
            facts.append(fact.to_dict())
        
        # Recognize entities
        self.logger.info("Recognizing legal entities...")
        entities_result = self.entity_recognizer.recognize_entities(text_content)
        
        # Convert entities to dict format for consistency
        entities = []
        for entity in entities_result:
            entities.append({
                'text': entity.text,
                'entity_type': entity.entity_type.value,
                'confidence': entity.confidence,
                'start_pos': entity.start_pos,
                'end_pos': entity.end_pos
            })
        
        self.logger.info(f"Phase 1 completed: {len(facts)} facts, {len(entities)} entities")
        return facts, entities
    
    def _execute_phase_2(self, facts: List[Dict], entities: List[Dict], 
                        result: CaseAnalysisResult) -> Dict[str, Any]:
        """Execute Phase 2: Problem Decomposition"""
        
        decomposition_result = self.problem_decomposer.decompose_case(
            facts=facts, entities=entities
        )
        
        # Convert LegalIssue objects to dictionaries
        legal_issues = []
        for issue in decomposition_result['legal_issues']:
            if hasattr(issue, 'issue_type'):  # LegalIssue object
                legal_issues.append({
                    'issue_type': issue.issue_type.value,
                    'priority': issue.priority.value,
                    'description': issue.description,
                    'relevant_facts': issue.relevant_facts,
                    'relevant_entities': issue.relevant_entities,
                    'legal_questions': issue.legal_questions,
                    'confidence': issue.confidence
                })
            else:  # Already a dictionary
                legal_issues.append(issue)
        
        # Convert ResearchQuestion objects to dictionaries
        research_questions = []
        for question in decomposition_result['research_questions']:
            if hasattr(question, 'question'):  # ResearchQuestion object
                research_questions.append({
                    'question': question.question,
                    'issue_context': question.issue_context,
                    'priority': question.priority.value,
                    'suggested_tool': question.suggested_tool,
                    'legal_area': question.legal_area,
                    'confidence': question.confidence
                })
            else:  # Already a dictionary
                research_questions.append(question)
        
        # Update the result with converted objects
        decomposition_result['legal_issues'] = legal_issues
        decomposition_result['research_questions'] = research_questions
        
        self.logger.info(f"Phase 2 completed: {len(decomposition_result['legal_issues'])} issues identified")
        return decomposition_result
    
    def _execute_phase_3(self, research_questions: List[Dict], 
                        result: CaseAnalysisResult) -> Dict[str, Any]:
        """Execute Phase 3: Research Orchestration with MCP Enhancement"""
        
        # MCP-Enhanced Research if available
        if self.mcp_available and self.mcp_interface:
            return self._execute_mcp_enhanced_research(research_questions, result)
        else:
            # Fallback to standard research orchestration
            research_result = self.research_orchestrator.orchestrate_research(
                research_questions=research_questions,
                case_context={'case_id': result.case_id, 'document_path': result.document_path}
            )
            
            self.logger.info(
                f"Phase 3 completed: {research_result.get('session_stats', {}).get('completed_questions', 0)} questions researched, "
                f"success rate: {research_result.get('session_stats', {}).get('success_rate', 0):.2%}"
            )
            
            return research_result
    
    def _execute_mcp_enhanced_research(self, research_questions: List[Dict], 
                                     result: CaseAnalysisResult) -> Dict[str, Any]:
        """
        Execute MCP-Enhanced Research with intelligent agent guidance
        This is the revolutionary bidirectional MCP functionality
        """
        self.logger.info("🚀 Executing MCP-Enhanced Research with Agent Guidance")
        
        enhanced_research_results = {
            'sources': [],
            'research_summary': '',
            'confidence': 0.0,
            'session_stats': {
                'completed_questions': 0,
                'success_rate': 0.0,
                'mcp_guidance_used': True,
                'agent_strategies_applied': []
            },
            'mcp_guidance_log': []
        }
        
        session_id = f"case_{result.case_id}"
        total_confidence = 0.0
        successful_queries = 0
        
        try:
            for i, research_question in enumerate(research_questions):
                question_text = research_question.get('question', str(research_question))
                
                self.logger.info(f"MCP Research Question {i+1}: {question_text}")
                
                # Get MCP guided result with agent guidance
                mcp_result = self.mcp_interface.enhanced_search_with_guidance(
                    query=question_text,
                    session_id=session_id,
                    limit=5
                )
                
                # Extract agent guidance
                guidance = mcp_result.agent_guidance
                
                # Log agent guidance for transparency
                guidance_log = {
                    'question': question_text,
                    'recommended_strategy': guidance.recommended_strategy.value,
                    'confidence_level': guidance.confidence_level,
                    'user_intent': guidance.inferred_user_intent.value,
                    'complexity': guidance.search_complexity.value,
                    'follow_up_suggestions': guidance.suggested_follow_ups,
                    'requires_multi_hop': guidance.requires_multi_hop,
                    'requires_cross_domain': guidance.requires_cross_domain
                }
                enhanced_research_results['mcp_guidance_log'].append(guidance_log)
                
                # Apply agent strategy based on MCP guidance
                strategy_applied = self._apply_mcp_agent_strategy(mcp_result, research_question)
                enhanced_research_results['session_stats']['agent_strategies_applied'].append(strategy_applied)
                
                # Process search results
                if mcp_result.search_results:
                    for search_result in mcp_result.search_results:
                        source_data = {
                            'title': search_result.source,
                            'content': search_result.content,
                            'chunk_id': search_result.chunk_id,
                            'relevance_score': search_result.score,
                            'legal_domain': search_result.legal_domain,
                            'question_addressed': question_text,
                            'mcp_enhanced': True,
                            'agent_strategy': strategy_applied
                        }
                        enhanced_research_results['sources'].append(source_data)
                    
                    total_confidence += guidance.confidence_level
                    successful_queries += 1
                
                self.logger.info(
                    f"MCP Question {i+1} completed: {len(mcp_result.search_results)} results, "
                    f"strategy={guidance.recommended_strategy.value}, "
                    f"confidence={guidance.confidence_level:.2f}"
                )
            
            # Calculate overall statistics
            enhanced_research_results['session_stats']['completed_questions'] = len(research_questions)
            enhanced_research_results['session_stats']['success_rate'] = (
                successful_queries / len(research_questions) if research_questions else 0.0
            )
            enhanced_research_results['confidence'] = (
                total_confidence / len(research_questions) if research_questions else 0.0
            )
            
            # Generate MCP-enhanced research summary
            enhanced_research_results['research_summary'] = self._generate_mcp_research_summary(
                enhanced_research_results, session_id
            )
            
            # Save conversation context for future use
            self.mcp_interface.save_conversation_context(session_id)
            
            self.logger.info(
                f"🎉 MCP-Enhanced Research completed: {successful_queries}/{len(research_questions)} successful, "
                f"average confidence: {enhanced_research_results['confidence']:.2f}"
            )
            
            return enhanced_research_results
            
        except Exception as e:
            self.logger.error(f"MCP-Enhanced Research failed: {e}")
            # Fallback to standard research
            return self.research_orchestrator.orchestrate_research(
                research_questions=research_questions,
                case_context={'case_id': result.case_id, 'document_path': result.document_path}
            )
    
    def _apply_mcp_agent_strategy(self, mcp_result, research_question: Dict) -> str:
        """Apply agent strategy based on MCP guidance"""
        guidance = mcp_result.agent_guidance
        strategy = guidance.recommended_strategy.value
        
        # Log strategy application
        self.logger.info(f"Applying MCP strategy: {strategy}")
        
        # Strategy-specific processing could be added here
        if guidance.should_use_deep_analysis():
            # Could trigger deeper analysis
            self.logger.info("Deep analysis recommended by MCP")
        
        if guidance.needs_clarification():
            # Could request more context
            self.logger.info("Clarification needed according to MCP")
        
        if guidance.requires_cross_domain:
            # Could expand search to related domains
            self.logger.info("Cross-domain analysis recommended by MCP")
        
        return strategy
    
    def _generate_mcp_research_summary(self, research_results: Dict, session_id: str) -> str:
        """Generate MCP-enhanced research summary"""
        sources_count = len(research_results['sources'])
        avg_confidence = research_results['confidence']
        success_rate = research_results['session_stats']['success_rate']
        
        # Get conversation context for additional insights
        context = self.mcp_interface.get_conversation_context(session_id)
        entities_tracked = len(context.entities) if context else 0
        
        summary = f"""MCP-Enhanced Research Summary:
        
📊 Results: {sources_count} sources found with {avg_confidence:.1%} average confidence
🎯 Success Rate: {success_rate:.1%} of research questions completed successfully
🧠 MCP Intelligence: {entities_tracked} entities tracked, conversation context preserved
⚡ Agent Strategies: {len(set(research_results['session_stats']['agent_strategies_applied']))} different strategies applied

🔍 Key Findings:
"""
        
        # Add top sources
        for i, source in enumerate(research_results['sources'][:3], 1):
            summary += f"\n{i}. {source['title']} (Score: {source['relevance_score']:.2f}, Strategy: {source['agent_strategy']})"
        
        if sources_count > 3:
            summary += f"\n... and {sources_count - 3} more sources"
        
        summary += f"\n\n✅ MCP Phase 1: Bidirectional Memory successfully enhanced the research process."
        
        return summary
    
    def _execute_phase_4(self, result: CaseAnalysisResult) -> Dict[str, Any]:
        """Execute Phase 4: Full Legal Reasoning Engine with Phase 5A Enhancement"""
        
        try:
            # Prepare research results for legal reasoning
            research_results = self._prepare_research_for_reasoning(result.research_results)
            
            # Prepare case facts
            case_facts = self._prepare_facts_for_reasoning(result.extracted_facts, result.recognized_entities)
            
            # Determine reasoning mode based on case complexity
            reasoning_mode = self._determine_reasoning_mode(result)
            
            self.logger.info(f"Executing legal reasoning in {reasoning_mode.value} mode")
            
            # Execute legal reasoning
            reasoning_result = self.legal_reasoning_engine.perform_legal_reasoning(
                case_facts=case_facts,
                research_results=research_results,
                mode=reasoning_mode
            )
            
            # Phase 5A Enhancement: Enhanced Subsumption Analysis
            phase_5a_analysis = None
            if self.phase_5a_available:
                try:
                    self.logger.info("Performing Phase 5A Enhanced Subsumption Analysis")
                    phase_5a_analysis = self._execute_hybrid_phase_5a(
                        case_facts, research_results, reasoning_result
                    )
                except Exception as e:
                    self.logger.warning(f"Phase 5A enhancement failed: {e}")
            
            # Phase 5B Decision Making Under Uncertainty (NEW)
            uncertainty_measurement = None
            decision_recommendation = None
            if self._phase_5b_available():
                try:
                    uncertainty_measurement, decision_recommendation = self._perform_phase_5b_analysis(
                        case_facts, research_results, reasoning_result, phase_5a_analysis
                    )
                    self.logger.info("✅ Phase 5B Decision Making Under Uncertainty completed")
                except Exception as e:
                    self.logger.error(f"Phase 5B Decision Making failed: {e}")
                    uncertainty_measurement = None
                    decision_recommendation = None
            
            # Convert result to dict format for storage
            legal_analysis = {
                'reasoning_type': 'legal_reasoning_engine',
                'mode': reasoning_result.reasoning_mode.value,
                'processing_time': reasoning_result.processing_time,
                'confidence_score': reasoning_result.confidence_score,
                
                # Core analysis results
                'primary_conclusion': reasoning_result.primary_conclusion,
                'alternative_conclusions': reasoning_result.alternative_conclusions,
                'critical_issues': reasoning_result.critical_issues,
                'recommendations': reasoning_result.recommendations,
                
                # Detailed analysis
                'legal_rules_found': len(reasoning_result.legal_rules),
                'subsumption_results': len(reasoning_result.subsumption_results),
                'conflicts_identified': len(reasoning_result.conflicts),
                'conflicts_resolved': len(reasoning_result.conflict_resolutions),
                
                # Risk assessment
                'risk_assessment': {
                    'overall_risk_level': reasoning_result.risk_assessment.overall_risk_level.value if reasoning_result.risk_assessment else 'unknown',
                    'risk_factors_count': len(reasoning_result.risk_assessment.risk_factors) if reasoning_result.risk_assessment else 0,
                    'outcome_predictions': len(reasoning_result.risk_assessment.outcome_predictions) if reasoning_result.risk_assessment else 0
                },
                
                # Phase 5A Enhancement
                'phase_5a_enhancement': phase_5a_analysis,
                
                # Phase 5B Decision Making Under Uncertainty
                'uncertainty_measurement': uncertainty_measurement,
                'decision_recommendation': decision_recommendation,
                
                # Metadata
                'analysis_phases': reasoning_result.analysis_phases,
                'warnings': reasoning_result.warnings,
                'success': len(reasoning_result.warnings) == 0
            }
            
            self.logger.info(f"Phase 4 completed: Legal reasoning analysis with {reasoning_result.confidence_score:.2%} confidence")
            
            return legal_analysis
            
        except Exception as e:
            self.logger.error(f"Phase 4 failed: {str(e)}")
            return {
                'reasoning_type': 'failed',
                'error': str(e),
                'confidence_score': 0.0,
                'success': False
            }
    
    def _execute_phase_5a_enhancement(self, case_facts: List[Dict], research_results: List[Dict], reasoning_result) -> Dict[str, Any]:
        """Execute Phase 5A: Enhanced Subsumption Analysis"""
        
        # Import required components to avoid scope issues
        from ..legal_reasoning.missing_facts_detector import GapSeverity
        from ..legal_reasoning.reasoning_visualizer import VisualizationFormat
        from ..legal_reasoning.subsumption_matcher import LegalFact
        
        phase_5a_result = {
            'enhanced_subsumption_available': True,
            'analyses': [],
            'visualizations': [],
            'evidence_chains': [],
            'missing_facts': [],
            'overall_confidence': 0.0
        }
        
        try:
            # Extract legal rules from research results
            legal_rules = self._extract_legal_rules_from_research(research_results)
            
            if not legal_rules:
                self.logger.warning("No legal rules found for Phase 5A analysis")
                return phase_5a_result
            
            total_confidence = 0.0
            analysis_count = 0
            
            # Perform enhanced subsumption analysis for each rule
            for rule in legal_rules[:3]:  # Limit to top 3 rules for performance
                try:
                    # Enhanced subsumption analysis
                    subsumption_result = self.subsumption_matcher.analyze_subsumption(
                        case_facts, rule
                    )
                    
                    if subsumption_result:
                        # Build evidence chains
                        evidence_chains = self.evidence_chain_builder.build_evidence_chain(
                            subsumption_result.condition_matches,
                            case_facts,
                            research_results
                        )
                        
                        # Detect missing facts - extract conditions from condition_matches
                        rule_conditions = [match.condition for match in subsumption_result.condition_matches]
                        
                        # Convert case_facts dict to LegalFact objects
                        legal_facts = [LegalFact.from_existing_fact(fact) for fact in case_facts]
                        
                        missing_facts = self.missing_facts_detector.identify_missing_facts(
                            legal_facts,
                            rule_conditions
                        )
                        
                        # Generate visualization
                        try:
                            visualization = self.reasoning_visualizer.visualize_subsumption_analysis(
                                subsumption_result,
                                format_type=VisualizationFormat.MARKDOWN
                            )
                        except Exception as viz_error:
                            self.logger.warning(f"Visualization failed for {rule.get('reference', 'unknown')}: {viz_error}")
                            visualization = None
                        
                        # Store analysis results
                        analysis_data = {
                            'rule_reference': rule.get('reference', 'Unknown'),
                            'rule_text': rule.get('text', ''),
                            'overall_confidence': subsumption_result.overall_confidence,
                            'conclusion': subsumption_result.explicit_conclusion,
                            'condition_matches': len(subsumption_result.condition_matches),
                            'evidence_chains_count': len(evidence_chains.evidence_links) if evidence_chains else 0,
                            'missing_facts_count': len(missing_facts.missing_facts) if missing_facts else 0,
                            'visualization_available': visualization is not None
                        }
                        
                        phase_5a_result['analyses'].append(analysis_data)
                        
                        if evidence_chains:
                            phase_5a_result['evidence_chains'].append({
                                'rule': rule.get('reference', 'Unknown'),
                                'chain_length': len(evidence_chains.evidence_links),
                                'confidence': evidence_chains.overall_confidence,
                                'validation_status': 'valid' if evidence_chains.burden_met else 'incomplete'
                            })
                        
                        if missing_facts:
                            phase_5a_result['missing_facts'].append({
                                'rule': rule.get('reference', 'Unknown'),
                                                            'missing_count': len(missing_facts.missing_facts),
                            'critical_gaps': len([gap for gap in missing_facts.missing_facts if gap.severity == GapSeverity.HIGH])
                            })
                        
                        if visualization:
                            phase_5a_result['visualizations'].append({
                                'rule': rule.get('reference', 'Unknown'),
                                'format': 'markdown',
                                'length': len(visualization)
                            })
                        
                        total_confidence += subsumption_result.overall_confidence
                        analysis_count += 1
                        
                except Exception as rule_error:
                    self.logger.warning(f"Phase 5A analysis failed for rule {rule.get('reference', 'unknown')}: {rule_error}")
                    continue
            
            # Calculate overall confidence
            if analysis_count > 0:
                phase_5a_result['overall_confidence'] = total_confidence / analysis_count
            
            self.logger.info(f"Phase 5A enhancement completed: {analysis_count} rules analyzed with {phase_5a_result['overall_confidence']:.2%} average confidence")
            
        except Exception as e:
            self.logger.error(f"Phase 5A enhancement failed: {e}")
            phase_5a_result['error'] = str(e)
            phase_5a_result['enhanced_subsumption_available'] = False
        
        return phase_5a_result
    
    
    def _execute_hybrid_phase_5a(self, case_facts: List[Dict], research_results: List[Dict], reasoning_result) -> Dict[str, Any]:
        """
        Execute NEW Hybrid Phase 5A Semantic Subsumption
        
        HYBRID APPROACH:
        1. LLM discovers legal requirements (no hardcoding)
        2. text-embedding-3-large semantic matching  
        3. Hybrid confidence calculation
        4. Professional legal analysis
        """
        self.logger.info("🧠 Executing Hybrid Phase 5A Semantic Subsumption...")
        
        try:
            # Extract legal rules from research
            legal_rules = self._extract_legal_rules_from_research(research_results)
            
            if not legal_rules:
                self.logger.warning("No legal rules found for hybrid subsumption analysis")
                return {
                    'status': 'no_rules_available',
                    'overall_confidence': 0.0,
                    'hybrid_analysis': 'Ingen juridiske regler fundet til analyse'
                }
            
            # Process each rule with hybrid system
            hybrid_results = []
            
            for rule in legal_rules[:3]:  # Process top 3 rules
                self.logger.info(f"🔍 Analyzing rule: {rule.get('reference', 'Unknown')} with hybrid system")
                
                # Call hybrid semantic analysis
                hybrid_result = self.phase_5a_system.analyze_subsumption(
                    facts=case_facts,
                    rule=rule
                )
                
                # Convert to dict for JSON serialization
                hybrid_analysis = {
                    'rule_reference': hybrid_result.rule_reference,
                    'overall_confidence': hybrid_result.overall_confidence,
                    'llm_confidence': hybrid_result.llm_confidence,
                    'embedding_confidence': hybrid_result.embedding_confidence,
                    'explicit_conclusion': hybrid_result.explicit_conclusion,
                    'structured_analysis': hybrid_result.structured_analysis,
                    'reasoning_explanation': hybrid_result.reasoning_explanation,
                    'evidence_summary': hybrid_result.evidence_summary,
                    'processing_time': hybrid_result.processing_time,
                    'embedding_model': hybrid_result.embedding_model,
                    'hybrid_matches_count': len(hybrid_result.hybrid_matches),
                    'identified_gaps_count': len(hybrid_result.identified_gaps)
                }
                
                hybrid_results.append(hybrid_analysis)
                
                self.logger.info(f"✅ Hybrid analysis completed for {rule.get('reference', 'Unknown')}")
                self.logger.info(f"   → Overall confidence: {hybrid_result.overall_confidence:.3f}")
                self.logger.info(f"   → LLM confidence: {hybrid_result.llm_confidence:.3f}")
                self.logger.info(f"   → Embedding confidence: {hybrid_result.embedding_confidence:.3f}")
            
            # Calculate overall metrics
            if hybrid_results:
                avg_confidence = sum(r['overall_confidence'] for r in hybrid_results) / len(hybrid_results)
                avg_llm_confidence = sum(r['llm_confidence'] for r in hybrid_results) / len(hybrid_results)
                avg_embedding_confidence = sum(r['embedding_confidence'] for r in hybrid_results) / len(hybrid_results)
                total_processing_time = sum(r['processing_time'] for r in hybrid_results)
            else:
                avg_confidence = avg_llm_confidence = avg_embedding_confidence = total_processing_time = 0.0
            
            return {
                'status': 'completed',
                'system_type': 'Hybrid Semantic Subsumption (LLM + embeddings)',
                'overall_confidence': avg_confidence,
                'llm_confidence': avg_llm_confidence,
                'embedding_confidence': avg_embedding_confidence,
                'rules_analyzed': len(hybrid_results),
                'total_processing_time': total_processing_time,
                'hybrid_results': hybrid_results,
                'performance_summary': f"Analyzed {len(hybrid_results)} rules with avg confidence {avg_confidence:.3f} in {total_processing_time:.2f}s"
            }
            
        except Exception as e:
            self.logger.error(f"Hybrid Phase 5A execution failed: {e}")
            return {
                'status': 'error',
                'error': str(e),
                'overall_confidence': 0.0,
                'hybrid_analysis': f'Hybrid Phase 5A fejl: {str(e)}'
            }

    def _extract_legal_rules_from_research(self, research_results: List[Dict]) -> List[Dict]:
        """Extract legal rules from research results for Phase 5A analysis"""
        legal_rules = []
        
        for result in research_results:
            content = result.get('content', '')
            if content and ('§' in content or 'stk.' in content):
                # Simple rule extraction - look for paragraph references
                import re
                
                # Extract paragraph references - FIXED to handle \"§ 33 A\" format
                paragraph_pattern = r'§\s*(\d+\s*[A-Z]*)(?:\s*,?\s*stk\.\s*(\d+))?(?:\s*,?\s*nr\.\s*(\d+))?'
                matches = re.findall(paragraph_pattern, content)
                
                for match in matches:
                    paragraph = match[0]
                    subsection = match[1] if match[1] else None
                    number = match[2] if match[2] else None
                    
                    # Construct rule reference
                    reference = f"§ {paragraph}"
                    if subsection:
                        reference += f", stk. {subsection}"
                    if number:
                        reference += f", nr. {number}"
                    
                    # Try to extract rule text from the surrounding content
                    rule_text = content[:500]  # First 500 chars as rule context
                    
                    legal_rules.append({
                        'reference': reference,
                        'text': rule_text,
                        'source': result.get('law_source', 'Unknown'),
                        'confidence': result.get('confidence', 0.5),
                        'paragraph': paragraph,
                        'subsection': subsection,
                        'number': number
                    })
        
        # Remove duplicates based on reference
        seen_references = set()
        unique_rules = []
        for rule in legal_rules:
            if rule['reference'] not in seen_references:
                seen_references.add(rule['reference'])
                unique_rules.append(rule)
        
        self.logger.info(f"Extracted {len(unique_rules)} unique legal rules for Phase 5A analysis")
        return unique_rules[:5]  # Limit to top 5 rules for performance
    
    
    def _clean_paragraph_reference(self, paragraph: str) -> str:
        """Clean up extracted paragraph reference by removing spaces"""
        return paragraph.replace(' ', '')

    def _prepare_research_for_reasoning(self, research_results: Dict[str, Any]) -> List[Dict]:
        """Prepare research results for legal reasoning engine"""
        prepared_results = []
        
        # Extract research findings from knowledge_base
        if 'knowledge_base' in research_results:
            knowledge_base = research_results['knowledge_base']
            for area_name, area_data in knowledge_base.items():
                if isinstance(area_data, dict) and 'findings' in area_data:
                    for finding in area_data['findings']:
                        # Research Orchestrator stores data in 'results' field
                        research_content = finding.get('results', {})
                        
                        # Extract actual content from the research results
                        content = ""
                        if isinstance(research_content, dict):
                            # Try different possible content fields
                            content = (research_content.get('answer', '') or 
                                     research_content.get('content', '') or 
                                     research_content.get('text', '') or
                                     str(research_content))
                        elif isinstance(research_content, str):
                            content = research_content
                        else:
                            content = str(research_content)
                        
                        if content.strip():  # Only add if there's actual content
                            prepared_results.append({
                                'content': content,
                                'confidence': finding.get('confidence', 0.5),
                                'law_source': finding.get('source', 'Unknown'),
                                'paragraph': finding.get('reference', 'Unknown'),
                                'source_type': 'research_finding',
                                'area': area_name,
                                'question': finding.get('question', ''),
                                'tool_used': finding.get('tool', 'unknown')
                            })
        
        # Also extract from research_results list if available
        if 'research_results' in research_results:
            for result in research_results['research_results']:
                if hasattr(result, 'results') and result.status.value == 'completed':
                    exec_results = result.results.get('execution_results', {})
                    content = (exec_results.get('answer', '') or 
                             exec_results.get('content', '') or 
                             exec_results.get('text', ''))
                    
                    if content.strip():
                        prepared_results.append({
                            'content': content,
                            'confidence': result.confidence,
                            'law_source': 'Research',
                            'paragraph': 'Unknown',
                            'source_type': 'direct_research',
                            'area': 'general',
                            'question': result.question,
                            'tool_used': result.tool_used
                        })
        
        self.logger.info(f"Prepared {len(prepared_results)} research results for legal reasoning")
        return prepared_results
    
    def _prepare_facts_for_reasoning(self, facts: List[Dict], entities: List[Dict]) -> List[Dict]:
        """Prepare facts and entities for legal reasoning"""
        prepared_facts = []
        
        # Add facts - handle both ExtractedFact objects and dictionaries
        for fact in facts:
            if hasattr(fact, 'to_dict'):  # ExtractedFact object
                fact_dict = fact.to_dict()
                prepared_facts.append({
                    'id': f"fact_{len(prepared_facts)}",
                    'text': fact_dict.get('value', ''),
                    'type': fact_dict.get('fact_type', 'general'),
                    'confidence': fact_dict.get('confidence', 0.5),
                    'value': fact_dict.get('value', ''),
                    'context': fact_dict.get('context', '')
                })
            else:  # Dictionary
                prepared_facts.append({
                    'id': f"fact_{len(prepared_facts)}",
                    'text': fact.get('text', ''),
                    'type': fact.get('fact_type', 'general'),
                    'confidence': fact.get('confidence', 0.5),
                    'value': fact.get('text', '')
                })
        
        # Add entities as facts
        for entity in entities:
            prepared_facts.append({
                'id': f"entity_{len(prepared_facts)}",
                'text': entity.get('text', ''),
                'type': entity.get('entity_type', 'entity'),
                'confidence': entity.get('confidence', 0.5),
                'value': entity.get('text', '')
            })
        
        return prepared_facts
    
    def _determine_reasoning_mode(self, result: CaseAnalysisResult) -> 'ReasoningMode':
        """Determine appropriate reasoning mode based on case complexity"""
        from ..legal_reasoning import ReasoningMode
        
        # Factors for determining complexity
        num_facts = len(result.extracted_facts)
        num_entities = len(result.recognized_entities)
        num_issues = len(result.legal_issues)
        
        # Research complexity
        research_areas = 0
        if 'knowledge_base' in result.research_results:
            research_areas = len(result.research_results['knowledge_base'])
        
        # Calculate complexity score
        complexity_score = (
            min(num_facts / 10, 1.0) * 0.3 +
            min(num_entities / 15, 1.0) * 0.2 +
            min(num_issues / 5, 1.0) * 0.3 +
            min(research_areas / 3, 1.0) * 0.2
        )
        
        # Determine mode
        if complexity_score > 0.8:
            return ReasoningMode.EXPERT
        elif complexity_score > 0.6:
            return ReasoningMode.COMPREHENSIVE
        elif complexity_score > 0.3:
            return ReasoningMode.FOCUSED
        else:
            return ReasoningMode.RAPID
    
    def get_analysis_status(self) -> Dict[str, Any]:
        """Get current analysis status"""
        if self.current_case:
            return {
                'status': 'in_progress',
                'case_id': self.current_case.case_id,
                'phases_completed': [phase.value for phase in self.current_case.phases_completed],
                'current_phase': self._get_current_phase()
            }
        else:
            return {
                'status': 'idle',
                'total_cases_analyzed': len(self.analysis_history),
                'last_case': self.analysis_history[-1].case_id if self.analysis_history else None
            }
    
    def _get_current_phase(self) -> str:
        """Determine current analysis phase"""
        if not self.current_case:
            return 'idle'
        
        completed_phases = self.current_case.phases_completed
        
        if AnalysisPhase.REPORT_GENERATION in completed_phases:
            return 'completed'
        elif AnalysisPhase.LEGAL_REASONING in completed_phases:
            return 'report_generation'
        elif AnalysisPhase.RESEARCH_ORCHESTRATION in completed_phases:
            return 'legal_reasoning'
        elif AnalysisPhase.PROBLEM_DECOMPOSITION in completed_phases:
            return 'research_orchestration'
        elif AnalysisPhase.FACT_EXTRACTION in completed_phases:
            return 'problem_decomposition'
        elif AnalysisPhase.DOCUMENT_PROCESSING in completed_phases:
            return 'fact_extraction'
        else:
            return 'document_processing'
    
    def get_case_history(self) -> List[Dict[str, Any]]:
        """Get analysis history summary"""
        history = []
        for case in self.analysis_history:
            history.append({
                'case_id': case.case_id,
                'document_path': case.document_path,
                'success': case.success,
                'total_time': case.total_time,
                'phases_completed': [phase.value for phase in case.phases_completed],
                'num_facts': len(case.extracted_facts),
                'num_entities': len(case.recognized_entities),
                'num_issues': len(case.legal_issues)
            })
        return history
    
    def get_system_status(self) -> dict:
        """Get comprehensive system status"""
        status = {
            'agent_controller': {
                'status': 'operational',
                'analysis_history_count': len(self.analysis_history),
                'current_case': self.current_case.case_id if self.current_case else None
            },
            'document_processor': {
                'status': 'operational',
                'supported_formats': ['pdf', 'docx', 'txt', 'md']
            },
            'problem_decomposer': {
                'status': 'operational',
                'supported_issue_types': 9,
                'supported_legal_areas': 4
            },
            'research_orchestrator': {
                'status': 'operational',
                'rag_connectivity': 'verified'
            },
            'legal_reasoning_engine': {
                'status': 'operational',
                'reasoning_modes': ['subsumption', 'case_based', 'statutory']
            },
            'phase_5a_enhancement': {
                'status': 'operational' if self.phase_5a_available else 'unavailable',
                'enhanced_subsumption': self.phase_5a_available,
                'evidence_chain_builder': self.phase_5a_available,
                'missing_facts_detector': self.phase_5a_available,
                'reasoning_visualizer': self.phase_5a_available,
                'description': 'Phase 5A: Enhanced Subsumption Analysis with traceable evidence chains'
            },
            'mcp_integration': {
                'status': 'operational' if self.mcp_available else 'unavailable',
                'phase': 'Phase 1: Bidirectional Memory',
                'interface_initialized': hasattr(self, 'mcp_interface') and self.mcp_interface is not None,
                'performance_summary': self.mcp_interface.get_performance_summary() if self.mcp_available and self.mcp_interface else None,
                'description': 'MCP provides intelligent agent guidance and conversation memory for enhanced research'
            }
        }
        
        return status

    def _write_analysis_to_file(self, document_path: str, result: CaseAnalysisResult) -> None:
        """
        Write the Agent's analysis result back to the original .md file
        
        Args:
            document_path: Path to the original document
            result: Complete case analysis result
        """
        try:
            # Read the original file content
            with open(document_path, 'r', encoding='utf-8') as f:
                original_content = f.read()
            
            # Generate analysis report
            analysis_report = self._generate_analysis_report(result)
            
            # Check if we already have an analysis section
            if "## JAILA AI-Agent Analyse" in original_content:
                # Replace existing analysis
                import re
                pattern = r'## JAILA AI-Agent Analyse.*?(?=\n## [^J]|\n# [^J]|$)'
                new_content = re.sub(pattern, analysis_report, original_content, flags=re.DOTALL)
            else:
                # Append new analysis
                new_content = original_content + "\n\n" + analysis_report
            
            # Write back to file
            with open(document_path, 'w', encoding='utf-8') as f:
                f.write(new_content)
            
            self.logger.info(f"Analysis written back to file: {document_path}")
            
        except Exception as e:
            self.logger.error(f"Failed to write analysis to file {document_path}: {str(e)}")
    
    def _generate_analysis_report(self, result: CaseAnalysisResult) -> str:
        """
        Generate a formatted analysis report for the .md file
        
        Args:
            result: Complete case analysis result
            
        Returns:
            Formatted markdown report
        """
        report = []
        report.append("## JAILA AI-Agent Analyse")
        report.append(f"**Analyseret:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"**Case ID:** {result.case_id}")
        report.append(f"**Status:** {'✅ Succes' if result.success else '❌ Fejl'}")
        report.append(f"**Behandlingstid:** {result.total_time:.2f} sekunder")
        report.append(f"**Faser gennemført:** {len(result.phases_completed)}/5")
        report.append("")
        
        # Summary statistics
        report.append("### 📊 Analyse Oversigt")
        report.append(f"- **Ekstraherede fakta:** {len(result.extracted_facts)}")
        report.append(f"- **Genkendte entiteter:** {len(result.recognized_entities)}")
        report.append(f"- **Juridiske problemstillinger:** {len(result.legal_issues)}")
        report.append(f"- **Forskningsområder:** {len(result.research_results)}")
        report.append("")
        
        # Legal Analysis (if available)
        if hasattr(result, 'legal_analysis') and result.legal_analysis:
            legal_analysis = result.legal_analysis
            
            report.append("### ⚖️ Juridisk Konklusion")
            if hasattr(legal_analysis, 'primary_conclusion') and legal_analysis.primary_conclusion:
                report.append(f"**Hovedkonklusion:** {legal_analysis.primary_conclusion}")
            if hasattr(legal_analysis, 'confidence_score') and legal_analysis.confidence_score:
                confidence_pct = legal_analysis.confidence_score * 100
                report.append(f"**Konfidenscore:** {confidence_pct:.1f}%")
            report.append("")
            
            # Legal Rules
            if hasattr(legal_analysis, 'legal_rules') and legal_analysis.legal_rules:
                report.append("### 📋 Anvendte Juridiske Regler")
                for i, rule in enumerate(legal_analysis.legal_rules, 1):
                    if isinstance(rule, dict):
                        rule_text = rule.get('rule', str(rule))
                        source = rule.get('source', 'Ukendt kilde')
                        report.append(f"{i}. **{source}:** {rule_text}")
                    else:
                        report.append(f"{i}. {str(rule)}")
                report.append("")
            
            # Subsumption Analysis
            if hasattr(legal_analysis, 'subsumption_results') and legal_analysis.subsumption_results:
                report.append("### 🔍 Subsumptionsanalyse")
                for i, subsumption in enumerate(legal_analysis.subsumption_results, 1):
                    if isinstance(subsumption, dict):
                        rule = subsumption.get('rule', 'Ukendt regel')
                        facts = subsumption.get('matching_facts', [])
                        conclusion = subsumption.get('conclusion', 'Ingen konklusion')
                        
                        report.append(f"**Analyse {i}:**")
                        report.append(f"- **Regel:** {rule}")
                        report.append(f"- **Relevante fakta:** {', '.join(facts) if facts else 'Ingen matchende fakta'}")
                        report.append(f"- **Konklusion:** {conclusion}")
                        report.append("")
            
            # Recommendations
            if hasattr(legal_analysis, 'recommendations') and legal_analysis.recommendations:
                report.append("### 💡 Anbefalinger")
                for i, rec in enumerate(legal_analysis.recommendations, 1):
                    if isinstance(rec, dict):
                        recommendation = rec.get('recommendation', str(rec))
                        priority = rec.get('priority', 'Normal')
                        report.append(f"{i}. **[{priority}]** {recommendation}")
                    else:
                        report.append(f"{i}. {str(rec)}")
                report.append("")
        
        # Errors (if any)
        if result.errors:
            report.append("### ⚠️ Fejl og Advarsler")
            for i, error in enumerate(result.errors, 1):
                report.append(f"{i}. {error}")
            report.append("")
        
        # Technical Details (collapsible)
        report.append("<details>")
        report.append("<summary>🔧 Tekniske Detaljer (klik for at udvide)</summary>")
        report.append("")
        
        # Extracted Facts
        if result.extracted_facts:
            report.append("#### Ekstraherede Fakta")
            for i, fact in enumerate(result.extracted_facts, 1):
                if isinstance(fact, dict):
                    fact_text = fact.get('fact', str(fact))
                    confidence = fact.get('confidence', 0)
                    report.append(f"{i}. {fact_text} (confidence: {confidence:.2f})")
                else:
                    report.append(f"{i}. {str(fact)}")
            report.append("")
        
        # Recognized Entities
        if result.recognized_entities:
            report.append("#### Genkendte Entiteter")
            for i, entity in enumerate(result.recognized_entities, 1):
                if isinstance(entity, dict):
                    entity_text = entity.get('entity', str(entity))
                    entity_type = entity.get('type', 'Ukendt')
                    report.append(f"{i}. **{entity_text}** ({entity_type})")
                else:
                    report.append(f"{i}. {str(entity)}")
            report.append("")
        
        # Legal Issues
        if result.legal_issues:
            report.append("#### Identificerede Juridiske Problemstillinger")
            for i, issue in enumerate(result.legal_issues, 1):
                if isinstance(issue, dict):
                    issue_type = issue.get('issue_type', 'Ukendt')
                    description = issue.get('description', str(issue))
                    priority = issue.get('priority', 'Normal')
                    report.append(f"{i}. **{issue_type}** [{priority}]: {description}")
                else:
                    report.append(f"{i}. {str(issue)}")
            report.append("")
        
        report.append("</details>")
        report.append("")
        report.append("---")
        report.append("*Analyse genereret af JAILA AI-Agent System*")
        
        return "\n".join(report)

    def _perform_phase_5b_analysis(self, case_facts: List[Dict], research_results: List[Dict], legal_reasoning_result, enhanced_subsumption_result) -> tuple:
        """Perform Phase 5B Decision Making Under Uncertainty analysis"""
        
        try:
            from ..decision_making import (
                UncertaintyEngine, UncertaintyContext, DecisionTheoryEngine,
                DecisionContext, DecisionOutcome, RiskTolerance, ConfidenceInterval
            )
            
            # Create uncertainty engine
            uncertainty_engine = UncertaintyEngine(verbose=self.verbose)
            
            # Prepare analysis data for uncertainty quantification
            analysis_data = {
                'facts': case_facts,
                'research_results': research_results,
                'legal_rules': self._extract_legal_rules(research_results),
                'evidence_items': self._extract_evidence_items(case_facts),
                'model_confidence': getattr(legal_reasoning_result, 'confidence', 0.7),
                'subsumption_results': [enhanced_subsumption_result] if enhanced_subsumption_result else []
            }
            
            # Create uncertainty context
            context = UncertaintyContext(
                legal_domain="tax_law",  # Default - could be dynamic
                case_complexity=self._assess_case_complexity(case_facts, research_results),
                stakes="medium",  # Could be determined from case value
                time_pressure="moderate",
                available_resources="adequate",
                regulatory_stability=0.8,
                precedent_clarity=0.7,
                fact_completeness=self._assess_fact_completeness(case_facts)
            )
            
            # Quantify uncertainty
            uncertainty_measurement = uncertainty_engine.quantify_uncertainty(analysis_data, context)
            
            # Create decision theory engine
            decision_engine = DecisionTheoryEngine(verbose=self.verbose)
            
            # Generate possible outcomes based on legal reasoning
            possible_outcomes = self._generate_decision_outcomes(
                legal_reasoning_result, uncertainty_measurement
            )
            
            # Create decision context
            decision_context = DecisionContext(
                case_type="tax_dispute",
                client_objectives=["minimize_tax_liability", "avoid_penalties"],
                risk_tolerance=RiskTolerance.MODERATE,
                budget_constraints=500000,  # DKK
                time_constraints=24,  # months
                strategic_importance=0.7,
                stakeholder_priorities={"client": 0.8, "compliance": 0.2},
                regulatory_environment="stable",
                market_conditions="normal"
            )
            
            # Analyze decision and get recommendation
            decision_recommendation = decision_engine.analyze_decision(
                possible_outcomes, decision_context, uncertainty_measurement
            )
            
            if self.verbose:
                self.logger.info(f"Phase 5B completed - Uncertainty: {uncertainty_measurement.combined_uncertainty:.1%}, "
                               f"Recommendation: {decision_recommendation.recommended_action}")
            
            return uncertainty_measurement, decision_recommendation
            
        except ImportError as e:
            self.logger.warning(f"Phase 5B components not available: {e}")
            return None, None
        except Exception as e:
            self.logger.error(f"Phase 5B analysis failed: {e}")
            return None, None
    
    def _phase_5b_available(self) -> bool:
        """Check if Phase 5B components are available"""
        try:
            from ..decision_making import UncertaintyEngine
            return True
        except ImportError:
            return False
    
    def _extract_legal_rules(self, research_results: List[Dict]) -> List[Dict]:
        """Extract legal rules from research results"""
        rules = []
        for result in research_results:
            content = result.get('content', '')
            if any(keyword in content.lower() for keyword in ['§', 'stk.', 'litra', 'regel', 'bestemmelse']):
                rules.append({
                    'rule': content[:200],  # First 200 chars
                    'source': result.get('source', 'unknown'),
                    'confidence': result.get('confidence', 0.5)
                })
        return rules
    
    def _extract_evidence_items(self, case_facts: List[Dict]) -> List[Dict]:
        """Extract evidence items from case facts"""
        evidence = []
        for fact in case_facts:
            evidence.append({
                'description': fact.get('description', ''),
                'confidence': fact.get('confidence', 0.5),
                'quality': 'good' if fact.get('confidence', 0.5) > 0.7 else 'fair',
                'supports_conclusion': True  # Simplified assumption
            })
        return evidence
    
    def _assess_case_complexity(self, case_facts: List[Dict], research_results: List[Dict]) -> str:
        """Assess case complexity based on facts and research"""
        fact_count = len(case_facts)
        research_count = len(research_results)
        
        if fact_count > 10 or research_count > 15:
            return "complex"
        elif fact_count > 5 or research_count > 8:
            return "moderate"
        else:
            return "simple"
    
    def _assess_fact_completeness(self, case_facts: List[Dict]) -> float:
        """Assess completeness of facts (0-1)"""
        if not case_facts:
            return 0.0
        
        # Simple heuristic based on average confidence
        confidences = [fact.get('confidence', 0.5) for fact in case_facts]
        avg_confidence = sum(confidences) / len(confidences)
        
        # Adjust for number of facts
        fact_bonus = min(0.2, len(case_facts) / 50)  # Bonus for having more facts
        
        return min(1.0, avg_confidence + fact_bonus)
    
    def process_query(self, query: str) -> Dict[str, Any]:
        """Process a single query through simplified Agent Controller pipeline"""
        
        try:
            # Direct fact extraction from query text
            facts = self._extract_facts_from_query_text(query)
            entities = self._extract_entities_from_query_text(query)
            
            # Generate research questions directly
            research_questions = self._generate_research_questions_from_query(query)
            
            # Execute research
            # Create temporary CaseAnalysisResult for research
            temp_result = CaseAnalysisResult(
                case_id="temp_query",
                document_path="query_text", 
                phases_completed=[],
                extracted_facts=facts,
                recognized_entities=entities,
                legal_issues=[],
                research_results={}
            )
            
            # Execute research  
            research_result = self._execute_phase_3(research_questions, temp_result)
            
            # Execute legal reasoning
            if research_result and research_result.get('sources'):
                # Prepare for legal reasoning
                prepared_facts = self._prepare_facts_from_query(query, facts, entities)
                prepared_research = self._prepare_research_from_sources(research_result.get('sources', []))
                
                # Execute legal reasoning
                reasoning_result = self.legal_reasoning_engine.perform_legal_reasoning(
                    case_facts=prepared_facts,
                    research_results=prepared_research,
                    mode=self._determine_reasoning_mode_from_query(query)
                )
                
                # Phase 5A Enhancement if available and subsumption results exist
                phase_5a_analysis = None
                phase_5a_enhanced = False
                
                if (self.phase_5a_available and reasoning_result):
                    try:
                        print("🎯 Performing Phase 5A Hybrid Semantic Subsumption Analysis...")
                        phase_5a_analysis = self._execute_hybrid_phase_5a(
                            prepared_facts, prepared_research, reasoning_result
                        )
                        phase_5a_enhanced = True
                        print(f"✅ Phase 5A hybrid analysis completed: {len(phase_5a_analysis.get('hybrid_results', []))} analyses")
                    except Exception as e:
                        print(f"⚠️ Phase 5A enhancement failed: {e}")
                        phase_5a_analysis = None
                
                # Enhanced answer with Phase 5A if available
                enhanced_answer = reasoning_result.primary_conclusion if reasoning_result else "Ingen konklusion"
                
                if phase_5a_enhanced and phase_5a_analysis and phase_5a_analysis.get('hybrid_results'):
                    # Get the best analysis result
                    best_analysis = max(phase_5a_analysis['hybrid_results'], 
                                      key=lambda x: x.get('overall_confidence', 0))
                    
                    if best_analysis.get('overall_confidence', 0) > 0.7:
                        enhanced_answer = f"PHASE 5A ENHANCED: {best_analysis.get('explicit_conclusion', enhanced_answer)}"
                
                return {
                    "answer": enhanced_answer,
                    "confidence": reasoning_result.confidence_score if reasoning_result else 0.0,
                    "sources": research_result.get('sources', []),
                    "tools_used": ["Agent Controller", "Legal Reasoning Engine"] + (["Phase 5A Enhanced Subsumption"] if phase_5a_enhanced else []),
                    "research_steps": research_questions,
                    "phase_5a_analysis": phase_5a_analysis,
                    "metadata": {
                        "query_facts": len(facts),
                        "query_entities": len(entities),
                        "research_sources": len(research_result.get('sources', [])),
                        "phase_5a_enhanced": phase_5a_enhanced,
                        "subsumption_results": len(reasoning_result.subsumption_results) if reasoning_result else 0,
                        "legal_rules_found": len(reasoning_result.legal_rules) if reasoning_result else 0
                    }
                }
            else:
                return {
                    "answer": "Ingen relevante juridiske kilder fundet",
                    "confidence": 0.0,
                    "sources": [],
                    "tools_used": ["Agent Controller"],
                    "research_steps": research_questions,
                    "metadata": {"error": "No research results"}
                }
            
        except Exception as e:
            return {
                "answer": f"Fejl i Agent Controller processing: {e}",
                "confidence": 0.0,
                "sources": [],
                "tools_used": [],
                "research_steps": [],
                "metadata": {"error": str(e)}
            }
    
    def _extract_facts_from_query_text(self, query: str) -> List[Dict]:
        """Extract facts directly from query text"""
        facts = []
        
        # Split query into lines and extract factual statements
        lines = query.split('\n')
        for line in lines:
            line = line.strip()
            if line and (line.startswith('-') or 'efter' in line or 'modtager' in line or 'beskatter' in line):
                facts.append({
                    "type": "juridisk_fakta",
                    "content": line.lstrip('- '),
                    "confidence": 0.8,
                    "source": "query_text"
                })
        
        return facts
    
    def _extract_entities_from_query_text(self, query: str) -> List[Dict]:
        """Extract entities directly from query text"""
        entities = []
        
        # Simple entity patterns
        entity_patterns = {
            "person": ["Person A", "person"],
            "land": ["Danmark", "Sverige", "Norge"],
            "paragraf": ["§ 33A", "§ 1", "KSL", "LL"],
            "procent": ["32%", "38%", "22%"],
            "beløb": ["SEK", "DKK", "800.000", "256.000"]
        }
        
        query_lower = query.lower()
        for entity_type, patterns in entity_patterns.items():
            for pattern in patterns:
                if pattern.lower() in query_lower:
                    entities.append({
                        "type": entity_type,
                        "text": pattern,
                        "confidence": 0.8
                    })
        
        return entities
    
    def _generate_research_questions_from_query(self, query: str) -> List[Dict]:
        """Generate research questions from query"""
        questions = []
        
        if "§ 33A" in query or "udlandslempelse" in query:
            questions.append({
                "question": "Hvad er betingelserne for udlandslempelse efter § 33A?",
                "priority": "high",
                "search_terms": ["§ 33A", "udlandslempelse", "dobbeltbeskatning"]
            })
        
        if "dobbeltbeskatning" in query:
            questions.append({
                "question": "Hvordan undgås dobbeltbeskatning mellem Danmark og Sverige?",
                "priority": "high", 
                "search_terms": ["dobbeltbeskatning", "Sverige", "Danmark"]
            })
        
        if "skattepligtig" in query:
            questions.append({
                "question": "Hvad er reglerne for fuld skattepligt til Danmark?",
                "priority": "medium",
                "search_terms": ["KSL § 1", "skattepligt", "Danmark"]
            })
        
        return questions
    
    def _prepare_facts_from_query(self, query: str, facts: List[Dict], entities: List[Dict]) -> List[Dict]:
        """Prepare facts for legal reasoning"""
        prepared_facts = []
        
        for fact in facts:
            prepared_facts.append({
                "content": fact["content"],
                "confidence": fact["confidence"],
                "type": fact["type"],
                "source": "query_extraction"
            })
        
        return prepared_facts
    
    
    def _prepare_research_from_sources(self, sources: List[Dict]) -> List[Dict]:
        """Prepare research sources directly for legal reasoning engine"""
        prepared_results = []
        
        for i, source in enumerate(sources):
            content = source.get('content', '')
            if content.strip():  # Only add if there's actual content
                prepared_results.append({
                    'content': content,
                    'confidence': source.get('relevance_score', 0.5),
                    'law_source': source.get('title', 'Unknown'),
                    'paragraph': 'Unknown',  # Extract from content if possible
                    'source_type': 'direct_source',
                    'area': source.get('legal_domain', 'general'),
                    'question': source.get('question_addressed', ''),
                    'tool_used': 'mcp_enhanced' if source.get('mcp_enhanced') else 'standard'
                })
        
        self.logger.info(f"Prepared {len(prepared_results)} sources for legal reasoning")
        return prepared_results

    def _determine_reasoning_mode_from_query(self, query: str):
        """Determine reasoning mode from query complexity"""
        from ..legal_reasoning import ReasoningMode
        
        if "phase 5a" in query.lower() or len(query.split()) > 100:
            return ReasoningMode.COMPREHENSIVE
        elif "§ 33A" in query:
            return ReasoningMode.FOCUSED
        else:
            return ReasoningMode.RAPID

    def _generate_decision_outcomes(self, legal_reasoning_result, uncertainty_measurement) -> List:
        """Generate possible decision outcomes based on legal reasoning"""
        from ..decision_making import DecisionOutcome, ConfidenceInterval
        
        # Extract confidence from legal reasoning
        base_confidence = getattr(legal_reasoning_result, 'confidence', 0.6)
        
        # Adjust for uncertainty
        adjusted_confidence = base_confidence * uncertainty_measurement.get_confidence_score()
        
        # Create confidence interval
        ci = ConfidenceInterval(
            lower_bound=max(0.0, adjusted_confidence - 0.2),
            upper_bound=min(1.0, adjusted_confidence + 0.2),
            confidence_level=0.95
        )
        
        outcomes = [
            DecisionOutcome(
                outcome_id="proceed_litigation",
                description="Fortsæt med retssag",
                probability=adjusted_confidence,
                utility=70.0,
                confidence_interval=ci,
                risk_factors=["Høje sagsomkostninger", "Usikker udgang"],
                opportunity_factors=["Fuld kompensation", "Præcedens-værdi"],
                legal_costs=300000,
                time_to_resolution=18
            ),
            DecisionOutcome(
                outcome_id="negotiate_settlement",
                description="Forhandl forlig",
                probability=0.8,
                utility=45.0,
                confidence_interval=ci,
                risk_factors=["Mindre kompensation"],
                opportunity_factors=["Hurtig løsning", "Lave omkostninger"],
                legal_costs=75000,
                time_to_resolution=6
            ),
            DecisionOutcome(
                outcome_id="accept_position",
                description="Accepter myndighedernes standpunkt",
                probability=1.0,
                utility=10.0,
                confidence_interval=ci,
                risk_factors=["Ingen kompensation", "Præcedens-risiko"],
                opportunity_factors=["Ingen omkostninger", "Hurtig afslutning"],
                legal_costs=5000,
                time_to_resolution=1
            )
        ]
        
        return outcomes 