"""
Tool Selector - Intelligent selection af RAG tools baseret på query intent
Implementerer ReAct pattern beslutningslogik
"""

import re
import logging
from typing import Dict, List, Any, Optional, Tuple
from enum import Enum
from .rag_adapter import RAGResult

class QueryIntent(Enum):
    """Query intent classifications"""
    PRECISE_LOOKUP = "precise_lookup"          # § references, specific terms
    RESEARCH_EXPLORATION = "research_exploration"  # Complex questions, praksis
    CROSS_LAW_COORDINATION = "cross_law_coordination"  # Multiple laws, coordination
    LEGAL_ANALYSIS = "legal_analysis"         # Reasoning, interpretation
    FACT_VERIFICATION = "fact_verification"   # Verify claims, check sources

class ToolSelector:
    """
    Intelligent tool selection for RAG operations
    Implementerer agent beslutningslogik
    """
    
    def __init__(self, rag_adapter):
        self.rag_adapter = rag_adapter
        self.logger = logging.getLogger(__name__)
        
        # Intent detection patterns
        self.intent_patterns = {
            QueryIntent.PRECISE_LOOKUP: [
                r'§\s*\d+',  # Paragraph references
                r'ligningslovens?\s+§',
                r'kildeskattelovens?\s+§',
                r'præcis\s+ordlyd',
                r'hvad\s+siger\s+§',
                r'definitionen?\s+af',
                r'teksten?\s+i\s+§'
            ],
            QueryIntent.RESEARCH_EXPLORATION: [
                r'praksis\s+om',
                r'retspraksis',
                r'domme?\s+om',
                r'U\.\d{4}\.\d+',
                r'fortolkning\s+af',
                r'anvendelse\s+af',
                r'hvordan\s+anvendes',
                r'eksempler\s+på'
            ],
            QueryIntent.CROSS_LAW_COORDINATION: [
                r'koordination\s+mellem',
                r'samspil\s+mellem',
                r'mellem\s+love',
                r'udlandslempelse',
                r'dobbeltbeskatning',
                r'§\s*33A',
                r'international\s+samspil',
                r'traktater?\s+og'
            ],
            QueryIntent.LEGAL_ANALYSIS: [
                r'juridisk\s+vurdering',
                r'analyse\s+af',
                r'fortolk\w*',
                r'betyder\s+det',
                r'konsekvenser\s+af',
                r'hvad\s+hvis',
                r'sandsynlighed\s+for',
                r'risiko\s+for'
            ],
            QueryIntent.FACT_VERIFICATION: [
                r'er\s+det\s+korrekt',
                r'verificer\s+at',
                r'tjek\s+om',
                r'stemmer\s+det',
                r'sandt\s+at',
                r'faktisk\s+rigtigt'
            ]
        }
        
        # Cross-law coordination triggers
        self.cross_law_triggers = [
            'udlandslempelse', 'koordination', '§33A', '§ 33A',
            'mellem love', 'international samspil', 'dobbeltbeskatning',
            'traktater', 'grænsegængere'
        ]
    
    def detect_intent(self, query: str) -> Tuple[QueryIntent, float]:
        """
        Detect query intent using pattern matching
        
        Args:
            query: User query
            
        Returns:
            Tuple of (intent, confidence_score)
        """
        query_lower = query.lower()
        intent_scores = {intent: 0.0 for intent in QueryIntent}
        
        # Score each intent based on pattern matches
        for intent, patterns in self.intent_patterns.items():
            matches = 0
            for pattern in patterns:
                if re.search(pattern, query_lower):
                    matches += 1
            
            # Calculate confidence based on pattern matches
            if matches > 0:
                intent_scores[intent] = min(0.95, 0.6 + (matches * 0.15))
        
        # Special handling for cross-law coordination
        for trigger in self.cross_law_triggers:
            if trigger.lower() in query_lower:
                intent_scores[QueryIntent.CROSS_LAW_COORDINATION] = max(
                    intent_scores[QueryIntent.CROSS_LAW_COORDINATION], 0.9
                )
        
        # Return highest scoring intent
        best_intent = max(intent_scores, key=intent_scores.get)
        confidence = intent_scores[best_intent]
        
        self.logger.info(f"Intent detected: {best_intent.value} (confidence: {confidence:.2f})")
        return best_intent, confidence
    
    def select_tool(self, query: str, context: Optional[Dict] = None) -> Dict[str, Any]:
        """
        Select appropriate RAG tool based on query intent
        
        Args:
            query: Research query
            context: Optional context from previous operations
            
        Returns:
            Dictionary with tool selection and reasoning
        """
        intent, confidence = self.detect_intent(query)
        
        # Tool selection logic based on intent
        if intent == QueryIntent.PRECISE_LOOKUP:
            return {
                'selected_tool': 'simple_search',
                'reasoning': 'Query requires precise legal text lookup',
                'intent': intent.value,
                'confidence': confidence,
                'parameters': {'max_results': 3}
            }
        
        elif intent == QueryIntent.RESEARCH_EXPLORATION:
            return {
                'selected_tool': 'multihop_search',
                'reasoning': 'Query requires comprehensive research across sources',
                'intent': intent.value,
                'confidence': confidence,
                'parameters': {'max_hops': 3}
            }
        
        elif intent == QueryIntent.CROSS_LAW_COORDINATION:
            return {
                'selected_tool': 'ai_enhanced_search',
                'reasoning': 'Query involves cross-law coordination patterns',
                'intent': intent.value,
                'confidence': confidence,
                'parameters': {}
            }
        
        elif intent == QueryIntent.LEGAL_ANALYSIS:
            # For analysis, we might need to gather info first, then analyze
            return {
                'selected_tool': 'multihop_search',
                'reasoning': 'Legal analysis requires comprehensive background research',
                'intent': intent.value,
                'confidence': confidence,
                'parameters': {'max_hops': 2},
                'follow_up': 'analyze_with_llm'
            }
        
        elif intent == QueryIntent.FACT_VERIFICATION:
            return {
                'selected_tool': 'simple_search',
                'reasoning': 'Fact verification requires precise source lookup',
                'intent': intent.value,
                'confidence': confidence,
                'parameters': {'max_results': 5}
            }
        
        else:
            # Default fallback
            return {
                'selected_tool': 'simple_search',
                'reasoning': 'Default fallback for unclear intent',
                'intent': 'unknown',
                'confidence': 0.5,
                'parameters': {'max_results': 5}
            }
    
    def execute_tool_selection(self, query: str, context: Optional[Dict] = None) -> Dict[str, Any]:
        """
        Execute tool selection and run the chosen tool
        
        Args:
            query: Research query
            context: Optional context
            
        Returns:
            Dictionary with tool execution results
        """
        selection = self.select_tool(query, context)
        tool_name = selection['selected_tool']
        parameters = selection.get('parameters', {})
        
        self.logger.info(f"Executing tool: {tool_name} with query: {query}")
        
        # Execute the selected tool (RAG Adapter methods only accept query parameter)
        try:
            if tool_name == 'simple_search':
                results = self.rag_adapter.simple_search(query)
            elif tool_name == 'multihop_search':
                results = self.rag_adapter.multihop_search(query)
            elif tool_name == 'ai_enhanced_search':
                results = self.rag_adapter.ai_enhanced_search(query)
            else:
                results = RAGResult(
                    answer=f'Unknown tool: {tool_name}',
                    sources=[],
                    confidence=0.0,
                    metadata={'error': f'Unknown tool: {tool_name}'},
                    status='error'
                )
        except Exception as e:
            self.logger.error(f"Tool execution failed: {e}")
            results = RAGResult(
                answer=f'Tool execution failed: {str(e)}',
                sources=[],
                confidence=0.0,
                metadata={'error': str(e)},
                status='error'
            )
        
        # Convert RAGResult to dictionary if needed
        if hasattr(results, '__dict__'):
            results_dict = results.__dict__
        else:
            results_dict = results
        
        # Combine selection reasoning with results
        combined_results = {
            'tool_selection': selection,
            'execution_results': results_dict,
            'success': results_dict.get('status') == 'success',
            'query': query
        }
        
        # Handle follow-up tools if specified
        if 'follow_up' in selection and combined_results['success']:
            follow_up_tool = selection['follow_up']
            if follow_up_tool == 'analyze_with_llm':
                # Prepare content for LLM analysis
                content = self._format_content_for_analysis(results_dict)
                analysis_prompt = self._generate_analysis_prompt(query)
                
                analysis_results = self.rag_adapter.analyze_with_llm(analysis_prompt, content)
                if hasattr(analysis_results, '__dict__'):
                    combined_results['follow_up_analysis'] = analysis_results.__dict__
                else:
                    combined_results['follow_up_analysis'] = analysis_results
        
        return combined_results
    
    def _format_content_for_analysis(self, search_results: Dict) -> str:
        """Format search results for LLM analysis"""
        if not search_results.get('results'):
            return "Ingen resultater fundet til analyse."
        
        content = "JURIDISK RESEARCH RESULTATER:\n\n"
        
        results = search_results['results']
        if isinstance(results, list):
            for i, result in enumerate(results[:5], 1):  # Limit to top 5
                if isinstance(result, dict):
                    text = result.get('text', result.get('content', str(result)))
                    content += f"{i}. {text}\n\n"
                else:
                    content += f"{i}. {str(result)}\n\n"
        else:
            content += str(results)
        
        return content
    
    def _generate_analysis_prompt(self, query: str) -> str:
        """Generate appropriate analysis prompt for LLM"""
        return f"""
Du er en juridisk ekspert. Analyser de følgende research resultater i relation til spørgsmålet:

SPØRGSMÅL: {query}

Giv en struktureret juridisk analyse der inkluderer:
1. Relevant lovgivning og bestemmelser
2. Juridisk fortolkning og anvendelse
3. Eventuelle risici eller overvejelser
4. Konklusion med anbefaling

Basér din analyse udelukkende på de medfølgende sources.
"""
    
    def get_intent_statistics(self, queries: List[str]) -> Dict[str, int]:
        """Analyze intent distribution for a list of queries"""
        intent_counts = {intent.value: 0 for intent in QueryIntent}
        
        for query in queries:
            intent, _ = self.detect_intent(query)
            intent_counts[intent.value] += 1
        
        return intent_counts 