#!/usr/bin/env python3
"""
Multi-hop RAG implementation with LLM-guided query decomposition
Uses GPT-4o for intelligent reasoning and query breakdown with comprehensive logging
"""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from enum import Enum
import re
import time
import logging
from core.rag_system.simple_rag import SimpleRAG, RAGConfig
from core.rag_system.llm.model_interfaces import OpenAIInterface
from core.rag_system.llm.llm_config import LLMConfig, LLMModel
from core.rag_system.multihop_logger import multihop_logger

logger = logging.getLogger(__name__)

class QueryComplexity(Enum):
    HIGH = "HIGH"      # Multi-step reasoning required
    MEDIUM = "MEDIUM"  # Some decomposition beneficial
    LAV = "LAV"        # Simple, direct answer

@dataclass
class HopResult:
    question: str
    answer: str
    confidence: float
    documents: List[Dict[str, Any]]
    hop_number: int

@dataclass
class MultihopResponse:
    original_query: str
    complexity: QueryComplexity
    sub_questions: List[str]
    hop_results: List[HopResult]
    final_answer: str
    total_confidence: float
    total_documents: int
    execution_time: float
    llm_guided: bool = True

class MultihopRAG:
    """Multi-hop RAG with LLM-guided decomposition using GPT-4o and comprehensive logging"""
    
    def __init__(self, config: Optional[RAGConfig] = None, enable_logging: bool = True):
        self.config = config or RAGConfig(verbose=False, max_documents=4)
        self.rag = SimpleRAG(self.config)
        self.enable_logging = enable_logging
        
        # Initialize LLM interface for decomposition
        llm_config = LLMConfig()
        self.llm = OpenAIInterface(
            config=llm_config,
            model=LLMModel.GPT4O,
            verbose=False
        )
        
        # Initialize centralized prompt manager
        try:
            from core.rag_system.generation.prompt_templates import PromptTemplateManager, PromptType
        except ImportError:
            from core.generation.prompt_templates import PromptTemplateManager, PromptType
        self.prompt_manager = PromptTemplateManager(verbose=False)
        
        if self.config.verbose:
            print("🧠 MultihopRAG initialized with LLM-guided decomposition (GPT-4o) and comprehensive logging")
    
    def analyze_complexity(self, query: str) -> QueryComplexity:
        """Use LLM to analyze query complexity"""
        
        # Use centralized prompt template for complexity analysis
        from core.rag_system.generation.prompt_templates import PromptType
        system_prompt, user_prompt = self.prompt_manager.format_prompt(
            PromptType.COMPLEXITY_ANALYSIS,
            query=query
        )

        response = self.llm.generate_text(
            prompt=user_prompt,
            system_prompt=system_prompt
        )
        
        complexity_text = response.content.strip().upper()
        
        # Log complexity analysis
        if self.enable_logging:
            multihop_logger.log_complexity_analysis(response.content, complexity_text)
        
        if "HIGH" in complexity_text or "KOMPLEKS" in complexity_text:
            return QueryComplexity.HIGH
        elif "MEDIUM" in complexity_text:
            return QueryComplexity.MEDIUM
        else:
            return QueryComplexity.LAV
    
    def decompose_query_with_llm(self, query: str, complexity: QueryComplexity) -> List[str]:
        """Use GPT-4o to intelligently decompose query"""
        
        if complexity == QueryComplexity.LAV:
            sub_questions = [query]  # No decomposition needed
            if self.enable_logging:
                multihop_logger.log_decomposition(sub_questions)
            return sub_questions
        
        # Determine number of sub-questions based on complexity
        target_questions = 3 if complexity == QueryComplexity.HIGH else 2
        
        # Use centralized prompt template for decomposition
        from core.rag_system.generation.prompt_templates import PromptType
        system_prompt, user_prompt = self.prompt_manager.format_prompt(
            PromptType.MULTIHOP_DECOMPOSITION,
            question=query,
            target_questions=target_questions
        )

        response = self.llm.generate_text(
            prompt=user_prompt,
            system_prompt=system_prompt
        )
        
        # Parse response to extract sub-questions
        lines = response.content.split('\n')
        sub_questions = []
        
        for line in lines:
            line = line.strip()
            if line and line[0].isdigit() and '.' in line:
                # Extract question after number and period
                parts = line.split('.', 1)
                if len(parts) > 1:
                    question = parts[1].strip()
                    if question:
                        sub_questions.append(question)
        
        # Fallback if parsing failed
        if not sub_questions:
            sub_questions = [query]
        
        # Log decomposition
        if self.enable_logging:
            multihop_logger.log_decomposition(sub_questions[:target_questions])
        
        return sub_questions[:target_questions]  # Ensure we don't exceed target
    
    def execute_hop(self, question: str, hop_number: int) -> HopResult:
        """Execute a single hop and return results with logging"""
        
        if self.config.verbose:
            print(f"   🔍 Hop {hop_number}: {question}")
        
        # Time the RAG response
        hop_start_time = time.time()
        response = self.rag.ask(question)
        llm_response_time = time.time() - hop_start_time
        
        result = HopResult(
            question=question,
            answer=response.answer,
            confidence=response.confidence,
            documents=response.sources,
            hop_number=hop_number
        )
        
        # Log this hop
        if self.enable_logging:
            multihop_logger.log_hop(hop_number, question, response, llm_response_time)
        
        if self.config.verbose:
            print(f"      📊 Confidence: {response.confidence:.2f}")
            print(f"      📚 Documents: {len(response.sources)}")
        
        return result
    
    def synthesize_answer(self, original_query: str, hop_results: List[HopResult]) -> str:
        """Use LLM to synthesize final answer from hop results"""
        
        if len(hop_results) == 1:
            # Single hop, just return the answer
            synthesis = hop_results[0].answer
        else:
            # Multiple hops, synthesize with LLM using centralized prompt template
            hop_summaries = []
            for hop in hop_results:
                hop_summaries.append(f"**Spørgsmål {hop.hop_number}:** {hop.question}\n**Svar:** {hop.answer}")
            
            # Format search results for multihop template
            search_results_formatted = self.prompt_manager.format_search_results_for_multihop({
                f"hop_{hop.hop_number}": [{"content": hop.answer, "metadata": {"question": hop.question}}] 
                for hop in hop_results
            })
            
            reasoning_path = [f"Hop {hop.hop_number}: {hop.question}" for hop in hop_results]
            
            # Use centralized prompt template
            from core.rag_system.generation.prompt_templates import PromptType
            system_prompt, user_prompt = self.prompt_manager.format_prompt(
                PromptType.MULTIHOP_GENERATION,
                question=original_query,
                search_results=search_results_formatted,
                reasoning_path="\n".join(reasoning_path)
            )

            response = self.llm.generate_text(
                prompt=user_prompt,
                system_prompt=system_prompt
            )
            
            synthesis = response.content
        
        # Log final synthesis
        if self.enable_logging:
            multihop_logger.log_final_synthesis(synthesis)
        
        return synthesis
    
    def ask(self, query: str) -> MultihopResponse:
        """Main multi-hop query processing with LLM guidance and comprehensive logging"""
        
        start_time = time.time()
        
        # Start logging session
        if self.enable_logging:
            session_id = multihop_logger.start_session(query)
        
        if self.config.verbose:
            print(f"🧠 Multi-hop RAG (LLM-guided) processing: '{query}'")
        
        try:
            # Step 1: Analyze complexity with LLM
            complexity = self.analyze_complexity(query)
            
            if self.config.verbose:
                print(f"🎯 LLM-analyzed complexity: {complexity.value}")
            
            # Step 2: Decompose query with LLM
            sub_questions = self.decompose_query_with_llm(query, complexity)
            
            if self.config.verbose:
                print(f"🔍 LLM decomposed into {len(sub_questions)} sub-questions:")
                for i, q in enumerate(sub_questions, 1):
                    print(f"   {i}. {q}")
            
            # Step 3: Execute hops
            hop_results = []
            for i, question in enumerate(sub_questions, 1):
                hop_result = self.execute_hop(question, i)
                hop_results.append(hop_result)
            
            # Step 4: Synthesize final answer with LLM
            final_answer = self.synthesize_answer(query, hop_results)
            
            # Step 5: Calculate overall metrics
            total_confidence = sum(hop.confidence for hop in hop_results) / len(hop_results)
            total_documents = sum(len(hop.documents) for hop in hop_results)
            execution_time = time.time() - start_time
            
            response = MultihopResponse(
                original_query=query,
                complexity=complexity,
                sub_questions=sub_questions,
                hop_results=hop_results,
                final_answer=final_answer,
                total_confidence=total_confidence,
                total_documents=total_documents,
                execution_time=execution_time,
                llm_guided=True
            )
            
            return response
            
        finally:
            # End logging session
            if self.enable_logging:
                multihop_logger.end_session()
                if self.config.verbose:
                    print(f"📝 Session logged for analysis") 