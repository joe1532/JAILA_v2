#!/usr/bin/env python3
"""
Answer Generator - Main coordinator for answer generation
Combines LLM Manager, Prompt Templates, and Response Formatting
"""

from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from enum import Enum
import time

from ..llm import LLMManager, LLMConfig
from .prompt_templates import PromptTemplateManager, PromptType
from .response_formatter import ResponseFormatter, ResponseFormat, FormattedResponse

# Native Document class (NO LangChain dependency)
class Document:
    """Native document class to replace LangChain Document"""
    def __init__(self, page_content: str, metadata: Dict = None):
        self.page_content = page_content
        self.metadata = metadata or {}
    
    def __repr__(self):
        return f"Document(page_content='{self.page_content[:100]}...', metadata={list(self.metadata.keys())})"

class GenerationMode(Enum):
    """Answer generation modes"""
    SINGLE_HOP = "single_hop"
    MULTIHOP = "multihop"
    ANALYSIS_ONLY = "analysis_only"

@dataclass
class GenerationConfig:
    """Configuration for answer generation"""
    mode: GenerationMode = GenerationMode.SINGLE_HOP
    response_format: ResponseFormat = ResponseFormat.STRUCTURED
    include_citations: bool = True
    include_reasoning: bool = True
    max_response_length: int = 2000
    enable_quality_validation: bool = True

@dataclass
class GenerationResult:
    """Result from answer generation"""
    answer: FormattedResponse
    generation_time: float
    tokens_used: int
    cost: float
    quality_assessment: Dict[str, Any]
    metadata: Dict[str, Any]

class AnswerGenerator:
    """
    Main answer generator that coordinates all generation operations
    Combines LLM management, prompt templates, and response formatting
    """
    
    def __init__(self, llm_manager: LLMManager, config: GenerationConfig = None, verbose: bool = False):
        """
        Initialize answer generator
        
        Args:
            llm_manager: LLM Manager instance
            config: Generation configuration
            verbose: Print debug information
        """
        self.llm_manager = llm_manager
        self.config = config or GenerationConfig()
        self.verbose = verbose
        
        # Initialize components
        self.prompt_manager = PromptTemplateManager(verbose)
        self.response_formatter = ResponseFormatter(verbose)
        
        # Generation statistics
        self.generation_stats = {
            "total_generations": 0,
            "successful_generations": 0,
            "total_tokens": 0,
            "total_cost": 0.0,
            "average_generation_time": 0.0,
            "mode_usage": {}
        }
        
        if verbose:
            print("✅ Answer Generator initialized")
            print(f"   Mode: {self.config.mode.value}")
            print(f"   Format: {self.config.response_format.value}")
    
    def generate_single_hop_answer(self, question: str, documents: List[Document]) -> GenerationResult:
        """
        Generate single-hop answer from documents
        
        Args:
            question: User question
            documents: Retrieved documents
            
        Returns:
            GenerationResult with answer and metadata
        """
        start_time = time.time()
        
        if self.verbose:
            print(f"🎯 Generating single-hop answer for: '{question[:50]}...'")
            print(f"   Using {len(documents)} documents")
        
        try:
            # Format documents for prompt
            formatted_docs = self.prompt_manager.format_documents_for_prompt(documents)
            
            # Get prompt template
            system_prompt, user_prompt = self.prompt_manager.format_prompt(
                PromptType.SINGLE_HOP,
                question=question,
                documents=formatted_docs
            )
            
            # Generate response
            llm_response = self.llm_manager.generate(user_prompt, system_prompt)
            
            # Format response
            formatted_response = self.response_formatter.format_response(
                llm_response.content,
                self.config.response_format,
                self.config.include_citations
            )
            
            # Add citations section if enabled
            if self.config.include_citations:
                formatted_response = self.response_formatter.add_citations_section(formatted_response)
            
            generation_time = time.time() - start_time
            
            # Quality validation
            quality_assessment = {}
            if self.config.enable_quality_validation:
                quality_assessment = self.response_formatter.validate_response_quality(formatted_response)
            
            # Update statistics
            self._update_stats(GenerationMode.SINGLE_HOP, llm_response.tokens_used, 
                             llm_response.cost, generation_time, True)
            
            result = GenerationResult(
                answer=formatted_response,
                generation_time=generation_time,
                tokens_used=llm_response.tokens_used,
                cost=llm_response.cost,
                quality_assessment=quality_assessment,
                metadata={
                    "mode": GenerationMode.SINGLE_HOP.value,
                    "document_count": len(documents),
                    "llm_model": llm_response.model,
                    "timestamp": time.time()
                }
            )
            
            if self.verbose:
                print(f"✅ Single-hop answer generated in {generation_time:.3f}s")
                print(f"   Quality score: {quality_assessment.get('quality_score', 'N/A')}")
            
            return result
            
        except Exception as e:
            self._update_stats(GenerationMode.SINGLE_HOP, 0, 0.0, time.time() - start_time, False)
            if self.verbose:
                print(f"❌ Single-hop generation failed: {e}")
            raise
    
    def generate_multihop_answer(self, question: str, search_results: Dict[str, List[Document]], 
                                reasoning_path: List[str]) -> GenerationResult:
        """
        Generate multihop answer from multiple search results
        
        Args:
            question: Original question
            search_results: Dictionary mapping queries to document lists
            reasoning_path: List of reasoning steps
            
        Returns:
            GenerationResult with comprehensive answer
        """
        start_time = time.time()
        
        if self.verbose:
            print(f"🔗 Generating multihop answer for: '{question[:50]}...'")
            print(f"   Using {len(search_results)} search hops")
        
        try:
            # Format search results for prompt
            formatted_results = self.prompt_manager.format_search_results_for_multihop(search_results)
            formatted_reasoning = "\n".join([f"{i+1}. {step}" for i, step in enumerate(reasoning_path)])
            
            # Get prompt template
            system_prompt, user_prompt = self.prompt_manager.format_prompt(
                PromptType.MULTIHOP_GENERATION,
                question=question,
                search_results=formatted_results,
                reasoning_path=formatted_reasoning
            )
            
            # Generate response
            llm_response = self.llm_manager.generate(user_prompt, system_prompt)
            
            # Format multihop response
            formatted_response = self.response_formatter.format_multihop_response(
                llm_response.content, search_results, reasoning_path
            )
            
            generation_time = time.time() - start_time
            
            # Quality validation
            quality_assessment = {}
            if self.config.enable_quality_validation:
                quality_assessment = self.response_formatter.validate_response_quality(formatted_response)
            
            # Update statistics
            self._update_stats(GenerationMode.MULTIHOP, llm_response.tokens_used, 
                             llm_response.cost, generation_time, True)
            
            result = GenerationResult(
                answer=formatted_response,
                generation_time=generation_time,
                tokens_used=llm_response.tokens_used,
                cost=llm_response.cost,
                quality_assessment=quality_assessment,
                metadata={
                    "mode": GenerationMode.MULTIHOP.value,
                    "search_hops": len(search_results),
                    "reasoning_steps": len(reasoning_path),
                    "total_documents": sum(len(docs) for docs in search_results.values()),
                    "llm_model": llm_response.model,
                    "timestamp": time.time()
                }
            )
            
            if self.verbose:
                print(f"✅ Multihop answer generated in {generation_time:.3f}s")
                print(f"   Quality score: {quality_assessment.get('quality_score', 'N/A')}")
            
            return result
            
        except Exception as e:
            self._update_stats(GenerationMode.MULTIHOP, 0, 0.0, time.time() - start_time, False)
            if self.verbose:
                print(f"❌ Multihop generation failed: {e}")
            raise
    
    def analyze_query_with_llm(self, query: str) -> GenerationResult:
        """
        Analyze query using LLM for complex analysis
        
        Args:
            query: Query to analyze
            
        Returns:
            GenerationResult with analysis
        """
        start_time = time.time()
        
        if self.verbose:
            print(f"🧠 Analyzing query with LLM: '{query[:50]}...'")
        
        try:
            # Get analysis prompt
            system_prompt, user_prompt = self.prompt_manager.format_prompt(
                PromptType.QUERY_ANALYSIS,
                query=query
            )
            
            # Use analysis model if available
            llm_response = self.llm_manager.generate(user_prompt, system_prompt, use_analysis_model=True)
            
            # Format as JSON response
            formatted_response = self.response_formatter.format_response(
                llm_response.content,
                ResponseFormat.JSON,
                include_citations=False
            )
            
            generation_time = time.time() - start_time
            
            # Update statistics
            self._update_stats(GenerationMode.ANALYSIS_ONLY, llm_response.tokens_used, 
                             llm_response.cost, generation_time, True)
            
            result = GenerationResult(
                answer=formatted_response,
                generation_time=generation_time,
                tokens_used=llm_response.tokens_used,
                cost=llm_response.cost,
                quality_assessment={},
                metadata={
                    "mode": GenerationMode.ANALYSIS_ONLY.value,
                    "llm_model": llm_response.model,
                    "timestamp": time.time()
                }
            )
            
            if self.verbose:
                print(f"✅ Query analysis completed in {generation_time:.3f}s")
            
            return result
            
        except Exception as e:
            self._update_stats(GenerationMode.ANALYSIS_ONLY, 0, 0.0, time.time() - start_time, False)
            if self.verbose:
                print(f"❌ Query analysis failed: {e}")
            raise
    
    def analyze_document_relevance(self, question: str, document: Document) -> GenerationResult:
        """
        Analyze document relevance for a question
        
        Args:
            question: Question to analyze against
            document: Document to analyze
            
        Returns:
            GenerationResult with relevance analysis
        """
        start_time = time.time()
        
        try:
            # Format document content
            doc_content = document.page_content if hasattr(document, 'page_content') else str(document)
            
            # Get document analysis prompt
            system_prompt, user_prompt = self.prompt_manager.format_prompt(
                PromptType.DOCUMENT_ANALYSIS,
                question=question,
                document=doc_content
            )
            
            # Generate analysis
            llm_response = self.llm_manager.generate(user_prompt, system_prompt, use_analysis_model=True)
            
            # Format as JSON response
            formatted_response = self.response_formatter.format_response(
                llm_response.content,
                ResponseFormat.JSON,
                include_citations=False
            )
            
            generation_time = time.time() - start_time
            
            result = GenerationResult(
                answer=formatted_response,
                generation_time=generation_time,
                tokens_used=llm_response.tokens_used,
                cost=llm_response.cost,
                quality_assessment={},
                metadata={
                    "mode": "document_analysis",
                    "llm_model": llm_response.model,
                    "timestamp": time.time()
                }
            )
            
            return result
            
        except Exception as e:
            if self.verbose:
                print(f"❌ Document analysis failed: {e}")
            raise
    
    def _update_stats(self, mode: GenerationMode, tokens: int, cost: float, 
                     generation_time: float, success: bool):
        """Update generation statistics"""
        self.generation_stats["total_generations"] += 1
        if success:
            self.generation_stats["successful_generations"] += 1
        
        self.generation_stats["total_tokens"] += tokens
        self.generation_stats["total_cost"] += cost
        
        # Update average generation time
        total_time = (self.generation_stats["average_generation_time"] * 
                     (self.generation_stats["total_generations"] - 1) + generation_time)
        self.generation_stats["average_generation_time"] = total_time / self.generation_stats["total_generations"]
        
        # Update mode usage
        mode_key = mode.value
        if mode_key not in self.generation_stats["mode_usage"]:
            self.generation_stats["mode_usage"][mode_key] = 0
        self.generation_stats["mode_usage"][mode_key] += 1
    
    def get_generation_stats(self) -> Dict[str, Any]:
        """Get generation statistics"""
        stats = self.generation_stats.copy()
        
        # Add success rate
        if stats["total_generations"] > 0:
            stats["success_rate"] = stats["successful_generations"] / stats["total_generations"]
        else:
            stats["success_rate"] = 0.0
        
        # Add LLM stats
        stats["llm_stats"] = self.llm_manager.get_cost_stats()
        
        return stats
    
    def reset_stats(self):
        """Reset generation statistics"""
        self.generation_stats = {
            "total_generations": 0,
            "successful_generations": 0,
            "total_tokens": 0,
            "total_cost": 0.0,
            "average_generation_time": 0.0,
            "mode_usage": {}
        }
        
        if self.verbose:
            print("🔄 Generation statistics reset")
    
    def test_generation_system(self) -> Dict[str, bool]:
        """
        Test all generation components
        
        Returns:
            Dictionary with test results
        """
        results = {}
        
        # Test LLM Manager
        llm_tests = self.llm_manager.test_connection()
        results["llm_manager"] = any(llm_tests.values())
        
        # Test prompt templates
        try:
            template = self.prompt_manager.get_template(PromptType.SINGLE_HOP)
            results["prompt_templates"] = bool(template)
        except Exception:
            results["prompt_templates"] = False
        
        # Test response formatter
        try:
            test_response = self.response_formatter.format_response("Test response")
            results["response_formatter"] = bool(test_response.content)
        except Exception:
            results["response_formatter"] = False
        
        # Test simple generation
        try:
            # Create mock document
            mock_doc = Document(page_content="Test content", metadata={"test": True})
            result = self.generate_single_hop_answer("Test question", [mock_doc])
            results["single_hop_generation"] = bool(result.answer.content)
        except Exception as e:
            results["single_hop_generation"] = False
            if self.verbose:
                print(f"❌ Single-hop generation test failed: {e}")
        
        # Overall system health
        results["overall_system"] = all([
            results["llm_manager"],
            results["prompt_templates"],
            results["response_formatter"]
        ])
        
        if self.verbose:
            passed = sum(1 for v in results.values() if v)
            total = len(results)
            print(f"🧪 Generation system test: {passed}/{total} components passed")
        
        return results 