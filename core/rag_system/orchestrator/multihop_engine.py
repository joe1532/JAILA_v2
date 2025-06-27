#!/usr/bin/env python3
"""
Multihop Reasoning Engine - Complex reasoning across multiple document retrieval hops
Extracted from MultihopJuridiskRAG._multihop_reasoning
"""

import time
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
from enum import Enum

from ..retrieval import DocumentRetriever
from ..analysis import QueryAnalyzer, QueryComplexity
from ..generation import AnswerGenerator

# Native Document class (NO LangChain dependency)
class Document:
    """Native document class to replace LangChain Document"""
    def __init__(self, page_content: str, metadata: Dict = None):
        self.page_content = page_content
        self.metadata = metadata or {}
    
    def __repr__(self):
        return f"Document(page_content='{self.page_content[:100]}...', metadata={list(self.metadata.keys())})"

class HopResult(Enum):
    """Results from reasoning hops"""
    CONTINUE = "continue"
    SUFFICIENT = "sufficient"
    INSUFFICIENT = "insufficient"
    ERROR = "error"

@dataclass
class MultihopConfig:
    """Configuration for multihop reasoning"""
    max_hops: int = 3
    max_documents_per_hop: int = 5
    confidence_threshold: float = 0.4
    enable_hop_analysis: bool = True
    enable_iterative_queries: bool = True

@dataclass
class HopData:
    """Data from a single reasoning hop"""
    hop_number: int
    query: str
    documents: List[Document]
    analysis: Optional[Dict[str, Any]]
    confidence: float
    result: HopResult
    generation_time: float

class MultihopEngine:
    """
    Multihop reasoning engine for complex queries
    Extracted from MultihopJuridiskRAG for modular architecture
    """
    
    def __init__(self, document_retriever: DocumentRetriever, query_analyzer: QueryAnalyzer,
                 answer_generator: AnswerGenerator, config: MultihopConfig = None, verbose: bool = False):
        """
        Initialize multihop reasoning engine
        
        Args:
            document_retriever: Document retrieval system
            query_analyzer: Query analysis system
            answer_generator: Answer generation system
            config: Multihop configuration
            verbose: Print debug information
        """
        self.document_retriever = document_retriever
        self.query_analyzer = query_analyzer
        self.answer_generator = answer_generator
        self.config = config or MultihopConfig()
        self.verbose = verbose
        
        if verbose:
            print("✅ Multihop Reasoning Engine initialized")
            print(f"   Max hops: {self.config.max_hops}")
            print(f"   Confidence threshold: {self.config.confidence_threshold}")
    
    def execute_multihop_reasoning(self, original_question: str, 
                                  initial_analysis: Optional[Dict] = None) -> Dict[str, Any]:
        """
        Execute multihop reasoning for complex questions
        
        Args:
            original_question: Original user question
            initial_analysis: Pre-computed query analysis (optional)
            
        Returns:
            Complete multihop reasoning result
        """
        start_time = time.time()
        
        if self.verbose:
            print(f"🔗 Starting multihop reasoning for: '{original_question[:50]}...'")
        
        # Step 1: Analyze original question
        if initial_analysis:
            question_analysis = initial_analysis
        else:
            analysis_result = self.query_analyzer.analyze(original_question)
            question_analysis = {
                "complexity": analysis_result.complexity.complexity.value,
                "recommended_strategy": analysis_result.recommended_search_strategy,
                "requires_multihop": analysis_result.requires_multihop,
                "confidence": analysis_result.confidence
            }
        
        # Step 2: Generate initial queries
        hop_queries = self._generate_hop_queries(original_question, question_analysis)
        
        # Step 3: Execute reasoning hops
        hops_data = []
        all_documents = {}
        reasoning_path = []
        
        for hop_num, query in enumerate(hop_queries, 1):
            if hop_num > self.config.max_hops:
                break
            
            hop_data = self._execute_single_hop(hop_num, query, original_question, hops_data)
            hops_data.append(hop_data)
            
            # Store documents from this hop
            all_documents[query] = hop_data.documents
            reasoning_path.append(f"Hop {hop_num}: {query} → {len(hop_data.documents)} documents")
            
            if self.verbose:
                print(f"  Hop {hop_num}: {hop_data.result.value} (confidence: {hop_data.confidence:.2f})")
            
            # Check if we should continue
            if hop_data.result == HopResult.SUFFICIENT:
                break
            elif hop_data.result == HopResult.ERROR:
                break
            elif hop_data.result == HopResult.INSUFFICIENT and hop_num == self.config.max_hops:
                break
        
        # Step 4: Generate comprehensive answer
        if all_documents:
            generation_result = self.answer_generator.generate_multihop_answer(
                original_question, all_documents, reasoning_path
            )
            
            answer = generation_result.answer.content
            final_confidence = self._calculate_final_confidence(hops_data, generation_result)
            
        else:
            answer = "Beklager, jeg kunne ikke finde tilstrækkelig information til at besvare dit spørgsmål."
            final_confidence = 0.1
            generation_result = None
        
        total_time = time.time() - start_time
        
        # Compile result
        result = {
            "answer": answer,
            "confidence": final_confidence,
            "reasoning_type": "multihop",
            "hops_executed": len(hops_data),
            "total_documents": sum(len(hop.documents) for hop in hops_data),
            "reasoning_path": reasoning_path,
            "generation_time": total_time,
            "metadata": {
                "original_question": original_question,
                "question_analysis": question_analysis,
                "hops_data": [
                    {
                        "hop_number": hop.hop_number,
                        "query": hop.query,
                        "document_count": len(hop.documents),
                        "confidence": hop.confidence,
                        "result": hop.result.value
                    }
                    for hop in hops_data
                ],
                "generation_result": generation_result.metadata if generation_result else None
            }
        }
        
        if self.verbose:
            print(f"✅ Multihop reasoning completed in {total_time:.3f}s")
            print(f"   Final confidence: {final_confidence:.2f}")
        
        return result
    
    def _generate_hop_queries(self, original_question: str, analysis: Dict) -> List[str]:
        """
        Generate queries for reasoning hops
        
        Args:
            original_question: Original question
            analysis: Question analysis
            
        Returns:
            List of hop queries
        """
        queries = [original_question]  # Start with original question
        
        # If complex, try to break down the question
        if analysis.get("complexity") == "complex" and self.config.enable_iterative_queries:
            # Generate analysis-based queries
            if "definition" in original_question.lower():
                # Add definition-focused query
                definition_query = self._extract_definition_terms(original_question)
                if definition_query and definition_query != original_question:
                    queries.append(definition_query)
            
            if "beregn" in original_question.lower() or "opgør" in original_question.lower():
                # Add calculation-focused query
                calc_query = self._extract_calculation_context(original_question)
                if calc_query and calc_query != original_question:
                    queries.append(calc_query)
        
        # Limit to reasonable number of initial queries
        return queries[:2]
    
    def _execute_single_hop(self, hop_number: int, query: str, original_question: str,
                           previous_hops: List[HopData]) -> HopData:
        """
        Execute single reasoning hop
        
        Args:
            hop_number: Current hop number
            query: Query for this hop
            original_question: Original user question
            previous_hops: Data from previous hops
            
        Returns:
            HopData for this hop
        """
        start_time = time.time()
        
        try:
            # Retrieve documents for this hop
            retrieval_result = self.document_retriever.retrieve(query)
            documents = retrieval_result.documents
            
            # Analyze hop results if enabled
            analysis = None
            if self.config.enable_hop_analysis and documents:
                analysis = self._analyze_hop_documents(query, documents, original_question)
            
            # Calculate hop confidence
            confidence = self._calculate_hop_confidence(documents, analysis, previous_hops)
            
            # Determine hop result
            if not documents:
                result = HopResult.INSUFFICIENT
            elif confidence >= self.config.confidence_threshold:
                result = HopResult.SUFFICIENT
            elif hop_number < self.config.max_hops:
                result = HopResult.CONTINUE
            else:
                result = HopResult.INSUFFICIENT
            
            generation_time = time.time() - start_time
            
            return HopData(
                hop_number=hop_number,
                query=query,
                documents=documents,
                analysis=analysis,
                confidence=confidence,
                result=result,
                generation_time=generation_time
            )
            
        except Exception as e:
            if self.verbose:
                print(f"❌ Hop {hop_number} failed: {e}")
            
            return HopData(
                hop_number=hop_number,
                query=query,
                documents=[],
                analysis=None,
                confidence=0.0,
                result=HopResult.ERROR,
                generation_time=time.time() - start_time
            )
    
    def _analyze_hop_documents(self, query: str, documents: List[Document], 
                              original_question: str) -> Dict[str, Any]:
        """
        Analyze documents from a hop for relevance and completeness
        
        Args:
            query: Hop query
            documents: Retrieved documents
            original_question: Original question
            
        Returns:
            Analysis results
        """
        if not documents:
            return {"relevance_score": 0.0, "completeness": "none"}
        
        # Simple relevance analysis based on content overlap
        query_terms = set(query.lower().split())
        question_terms = set(original_question.lower().split())
        combined_terms = query_terms.union(question_terms)
        
        relevance_scores = []
        for doc in documents:
            content = doc.page_content.lower()
            doc_terms = set(content.split())
            
            # Calculate term overlap
            overlap = len(combined_terms.intersection(doc_terms))
            relevance = overlap / len(combined_terms) if combined_terms else 0.0
            relevance_scores.append(relevance)
        
        avg_relevance = sum(relevance_scores) / len(relevance_scores)
        
        # Determine completeness
        if avg_relevance > 0.7:
            completeness = "high"
        elif avg_relevance > 0.4:
            completeness = "medium"
        else:
            completeness = "low"
        
        return {
            "relevance_score": avg_relevance,
            "completeness": completeness,
            "document_count": len(documents),
            "individual_scores": relevance_scores
        }
    
    def _calculate_hop_confidence(self, documents: List[Document], analysis: Optional[Dict],
                                 previous_hops: List[HopData]) -> float:
        """
        Calculate confidence for a reasoning hop
        
        Args:
            documents: Documents retrieved
            analysis: Hop analysis results
            previous_hops: Previous hop data
            
        Returns:
            Confidence score (0.0-1.0)
        """
        if not documents:
            return 0.0
        
        confidence_factors = []
        
        # Document quantity factor
        doc_count = len(documents)
        if doc_count >= 3:
            confidence_factors.append(0.8)
        elif doc_count >= 1:
            confidence_factors.append(0.6)
        else:
            confidence_factors.append(0.2)
        
        # Analysis factor
        if analysis:
            relevance = analysis.get("relevance_score", 0.0)
            confidence_factors.append(relevance)
        else:
            confidence_factors.append(0.5)  # Neutral if no analysis
        
        # Progression factor (confidence should increase with successful hops)
        if previous_hops:
            successful_hops = len([hop for hop in previous_hops 
                                 if hop.result in [HopResult.CONTINUE, HopResult.SUFFICIENT]])
            progression_factor = min(0.9, 0.4 + (successful_hops * 0.2))
            confidence_factors.append(progression_factor)
        
        return sum(confidence_factors) / len(confidence_factors)
    
    def _calculate_final_confidence(self, hops_data: List[HopData], 
                                   generation_result: Any) -> float:
        """
        Calculate final confidence for multihop result
        
        Args:
            hops_data: Data from all hops
            generation_result: Answer generation result
            
        Returns:
            Final confidence score
        """
        if not hops_data:
            return 0.1
        
        # Average hop confidence
        hop_confidences = [hop.confidence for hop in hops_data]
        avg_hop_confidence = sum(hop_confidences) / len(hop_confidences)
        
        # Generation quality
        generation_confidence = 0.7  # Default
        if generation_result and hasattr(generation_result, 'quality_assessment'):
            quality = generation_result.quality_assessment
            if quality and 'quality_score' in quality:
                generation_confidence = quality['quality_score']
        
        # Number of successful hops
        successful_hops = len([hop for hop in hops_data 
                             if hop.result in [HopResult.CONTINUE, HopResult.SUFFICIENT]])
        hop_success_factor = min(1.0, successful_hops / max(1, len(hops_data)))
        
        # Combine factors
        final_confidence = (avg_hop_confidence * 0.4 + 
                          generation_confidence * 0.4 + 
                          hop_success_factor * 0.2)
        
        return min(1.0, final_confidence)
    
    def _extract_definition_terms(self, question: str) -> Optional[str]:
        """Extract key terms for definition queries"""
        question_lower = question.lower()
        
        # Look for terms that need definition
        definition_indicators = ["hvad er", "definition", "betyder", "indebærer"]
        
        for indicator in definition_indicators:
            if indicator in question_lower:
                # Extract the term after the indicator
                parts = question_lower.split(indicator)
                if len(parts) > 1:
                    term = parts[1].strip().split()[0] if parts[1].strip().split() else ""
                    if term:
                        return f"definition af {term}"
        
        return None
    
    def _extract_calculation_context(self, question: str) -> Optional[str]:
        """Extract context for calculation queries"""
        question_lower = question.lower()
        
        # Look for calculation terms
        calc_terms = ["beregn", "opgør", "udregn", "fastsæt"]
        
        for term in calc_terms:
            if term in question_lower:
                # Create a context query
                if "skat" in question_lower:
                    return "skatteberegning regler"
                elif "fradrag" in question_lower:
                    return "fradragsregler beregning"
                elif "afskrivning" in question_lower:
                    return "afskrivningsregler"
                else:
                    return f"{term} regler"
        
        return None 