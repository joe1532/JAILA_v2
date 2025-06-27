#!/usr/bin/env python3
"""
Enhanced Multi-hop RAG implementation with Graph Integration
Combines multi-hop reasoning with graph navigation for ultimate complex reasoning
"""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from enum import Enum
import re
import time
import logging

# Import existing components following README architecture
from core.rag_system.multihop_rag import MultihopRAG, QueryComplexity, HopResult, MultihopResponse
from core.rag_system.simple_rag import RAGConfig
from core.rag_system.llm.model_interfaces import OpenAIInterface
from core.rag_system.llm.llm_config import LLMConfig, LLMModel
from core.rag_system.multihop_logger import multihop_logger

logger = logging.getLogger(__name__)

@dataclass
class GraphHopResult(HopResult):
    """Extended HopResult with graph information"""
    graph_nodes_used: List[str] = None
    graph_relations_used: List[str] = None
    mapping_strategies_used: List[str] = None
    graph_guided: bool = False

@dataclass
class EnhancedMultihopResponse(MultihopResponse):
    """Extended MultihopResponse with graph integration details"""
    graph_guided_hops: int = 0
    total_graph_nodes: int = 0
    total_graph_relations: int = 0
    graph_paths_explored: List[str] = None

class EnhancedMultihopRAG:
    """
    Enhanced Multi-hop RAG with Graph Integration
    
    Combines the power of multi-hop reasoning with graph navigation
    for ultimate complex legal reasoning capabilities.
    
    Architecture follows README specifications:
    - Uses GraphEnhancedRetriever for graph-guided search
    - Falls back to traditional MultihopRAG when needed
    - Integrates with existing LLM and prompt systems
    """
    
    def __init__(self, config: Optional[RAGConfig] = None, enable_logging: bool = True):
        self.config = config or RAGConfig(verbose=False, max_documents=4)
        self.enable_logging = enable_logging
        
        # Initialize traditional MultihopRAG as fallback
        self.traditional_multihop = MultihopRAG(config, enable_logging)
        
        # Initialize GraphEnhancedRetriever for graph-guided search
        try:
            from core.rag_system.retrieval.graph_enhanced_retriever import GraphEnhancedRetriever
            self.graph_retriever = GraphEnhancedRetriever(verbose=self.config.verbose)
            self.graph_available = True
            if self.config.verbose:
                print("✅ GraphEnhancedRetriever initialized successfully")
        except Exception as e:
            logger.warning(f"GraphEnhancedRetriever not available: {e}")
            self.graph_retriever = None
            self.graph_available = False
        
        # Initialize LLM interface for enhanced decomposition
        llm_config = LLMConfig()
        self.llm = OpenAIInterface(
            config=llm_config,
            model=LLMModel.GPT4O,
            verbose=False
        )
        
        # Initialize centralized prompt manager
        try:
            from core.rag_system.generation.prompt_templates import PromptTemplateManager, PromptType
            self.prompt_manager = PromptTemplateManager(verbose=False)
        except Exception as e:
            logger.warning(f"PromptTemplateManager not available: {e}")
            self.prompt_manager = None
        
        if self.config.verbose:
            print("🧠 Enhanced MultihopRAG initialized with Graph Integration")
    
    def should_use_graph_guidance(self, query: str) -> bool:
        """
        Determine if query should use graph guidance
        Based on README decision triggers for graph search
        """
        if not self.graph_available:
            return False
        
        # Graph Search Decision Triggers from README
        graph_triggers = [
            # Paragraf references
            r'§\s*\d+[A-Z]*',
            r'ligningslovens?\s+§',
            r'kildeskattelovens?\s+§',
            
            # Relationelle queries
            r'koordiner\w*',
            r'relateret\s+til',
            r'forbindelse\s+mellem',
            r'påvirker',
            r'sammenhæng\w*',
            
            # Strukturelle queries
            r'afsnit\s+[IVX]+',
            r'kapitel\s+\d+',
            
            # Multiple paragraffer (complex relationships)
            r'§\s*\d+.*§\s*\d+',  # Multiple § references
        ]
        
        query_lower = query.lower()
        for pattern in graph_triggers:
            if re.search(pattern, query_lower, re.IGNORECASE):
                return True
        
        return False
    
    def analyze_graph_context(self, query: str) -> Dict[str, Any]:
        """
        Step 1: Analyze graph context before query decomposition
        
        Returns graph entities, relations and potential paths for query guidance
        """
        if not self.graph_available:
            return {"entities": [], "relations": [], "paths": [], "has_context": False}
        
        try:
            if self.config.verbose:
                print(f"🔍 Analyzing graph context for: '{query}'")
            
            # Get initial graph results for context analysis
            graph_results = self.graph_retriever.search(query, limit=5, max_hops=1)
            
            if not graph_results:
                return {"entities": [], "relations": [], "paths": [], "has_context": False}
            
            # Extract entities and relations from graph results
            entities = []
            relations = []
            paths = []
            
            for result in graph_results:
                # EnhancedRetrievalResult has chunk_id and other info directly
                if hasattr(result, 'chunk_id') and result.chunk_id:
                    entities.append({
                        "id": result.chunk_id,
                        "type": getattr(result, 'entity_type', 'unknown'),
                        "domain": getattr(result, 'law_context', 'unknown'),
                        "score": result.score
                    })
                    
                # Extract relation information from graph_result if available
                if hasattr(result, 'graph_result') and result.graph_result:
                    if hasattr(result.graph_result, 'relations') and result.graph_result.relations:
                        for relation in result.graph_result.relations:
                            if relation not in relations:
                                relations.append(relation)
            
            # Build potential paths for complex queries
            if len(entities) > 1:
                for i, entity1 in enumerate(entities):
                    for entity2 in entities[i+1:]:
                        path = f"{entity1['id']} → {entity2['id']}"
                        paths.append(path)
            
            context = {
                "entities": entities,
                "relations": relations,
                "paths": paths,
                "has_context": len(entities) > 0
            }
            
            if self.config.verbose:
                print(f"   📊 Found {len(entities)} entities, {len(relations)} relations")
            
            return context
            
        except Exception as e:
            logger.warning(f"Graph context analysis failed: {e}")
            return {"entities": [], "relations": [], "paths": [], "has_context": False}
    
    def execute_graph_guided_hop(self, question: str, hop_number: int, graph_context: Dict[str, Any]) -> GraphHopResult:
        """
        Step 3: Execute individual hop with graph guidance
        
        Uses graph context to enhance retrieval for each sub-question
        """
        if not self.graph_available or not graph_context.get("has_context", False):
            # Fall back to traditional hop execution
            traditional_result = self.traditional_multihop.execute_hop(question, hop_number)
            return GraphHopResult(
                question=traditional_result.question,
                answer=traditional_result.answer,
                confidence=traditional_result.confidence,
                documents=traditional_result.documents,
                hop_number=traditional_result.hop_number,
                graph_nodes_used=[],
                graph_relations_used=[],
                mapping_strategies_used=[],
                graph_guided=False
            )
        
        try:
            if self.config.verbose:
                print(f"🔗 Executing graph-guided hop {hop_number}: '{question}'")
            
            # Step 3a: Enhanced retrieval using graph information
            # First get traditional results using SimpleRAG
            rag_response = self.traditional_multihop.rag.ask(question)
            search_results = rag_response.sources
            
            # Step 3b: Enhance with graph-guided retrieval
            graph_results = []
            if self.graph_retriever:
                try:
                    graph_search_results = self.graph_retriever.search(question, limit=3, max_hops=1)
                    graph_results = graph_search_results or []
                except Exception as e:
                    if self.config.verbose:
                        print(f"   ⚠️ Graph search failed: {e}")
                    graph_results = []
            
            # Step 3c: Combine traditional and graph results
            all_results = search_results[:self.config.max_documents]
            
            # Add graph results if they provide additional context
            for graph_result in graph_results:
                # Convert EnhancedRetrievalResult to format compatible with all_results
                if hasattr(graph_result, 'text') and graph_result.text:
                    chunk_dict = {
                        'content': graph_result.text,
                        'metadata': graph_result.metadata or {},
                        'score': graph_result.score,
                        'chunk_id': graph_result.chunk_id,
                        'title': graph_result.title
                    }
                    # Check if this chunk is already in results (avoid duplicates)
                    chunk_ids_in_results = [r.get('chunk_id', '') for r in all_results if isinstance(r, dict)]
                    if graph_result.chunk_id not in chunk_ids_in_results:
                        all_results.append(chunk_dict)
            
            # Limit total results
            all_results = all_results[:self.config.max_documents + 2]  # Allow a bit more for graph enhancement
            
            # Step 3d: Track graph metadata
            graph_nodes_used = []
            graph_relations_used = []
            mapping_strategies_used = []
            
            for graph_result in graph_results:
                # EnhancedRetrievalResult has chunk_id directly
                if hasattr(graph_result, 'chunk_id') and graph_result.chunk_id:
                    graph_nodes_used.append(graph_result.chunk_id)
                    
                # Extract relations from graph_result if available
                if hasattr(graph_result, 'graph_result') and graph_result.graph_result:
                    if hasattr(graph_result.graph_result, 'relations'):
                        graph_relations_used.extend(graph_result.graph_result.relations or [])
                
                # Extract mapping method
                if hasattr(graph_result, 'mapping_method'):
                    mapping_strategies_used.append(graph_result.mapping_method)
            
            # Remove duplicates
            graph_nodes_used = list(set(graph_nodes_used))
            graph_relations_used = list(set(graph_relations_used))
            mapping_strategies_used = list(set(mapping_strategies_used))
            
            # Step 3e: Generate answer using enhanced context
            context = self.traditional_multihop.rag._build_context(all_results)
            
            # Enhanced prompt that mentions graph context
            graph_context_info = ""
            if graph_nodes_used:
                graph_context_info = f"\n\nGraph-kontekst: Denne information er hentet via juridiske relationer fra {', '.join(graph_nodes_used)}."
            
            prompt = f"""Baseret på den følgende juridiske information, besvar spørgsmålet kort og præcist:

{context}{graph_context_info}

Spørgsmål: {question}

Svar:"""
            
            response = self.llm.generate_text(prompt=prompt)
            answer = response.content.strip()
            
            # Step 3f: Calculate confidence (boost if graph-guided)
            # Handle both dictionary and object formats for scores
            scores = []
            for result in all_results:
                score = 0.5  # Default score
                
                if hasattr(result, 'score'):
                    score = result.score
                elif isinstance(result, dict) and 'score' in result:
                    score = result['score']
                
                # Ensure score is a float
                try:
                    if isinstance(score, str):
                        score = float(score)
                    elif score is None:
                        score = 0.5
                    elif not isinstance(score, (int, float)):
                        score = 0.5
                except (ValueError, TypeError):
                    score = 0.5  # Default if conversion fails
                    
                scores.append(score)
            
            base_confidence = min(scores) if scores else 0.0
            # Small boost for graph guidance
            confidence = min(base_confidence + (0.05 if graph_nodes_used else 0.0), 1.0)
            
            if self.config.verbose:
                print(f"   📊 Hop {hop_number} completed - Graph nodes used: {len(graph_nodes_used)}")
            
            return GraphHopResult(
                question=question,
                answer=answer,
                confidence=confidence,
                documents=all_results,
                hop_number=hop_number,
                graph_nodes_used=graph_nodes_used,
                graph_relations_used=graph_relations_used,
                mapping_strategies_used=mapping_strategies_used,
                graph_guided=len(graph_nodes_used) > 0
            )
            
        except Exception as e:
            logger.warning(f"Graph-guided hop execution failed: {e}")
            # Fall back to traditional execution
            traditional_result = self.traditional_multihop.execute_hop(question, hop_number)
            return GraphHopResult(
                question=traditional_result.question,
                answer=traditional_result.answer,
                confidence=traditional_result.confidence,
                documents=traditional_result.documents,
                hop_number=traditional_result.hop_number,
                graph_nodes_used=[],
                graph_relations_used=[],
                mapping_strategies_used=[],
                graph_guided=False
            )

    def decompose_with_graph_guidance(self, query: str, complexity: QueryComplexity, graph_context: Dict[str, Any]) -> List[str]:
        """
        Step 2: Enhanced query decomposition using graph context
        
        Uses graph relations and entities to guide sub-query generation
        """
        if not self.graph_available or complexity == QueryComplexity.LAV or not graph_context["has_context"]:
            # Fall back to traditional decomposition
            return self.traditional_multihop.decompose_query_with_llm(query, complexity)
        
        try:
            if self.config.verbose:
                print(f"🔗 Using graph-guided decomposition")
            
            # Step 2a: Build graph context description
            entities_desc = []
            for entity in graph_context["entities"][:5]:  # Top 5 entities
                entities_desc.append(f"{entity['id']} ({entity['type']}, {entity['domain']})")
            
            relations_desc = list(set(graph_context["relations"][:5]))  # Top 5 unique relations
            
            graph_context_text = f"""
GRAPH CONTEXT:
- Relevante entities: {', '.join(entities_desc)}
- Identificerede relationer: {', '.join(relations_desc)}
- Potentielle paths: {', '.join(graph_context["paths"][:3])}

Brug denne graph-kontekst til at guide opdeling af spørgsmålet i logiske sub-spørgsmål der følger de juridiske relationer mellem entities.
"""
            
            # Determine number of sub-questions based on complexity
            target_questions = 3 if complexity == QueryComplexity.HIGH else 2
            
            # Step 2b: Use enhanced prompt with graph context
            system_prompt = f"""Du er en juridisk AI-assistent der specialiserer dig i at opdele komplekse juridiske spørgsmål.

{graph_context_text}

Opdel det følgende spørgsmål i {target_questions} logiske sub-spørgsmål der:
1. Følger de juridiske relationer identificeret i graph-konteksten
2. Bygger på hinanden i en logisk rækkefølge
3. Sammen giver et komplet svar på det oprindelige spørgsmål
4. Udnytter de identificerede entities og relationer optimalt

Format dit svar som:
1. [første sub-spørgsmål baseret på primær entity]
2. [andet sub-spørgsmål baseret på relationer]
3. [tredje sub-spørgsmål baseret på sammenligning/synthesis] (kun hvis HIGH complexity)"""

            user_prompt = f"Spørgsmål: {query}"
            
            response = self.llm.generate_text(
                prompt=user_prompt,
                system_prompt=system_prompt
            )
            
            # Step 2c: Parse response to extract sub-questions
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
                return self.traditional_multihop.decompose_query_with_llm(query, complexity)
            
            # Log graph-guided decomposition
            if self.enable_logging:
                multihop_logger.log_decomposition(sub_questions[:target_questions])
                if self.config.verbose:
                    print(f"🔗 Graph-guided decomposition: {len(sub_questions)} sub-questions")
                    for i, q in enumerate(sub_questions[:target_questions], 1):
                        print(f"   {i}. {q}")
            
            return sub_questions[:target_questions]
            
        except Exception as e:
            logger.warning(f"Graph-guided decomposition failed: {e}")
            # Fall back to traditional decomposition
            return self.traditional_multihop.decompose_query_with_llm(query, complexity)

    def ask(self, query: str) -> EnhancedMultihopResponse:
        """
        Main enhanced multi-hop query processing with graph integration
        
        Follows README architecture for query flow and decision logic
        """
        start_time = time.time()
        
        # Start logging session
        if self.enable_logging:
            session_id = multihop_logger.start_session(query)
        
        if self.config.verbose:
            print(f"🧠 Enhanced Multi-hop RAG (Graph Integration) processing: '{query}'")
        
        try:
            # Step 1: Analyze complexity (reuse existing logic)
            complexity = self.traditional_multihop.analyze_complexity(query)
            
            if self.config.verbose:
                print(f"🎯 Complexity: {complexity.value}")
            
            # Step 2: Check if we should use graph guidance
            use_graph_guidance = self.should_use_graph_guidance(query)
            
            if self.config.verbose and use_graph_guidance:
                print(f"🔗 Graph guidance enabled")
            
            # Step 3: Analyze graph context if guidance is enabled
            graph_context = self.analyze_graph_context(query) if use_graph_guidance else {"has_context": False}
            
            # Step 4: Decompose query (with graph guidance if applicable)
            if use_graph_guidance and graph_context["has_context"]:
                sub_questions = self.decompose_with_graph_guidance(query, complexity, graph_context)
                if self.config.verbose:
                    print(f"🔍 Graph-guided decomposition into {len(sub_questions)} sub-questions")
            else:
                sub_questions = self.traditional_multihop.decompose_query_with_llm(query, complexity)
                if self.config.verbose:
                    print(f"🔍 Traditional decomposition into {len(sub_questions)} sub-questions")
            
            # Step 5: Execute hops (with graph guidance if applicable)
            hop_results = []
            for i, question in enumerate(sub_questions, 1):
                if use_graph_guidance and graph_context["has_context"]:
                    # Use graph-guided hop execution
                    hop_result = self.execute_graph_guided_hop(question, i, graph_context)
                else:
                    # Use traditional hop execution
                    traditional_result = self.traditional_multihop.execute_hop(question, i)
                    hop_result = GraphHopResult(
                        question=traditional_result.question,
                        answer=traditional_result.answer,
                        confidence=traditional_result.confidence,
                        documents=traditional_result.documents,
                        hop_number=traditional_result.hop_number,
                        graph_nodes_used=[],
                        graph_relations_used=[],
                        mapping_strategies_used=[],
                        graph_guided=False
                    )
                hop_results.append(hop_result)
            
            # Step 5: Synthesize final answer (reuse existing logic)
            final_answer = self.traditional_multihop.synthesize_answer(query, hop_results)
            
            # Step 6: Calculate overall metrics
            total_confidence = sum(hop.confidence for hop in hop_results) / len(hop_results)
            total_documents = sum(len(hop.documents) for hop in hop_results)
            execution_time = time.time() - start_time
            
            # Count graph-guided hops (decomposition + actual hop executions)
            decomposition_guided = 1 if use_graph_guidance and graph_context["has_context"] else 0
            hop_executions_guided = sum(1 for hop in hop_results if hop.graph_guided)
            graph_guided_hops = decomposition_guided + hop_executions_guided
            
            # Count total graph entities and relations used
            all_graph_nodes = set()
            all_graph_relations = set(graph_context.get("relations", []))
            
            # Add entity IDs from graph context
            for entity in graph_context.get("entities", []):
                if isinstance(entity, dict) and "id" in entity:
                    all_graph_nodes.add(entity["id"])
            
            # Add nodes and relations from hop results
            for hop in hop_results:
                all_graph_nodes.update(hop.graph_nodes_used)
                all_graph_relations.update(hop.graph_relations_used)
            
            total_graph_nodes = len(all_graph_nodes)
            total_graph_relations = len(all_graph_relations)
            
            response = EnhancedMultihopResponse(
                original_query=query,
                complexity=complexity,
                sub_questions=sub_questions,
                hop_results=hop_results,
                final_answer=final_answer,
                total_confidence=total_confidence,
                total_documents=total_documents,
                execution_time=execution_time,
                llm_guided=True,
                graph_guided_hops=graph_guided_hops,
                total_graph_nodes=total_graph_nodes,
                total_graph_relations=len(graph_context.get("relations", [])),
                graph_paths_explored=graph_context.get("paths", [])
            )
            
            if self.config.verbose:
                if graph_guided_hops > 0:
                    guided_types = []
                    if decomposition_guided:
                        guided_types.append("decomposition")
                    if hop_executions_guided:
                        guided_types.append(f"{hop_executions_guided} hop executions")
                    guided_desc = " + ".join(guided_types)
                    print(f"✅ Enhanced multihop completed with graph guidance: {guided_desc}")
                else:
                    print(f"✅ Enhanced multihop completed (traditional mode)")
            
            return response
            
        finally:
            # End logging session
            if self.enable_logging:
                multihop_logger.end_session()
                if self.config.verbose:
                    print(f"📝 Enhanced session logged for analysis") 