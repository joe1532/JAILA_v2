#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Simple RAG Implementation - No hardcoding, fully configurable
"""

import logging
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
import json
import os
import re

logger = logging.getLogger(__name__)

@dataclass
class RAGConfig:
    """Configuration for Simple RAG"""
    # Search configuration
    max_documents: int = 5
    search_type: str = "auto"  # auto, paragraph, semantic, keyword
    
    # LLM configuration  
    model_name: str = "gpt-4o-2024-08-06"
    max_tokens: int = 1000
    temperature: float = 0.1
    
    # Prompt configuration
    prompt_template_path: str = "prompts/simple_rag.json"
    context_separator: str = "\n\n---\n\n"
    
    # Response configuration
    include_sources: bool = True
    include_metadata: bool = True
    
    # Logging
    verbose: bool = False

@dataclass 
class RAGResponse:
    """Response from Simple RAG"""
    answer: str
    sources: List[Dict[str, Any]]
    query: str
    confidence: float
    metadata: Dict[str, Any]

class SimpleRAG:
    """
    Simple RAG implementation - configurable and testable
    
    Design principles:
    - No hardcoded values
    - Configuration-driven
    - Modular components
    - Easy to test and iterate
    """
    
    def __init__(self, config: Optional[RAGConfig] = None):
        """Initialize Simple RAG with configuration"""
        self.config = config or RAGConfig()
        
        # Initialize components
        self.search_engine = None
        self.llm_interface = None
        self.prompt_templates = {}
        
        # Load configuration
        self._load_prompt_templates()
        self._initialize_components()
        
        if self.config.verbose:
            logger.info(f"🚀 SimpleRAG initialized with config: {self.config}")
    
    def _load_prompt_templates(self):
        """Load prompt templates from configuration file"""
        try:
            template_path = self.config.prompt_template_path
            
            # Use default templates if file doesn't exist
            if not os.path.exists(template_path):
                self.prompt_templates = self._get_default_templates()
                if self.config.verbose:
                    logger.info(f"📝 Using default prompt templates")
                return
            
            with open(template_path, 'r', encoding='utf-8') as f:
                self.prompt_templates = json.load(f)
                
            if self.config.verbose:
                logger.info(f"📝 Loaded prompt templates from {template_path}")
                
        except Exception as e:
            logger.warning(f"⚠️ Failed to load prompt templates: {e}")
            self.prompt_templates = self._get_default_templates()
    
    def _get_default_templates(self) -> Dict[str, str]:
        """Get default prompt templates - now using centralized PromptTemplateManager"""
        from core.rag_system.generation.prompt_templates import PromptTemplateManager, PromptType
        
        # Initialize prompt manager
        prompt_manager = PromptTemplateManager(verbose=False)
        
        # Get the single-hop template for simple QA
        single_hop_template = prompt_manager.get_template(PromptType.SINGLE_HOP)
        
        return {
            "simple_qa": {
                "system": single_hop_template.system_prompt,
                "user": single_hop_template.user_template
            },
            "comparison": {
                "system": single_hop_template.system_prompt,
                "user": single_hop_template.user_template
            },
            "explanation": {
                "system": single_hop_template.system_prompt,
                "user": single_hop_template.user_template
            }
        }
    
    def _initialize_components(self):
        """Initialize search engine and LLM interface"""
        try:
            # Initialize search engine
            from core.rag_system.search import SearchEngine
            self.search_engine = SearchEngine(verbose=self.config.verbose)
            
            # Initialize LLM interface
            from core.rag_system.llm import LLMManager, LLMConfig, LLMModel
            
            # Map model name to LLMModel enum
            model_map = {
                "gpt-4o-2024-08-06": LLMModel.GPT4O,
                "gpt-4o-mini": LLMModel.GPT4O_MINI,
                "gpt-4-turbo": LLMModel.GPT4_TURBO,
                "gpt-3.5-turbo": LLMModel.GPT35_TURBO
            }
            
            model_enum = model_map.get(self.config.model_name, LLMModel.GPT4O)
            
            llm_config = LLMConfig(
                model=model_enum,
                max_tokens=self.config.max_tokens,
                temperature=self.config.temperature
            )
            self.llm_interface = LLMManager(llm_config)
            
            if self.config.verbose:
                logger.info(f"✅ Components initialized successfully")
                
        except Exception as e:
            logger.error(f"❌ Failed to initialize components: {e}")
            raise
    
    def ask(self, query: str) -> RAGResponse:
        """
        Process a query and return structured response
        
        Args:
            query: User question
            
        Returns:
            RAGResponse with answer and metadata
        """
        if self.config.verbose:
            logger.info(f"🔍 Processing query: '{query[:50]}...'")
        
        try:
            # Step 0: Check for multi-part questions
            is_multipart, sub_queries = self._detect_multipart_query(query)
            
            if is_multipart and len(sub_queries) > 1:
                return self._handle_multipart_query(query, sub_queries)
            
            # Step 1: Search for relevant documents
            documents = self._search_documents(query)
            
            # Step 1.5: Filter out empty documents (FIXED: prevent empty chunks from reaching LLM)
            filtered_documents = []
            for doc in documents:
                text = doc.get('text') or doc.get('content', '')
                if text and text.strip():
                    filtered_documents.append(doc)
                elif self.config.verbose:
                    title = doc.get('title', 'Unknown')
                    logger.warning(f"⚠️ Filtered out empty document: {title}")
            
            if self.config.verbose and len(filtered_documents) < len(documents):
                logger.info(f"📊 Filtered documents: {len(documents)} → {len(filtered_documents)} (removed {len(documents) - len(filtered_documents)} empty)")
            
            # Step 2: Build context from filtered documents
            context = self._build_context(filtered_documents)
            
            # Step 3: Select appropriate prompt template
            template_key = self._select_template(query)
            
            # Step 4: Generate answer
            answer = self._generate_answer(query, context, template_key)
            
            # Step 5: Calculate confidence score (use filtered documents)
            confidence = self._calculate_confidence(query, filtered_documents, answer)
            
            # Step 6: Build response (use filtered documents)
            response = RAGResponse(
                answer=answer,
                sources=filtered_documents,
                query=query,
                confidence=confidence,
                metadata={
                    "template_used": template_key,
                    "document_count": len(filtered_documents),
                    "original_document_count": len(documents),
                    "empty_documents_filtered": len(documents) - len(filtered_documents),
                    "search_type": self.config.search_type,
                    "model_used": self.config.model_name
                }
            )
            
            if self.config.verbose:
                logger.info(f"✅ Query processed successfully. Confidence: {confidence:.2f}")
            
            return response
            
        except Exception as e:
            logger.error(f"❌ Query processing failed: {e}")
            raise
    
    def _search_documents(self, query: str) -> List[Dict[str, Any]]:
        """Search for relevant documents with smart multi-paragraph handling"""
        try:
            # Check if this is a comparison query with multiple paragraphs
            if self._is_comparison_query(query):
                return self._search_comparison_documents(query)
            else:
                # Standard search for single paragraph/concept queries
                documents = self.search_engine.search(
                    query=query, 
                    limit=self.config.max_documents,
                    search_type=self.config.search_type
                )
                
                if self.config.verbose:
                    logger.info(f"📚 Found {len(documents)} documents")
                
                return documents
            
        except Exception as e:
            logger.error(f"❌ Document search failed: {e}")
            return []
    
    def _is_comparison_query(self, query: str) -> bool:
        """Check if query is asking for comparison between multiple legal sections"""
        # Count paragraph references (§ X)
        paragraph_pattern = r'§\s*(\d+(?:\s*[A-Z])?)'
        paragraphs = re.findall(paragraph_pattern, query, re.IGNORECASE)
        
        # Check for comparison words AND multiple paragraphs
        comparison_words = ['forskel', 'mellem', 'sammenlign', 'kontra', 'vs', 'versus']
        has_comparison = any(word in query.lower() for word in comparison_words)
        
        return has_comparison and len(paragraphs) >= 2
    
    def _search_comparison_documents(self, query: str) -> List[Dict[str, Any]]:
        """Search for documents when comparing multiple legal sections"""
        if self.config.verbose:
            logger.info(f"🔄 Multi-paragraph comparison search for: '{query}'")
        
        # Extract all paragraph references
        paragraph_pattern = r'§\s*(\d+(?:\s*[A-Z])?)'
        paragraphs = re.findall(paragraph_pattern, query, re.IGNORECASE)
        
        all_documents = []
        seen_chunk_ids = set()
        
        # Search for each paragraph individually
        documents_per_paragraph = max(2, self.config.max_documents // len(paragraphs)) if paragraphs else 3
        
        for paragraph in paragraphs:
            # Build search query for this paragraph - keep original context from query
            if f"§ {paragraph}" in query:
                # Extract context around this paragraph from the original query
                para_context_pattern = f'[^§]*§\\s*{re.escape(paragraph)}[^§]*'
                para_context = re.search(para_context_pattern, query, re.IGNORECASE)
                if para_context:
                    search_query = para_context.group(0).strip()
                else:
                    search_query = f"§ {paragraph}"
            else:
                search_query = f"§ {paragraph}"
            
            if self.config.verbose:
                logger.info(f"  🔍 Searching for paragraph: '{search_query}'")
            
            # Search for this specific paragraph
            try:
                docs = self.search_engine.search(
                    query=search_query,
                    limit=documents_per_paragraph,
                    search_type=self.config.search_type
                )
                
                # Add unique documents
                for doc in docs:
                    chunk_id = doc.get('chunk_id', '')
                    if chunk_id and chunk_id not in seen_chunk_ids:
                        all_documents.append(doc)
                        seen_chunk_ids.add(chunk_id)
                
                if self.config.verbose:
                    logger.info(f"    ✅ Found {len(docs)} documents for § {paragraph}")
                    
            except Exception as e:
                if self.config.verbose:
                    logger.warning(f"    ❌ Search failed for § {paragraph}: {e}")
        
        # Limit total results
        final_documents = all_documents[:self.config.max_documents]
        
        if self.config.verbose:
            logger.info(f"📚 Total comparison documents: {len(final_documents)}")
            
        return final_documents
    
    def _detect_multipart_query(self, query: str) -> tuple[bool, List[str]]:
        """FIXED: Much more restrictive multi-part query detection"""
        if self.config.verbose:
            logger.info(f"🔍 Analyzing query for multi-part structure: '{query[:50]}...'")
        
        # FIXED: Only detect ACTUAL multi-question patterns (much more restrictive)
        # Check for explicit separators first (but not the general multiple ? pattern)
        explicit_separators = [
            r';\s*(?:og\s+)?(?:hvad|hvordan|hvornår|hvor|hvilke|kan|skal)',  # Semicolon + (og) + question word
            r'\?\s+(?:og\s+)?(?:hvad|hvordan|hvornår|hvor|hvilke)',  # Question mark + space + (og) + question word
        ]
        
        import re
        for pattern in explicit_separators:
            matches = re.findall(pattern, query, re.IGNORECASE)
            if matches:
                if self.config.verbose:
                    logger.info(f"  ✅ Found explicit separator pattern: {pattern} → {len(matches)} matches")
                return self._split_multipart_query(query)
        
        # FIXED: Only split multiple paragraphs if they're CLEARLY separate questions
        paragraph_refs = re.findall(r'§\s*(\d+(?:\s*[A-Z])?)', query, re.IGNORECASE)
        if len(paragraph_refs) >= 3:  # Raised threshold from 2 to 3
            # Check if it's a comparison vs multiple independent questions
            comparison_words = ['forskel', 'mellem', 'sammenlign', 'kontra', 'vs', 'adskiller']
            is_comparison = any(word in query.lower() for word in comparison_words)
            
            # Only split if NOT a comparison AND has clear question separators
            if (not is_comparison and 
                (';' in query or '?' in query[:-1] or re.search(r'\d+\.', query))):
                return self._split_by_legal_context(query, paragraph_refs)
        
        # FIXED: Check for enumerated questions (1., 2., etc.) - more specific
        # Look for patterns like "1. Hvad..." and "2. Hvad..." 
        enum_pattern = r'(?:\d+\.|\d+\))\s*(?:hvad|hvordan|hvornår|hvor|hvilke)'
        enum_matches = re.findall(enum_pattern, query, re.IGNORECASE)
        
        # Also check for question mark followed by number
        question_number_pattern = r'\?\s*\d+\.\s*(?:hvad|hvordan|hvornår|hvor|hvilke)'
        question_number_matches = re.findall(question_number_pattern, query, re.IGNORECASE)
        
        total_enum_matches = len(enum_matches) + len(question_number_matches)
        
        if total_enum_matches >= 2:
            if self.config.verbose:
                logger.info(f"  ✅ Found enumerated questions: {total_enum_matches} total ({len(enum_matches)} direct, {len(question_number_matches)} after ?)")
            return self._split_enumerated_query(query)
        
        # FIXED: Much more restrictive conjunction detection
        # Only split on VERY explicit multi-question conjunctions
        explicit_multi_conjunctions = [
            r'\bsamtidig\s*,\s*(?:hvad|hvordan)',  # "samtidig, hvad..."
            r'\bydermere\s*,\s*(?:hvad|hvordan)',  # "ydermere, hvad..."
            r'\bdesuden\s*,\s*(?:hvad|hvordan)',   # "desuden, hvad..."
        ]
        
        for pattern in explicit_multi_conjunctions:
            if re.search(pattern, query, re.IGNORECASE):
                if self.config.verbose:
                    logger.info("  ✅ Found EXPLICIT multi-question conjunction")
                return self._split_multipart_query(query)
        
        # FALLBACK: Check for multiple question marks (but only if no enumeration found)
        multiple_questions_pattern = r'\?\s*.*\?\s*'
        if re.search(multiple_questions_pattern, query, re.IGNORECASE):
            if self.config.verbose:
                logger.info("  ✅ Found multiple question marks (fallback)")
            return self._split_multipart_query(query)
        
        # DEFAULT: Most queries are now single queries (FIXED!)
        return False, [query]
    
    def _split_multipart_query(self, query: str) -> tuple[bool, List[str]]:
        """Split query into multiple parts using enhanced separators"""
        import re
        
        # Enhanced separators with context awareness
        primary_separators = [
            r'\?\s*(?=(?:hvad|hvordan|hvornår|hvor|hvilke|kan|skal))',  # ? followed by question word
            r';\s*(?=(?:hvad|hvordan|hvornår|hvor|hvilke|kan|skal))',   # ; followed by question word
            r'\.\s*(?=(?:[A-ZÆØÅ].*(?:hvad|hvordan|hvornår|hvor|hvilke|kan|skal)))', # . + capital + question
        ]
        
        secondary_separators = [
            r'\s+og\s+(?=(?:hvad|hvordan|hvornår|hvor|hvilke))',
            r'\s+samt\s+(?=(?:hvad|hvordan|hvornår|hvor|hvilke))',  
            r'\s+ydermere\s*,?\s*(?=(?:hvad|hvordan|hvornår|hvor|hvilke))',
            r'\s+desuden\s*,?\s*(?=(?:hvad|hvordan|hvornår|hvor|hvilke))'
        ]
        
        # Try primary separators first
        parts = [query]
        for separator_pattern in primary_separators:
            new_parts = []
            for part in parts:
                if re.search(separator_pattern, part, re.IGNORECASE):
                    split_parts = re.split(separator_pattern, part, flags=re.IGNORECASE)
                    new_parts.extend([p.strip() for p in split_parts if p.strip()])
                else:
                    new_parts.append(part)
            parts = new_parts
        
        # If no primary splits, try secondary
        if len(parts) == 1:
            for separator_pattern in secondary_separators:
                new_parts = []
                for part in parts:
                    if re.search(separator_pattern, part, re.IGNORECASE):
                        split_parts = re.split(separator_pattern, part, flags=re.IGNORECASE)
                        new_parts.extend([p.strip() for p in split_parts if p.strip()])
                    else:
                        new_parts.append(part)
                parts = new_parts
                if len(parts) > 1:
                    break
        
        # Clean and validate parts
        question_parts = []
        for part in parts:
            part = part.strip()
            if len(part.split()) >= 3:  # Meaningful length
                # Ensure part ends with ? if it looks like a question
                if not part.endswith('?'):
                    question_words = ['hvad', 'hvordan', 'hvornår', 'hvor', 'hvilke', 'kan', 'skal']
                    if any(part.lower().startswith(word) for word in question_words):
                        part += '?'
                question_parts.append(part)
        
        is_multipart = len(question_parts) > 1
        
        if self.config.verbose and is_multipart:
            logger.info(f"  📋 Split into {len(question_parts)} parts:")
            for i, part in enumerate(question_parts, 1):
                logger.info(f"    {i}. '{part[:40]}...'")
        
        return is_multipart, question_parts
    
    def _split_by_legal_context(self, query: str, paragraph_refs: List[str]) -> tuple[bool, List[str]]:
        """Split query based on different legal contexts/paragraphs"""
        import re
        
        # Extract context around each paragraph reference
        parts = []
        query_lower = query.lower()
        
        # Check if different laws are mentioned
        laws_mentioned = []
        law_patterns = {
            'kildeskatteloven': r'kildeskatteloven[s]?',
            'ligningsloven': r'ligningsloven[s]?', 
            'aktieavancebeskatningsloven': r'aktieavancebeskatningsloven[s]?',
            'selskabsskatteloven': r'selskabsskatteloven[s]?'
        }
        
        for law_name, pattern in law_patterns.items():
            if re.search(pattern, query_lower):
                laws_mentioned.append(law_name)
        
        # If multiple laws mentioned, likely separate questions
        if len(laws_mentioned) >= 2:
            # Try to split by law names
            for law in laws_mentioned[1:]:  # Skip first law
                pattern = law_patterns[law]
                if re.search(pattern, query, re.IGNORECASE):
                    split_point = re.search(pattern, query, re.IGNORECASE).start()
                    # Look for natural break before this law mention
                    context_before = query[:split_point].rstrip()
                    context_after = query[split_point:].strip()
                    
                    if len(context_before.split()) >= 3 and len(context_after.split()) >= 3:
                        return True, [context_before + '?', context_after]
        
        # If no clear law-based split, check for conjunction-based splits
        conjunction_splits = [
            r'\s+og\s+(?=[^,]*§)',  # "og" followed by paragraph reference
            r'\s+samt\s+(?=[^,]*§)',  # "samt" followed by paragraph reference
        ]
        
        for pattern in conjunction_splits:
            match = re.search(pattern, query, re.IGNORECASE)
            if match:
                split_point = match.start()
                part1 = query[:split_point].strip()
                part2 = query[split_point + len(match.group()):].strip()
                
                if len(part1.split()) >= 3 and len(part2.split()) >= 3:
                    # Ensure both parts have question format
                    if not part1.endswith('?'):
                        part1 += '?'
                    if not part2.endswith('?'):
                        part2 += '?'
                    return True, [part1, part2]
        
        return False, [query]
    
    def _split_enumerated_query(self, query: str) -> tuple[bool, List[str]]:
        """Split query with enumerated questions (1., 2., etc.)"""
        import re
        
        # Find enumeration patterns
        enum_pattern = r'(?:\d+\.|\d+\))\s*'
        splits = list(re.finditer(enum_pattern, query))
        
        if len(splits) < 2:
            return False, [query]
        
        parts = []
        for i, match in enumerate(splits):
            start = match.start()
            end = splits[i + 1].start() if i + 1 < len(splits) else len(query)
            
            part = query[start:end].strip()
            # Remove enumeration prefix
            part = re.sub(r'^\d+[.\)]\s*', '', part)
            
            if len(part.split()) >= 3:
                if not part.endswith('?'):
                    part += '?'
                parts.append(part)
        
        return len(parts) > 1, parts
    
    def _handle_multipart_query(self, original_query: str, sub_queries: List[str]) -> RAGResponse:
        """Enhanced multi-part query handling with improved document search and confidence scoring"""
        if self.config.verbose:
            logger.info(f"🔄 Processing multi-part query with {len(sub_queries)} sub-questions")
        
        # Process each sub-query with enhanced search
        sub_responses = []
        all_documents = []
        seen_chunk_ids = set()
        query_specific_docs = {}  # Track which docs belong to which query
        
        # Calculate documents per sub-query (ensure each gets fair share)
        docs_per_query = max(2, self.config.max_documents // len(sub_queries))
        
        for i, sub_query in enumerate(sub_queries, 1):
            if self.config.verbose:
                logger.info(f"  📋 Sub-query {i}: '{sub_query[:40]}...'")
            
            try:
                # Enhanced document search for sub-query
                docs = self._enhanced_multipart_search(sub_query, docs_per_query)
                query_specific_docs[i] = docs
                
                # Track document quality for this sub-query
                doc_quality_score = self._assess_document_quality(sub_query, docs)
                
                # Add unique documents with quality scoring
                unique_docs_added = 0
                for doc in docs:
                    chunk_id = doc.get('chunk_id', '')
                    if chunk_id and chunk_id not in seen_chunk_ids:
                        # Add metadata about which query this doc serves
                        doc['serving_query'] = i
                        doc['query_text'] = sub_query
                        all_documents.append(doc)
                        seen_chunk_ids.add(chunk_id)
                        unique_docs_added += 1
                
                # Generate answer for this sub-query
                context = self._build_context(docs)
                template_key = self._select_template(sub_query)
                answer = self._generate_answer(sub_query, context, template_key)
                
                # Enhanced sub-response with quality metrics
                import re
                sub_responses.append({
                    'query': sub_query,
                    'answer': answer,
                    'template': template_key,
                    'documents': len(docs),
                    'unique_documents': unique_docs_added,
                    'doc_quality': doc_quality_score,
                    'answer_length': len(answer),
                    'has_legal_refs': bool(re.search(r'§\s*\d+', answer, re.IGNORECASE))
                })
                
                if self.config.verbose:
                    logger.info(f"    ✅ Sub-query {i}: {len(docs)} docs, {unique_docs_added} unique, quality: {doc_quality_score:.2f}")
                
            except Exception as e:
                logger.warning(f"❌ Sub-query {i} failed: {e}")
                sub_responses.append({
                    'query': sub_query,
                    'answer': f"Kunne ikke besvare: {e}",
                    'template': 'simple_qa',
                    'documents': 0,
                    'unique_documents': 0,
                    'doc_quality': 0.0,
                    'answer_length': 0,
                    'has_legal_refs': False
                })
        
        # Synthesize final answer with enhanced context awareness
        final_answer = self._synthesize_multipart_answer(original_query, sub_responses)
        
        # Enhanced confidence calculation
        confidence = self._calculate_enhanced_multipart_confidence(sub_responses, all_documents, original_query)
        
        # Smart document prioritization for final response
        final_documents = self._prioritize_multipart_documents(all_documents, sub_responses)[:self.config.max_documents]
        
        response = RAGResponse(
            answer=final_answer,
            sources=final_documents,
            query=original_query,
            confidence=confidence,
            metadata={
                "template_used": "multipart",
                "sub_queries": len(sub_queries),
                "successful_sub_queries": len([r for r in sub_responses if r['documents'] > 0]),
                "document_count": len(final_documents),
                "total_documents_found": len(all_documents),
                "search_type": self.config.search_type,
                "model_used": self.config.model_name,
                "avg_doc_quality": sum(r['doc_quality'] for r in sub_responses) / len(sub_responses) if sub_responses else 0
            }
        )
        
        if self.config.verbose:
            success_rate = len([r for r in sub_responses if r['documents'] > 0]) / len(sub_responses)
            logger.info(f"✅ Multi-part query processed. Parts: {len(sub_queries)}, Success: {success_rate:.1%}, Confidence: {confidence:.2f}")
        
        return response
    
    def _enhanced_multipart_search(self, sub_query: str, docs_per_query: int) -> List[Dict[str, Any]]:
        """Enhanced document search for multi-part queries with better targeting"""
        import re
        
        # Check if this sub-query has specific legal references
        paragraph_refs = re.findall(r'§\s*(\d+(?:\s*[A-Z])?)', sub_query, re.IGNORECASE)
        
        if paragraph_refs:
            # For specific legal references, use targeted search
            if self.config.verbose:
                logger.info(f"    🎯 Targeted search for legal references: {paragraph_refs}")
            
            return self._search_documents(sub_query)
        else:
            # For general questions, use broader search with more documents
            if self.config.verbose:
                logger.info(f"    🔍 Broad search for general question")
            
            # Temporarily increase document limit for better coverage
            original_limit = self.config.max_documents
            self.config.max_documents = docs_per_query + 2  # Slight buffer
            docs = self._search_documents(sub_query)
            self.config.max_documents = original_limit  # Restore
            
            return docs
    
    def _prioritize_multipart_documents(self, documents: List[Dict[str, Any]], sub_responses: List[Dict]) -> List[Dict[str, Any]]:
        """Prioritize documents for multi-part response based on quality and relevance"""
        if not documents:
            return documents
        
        # Score each document based on multiple factors
        scored_docs = []
        
        for doc in documents:
            score = 0.0
            
            # Base score from search relevance (if available)
            base_score = doc.get('score', 0.5)
            score += base_score * 0.3
            
            # Bonus for legal specificity
            if doc.get('paragraph'):
                score += 0.2
            if doc.get('stk'):
                score += 0.1
            if doc.get('nr'):
                score += 0.1
            
            # Bonus for serving successful sub-queries
            serving_query = doc.get('serving_query', 0)
            if serving_query > 0 and serving_query <= len(sub_responses):
                sub_response = sub_responses[serving_query - 1]
                if sub_response['documents'] > 0:
                    score += 0.2  # Successful query bonus
                if sub_response.get('has_legal_refs', False):
                    score += 0.1  # Legal reference bonus
            
            # Penalty for very short content - Handle both text and content fields
            content = doc.get('text') or doc.get('content', '')
            content_length = len(content) if content else 0
            if content_length < 100:
                score -= 0.1
            elif content_length > 500:
                score += 0.1
            
            scored_docs.append((score, doc))
        
        # Sort by score (descending) and return documents
        scored_docs.sort(key=lambda x: x[0], reverse=True)
        return [doc for score, doc in scored_docs]
    
    def _calculate_enhanced_multipart_confidence(self, sub_responses: List[Dict], documents: List[Dict], original_query: str) -> float:
        """Enhanced confidence calculation for multi-part queries"""
        if not sub_responses:
            return 0.0
        
        # Base confidence from sub-query success rate
        successful_responses = [r for r in sub_responses if r['documents'] > 0]
        success_rate = len(successful_responses) / len(sub_responses)
        base_confidence = success_rate * 0.6  # Base from success
        
        # Quality bonus from document quality scores
        if successful_responses:
            avg_doc_quality = sum(r.get('doc_quality', 0) for r in successful_responses) / len(successful_responses)
            base_confidence += avg_doc_quality * 0.2
        
        # Answer quality bonus
        if successful_responses:
            # Check for legal references in answers
            legal_ref_count = sum(1 for r in successful_responses if r.get('has_legal_refs', False))
            legal_ref_ratio = legal_ref_count / len(successful_responses)
            base_confidence += legal_ref_ratio * 0.1
            
            # Check for adequate answer length
            avg_answer_length = sum(r.get('answer_length', 0) for r in successful_responses) / len(successful_responses)
            if avg_answer_length >= 200:
                base_confidence += 0.05
        
        # Document diversity bonus
        unique_docs_ratio = len(documents) / (len(sub_responses) * 3) if sub_responses else 0
        if unique_docs_ratio >= 0.8:
            base_confidence += 0.05
        
        # Complexity penalty
        if len(sub_responses) > 3:
            base_confidence -= 0.05
        elif len(sub_responses) > 4:
            base_confidence -= 0.1
        
        return max(0.2, min(1.0, base_confidence))  # Ensure reasonable bounds
    
    def _synthesize_multipart_answer(self, original_query: str, sub_responses: List[Dict]) -> str:
        """Synthesize answers from multiple sub-queries into coherent response"""
        if not sub_responses:
            return "Ingen svar kunne genereres."
        
        if len(sub_responses) == 1:
            return sub_responses[0]['answer']
        
        # Build structured multi-part answer
        answer_parts = [f"Baseret på dit sammensatte spørgsmål:\n"]
        
        for i, response in enumerate(sub_responses, 1):
            query = response['query']
            answer = response['answer']
            
            answer_parts.append(f"**{i}. {query}**")
            answer_parts.append(f"{answer}\n")
        
        # Add synthesis if multiple parts
        if len(sub_responses) > 1:
            answer_parts.append("**Sammenfatning:**")
            answer_parts.append("De ovenstående bestemmelser hænger sammen i det samlede danske skattesystem og skal ses i sammenhæng når du vurderer din konkrete situation.")
        
        return "\n".join(answer_parts)
    
    def _calculate_multipart_confidence(self, sub_responses: List[Dict], documents: List[Dict]) -> float:
        """Calculate confidence for multi-part responses"""
        if not sub_responses:
            return 0.0
        
        # Average confidence of successful sub-responses
        successful_responses = [r for r in sub_responses if r['documents'] > 0]
        
        if not successful_responses:
            return 0.2
        
        # Base confidence from success rate
        success_rate = len(successful_responses) / len(sub_responses)
        base_confidence = success_rate * 0.7
        
        # Document diversity bonus
        if len(documents) >= len(sub_responses) * 2:
            base_confidence += 0.1
        
        # Penalty for too many sub-queries (complexity)
        if len(sub_responses) > 3:
            base_confidence -= 0.1
        
        return max(0.0, min(1.0, base_confidence))
    
    def _build_context(self, documents: List[Dict[str, Any]]) -> str:
        """Build context string from documents with empty chunk filtering"""
        if not documents:
            return "Ingen relevante dokumenter fundet."
        
        context_parts = []
        valid_doc_count = 0
        
        for doc in documents:
            # Extract document information
            title = doc.get('title', 'Dokument uden titel')
            # Handle both text and content fields for DJV compatibility
            text = doc.get('text') or doc.get('content', '')
            
            # FIXED: Filter out empty chunks (same as multihop_logger fix)
            if not text or not text.strip():
                if self.config.verbose:
                    logger.warning(f"⚠️ Skipping empty chunk: {title}")
                continue
            
            paragraph = doc.get('paragraph', '')
            stk = doc.get('stk', '')
            nr = doc.get('nr', '')
            
            # Build reference string
            ref_parts = []
            if paragraph:
                ref_parts.append(paragraph)
            if stk:
                ref_parts.append(f"stk. {stk}")
            if nr:
                ref_parts.append(f"nr. {nr}")
            
            reference = f" ({', '.join(ref_parts)})" if ref_parts else ""
            
            # Format document with incremented counter for valid docs only
            valid_doc_count += 1
            context_part = f"[Dokument {valid_doc_count}] {title}{reference}\n{text}"
            context_parts.append(context_part)
        
        if not context_parts:
            return "Ingen relevante dokumenter med indhold fundet."
        
        return self.config.context_separator.join(context_parts)
    
    def _select_template(self, query: str) -> str:
        """Enhanced template selection with better pattern recognition"""
        query_lower = query.lower()
        
        # 1. Comparison template detection
        comparison_words = ['forskel', 'mellem', 'sammenlign', 'kontra', 'vs', 'versus', 'adskiller']
        if any(word in query_lower for word in comparison_words):
            return "comparison"
        
        # 2. Definition/explanation template detection  
        definition_patterns = [
            'hvad er', 'hvad betyder', 'forklar', 'definer', 'definition af',
            'hvad forstås ved', 'hvordan defineres', 'betydning af'
        ]
        if any(pattern in query_lower for pattern in definition_patterns):
            return "explanation"
        
        # 3. Process/procedure template detection
        process_patterns = [
            'hvordan', 'hvorledes', 'fremgangsmåde', 'proces', 'procedure',
            'skal jeg', 'kan jeg', 'hvordan gør'
        ]
        if any(pattern in query_lower for pattern in process_patterns):
            return "explanation"
        
        # 4. Legal analysis template detection
        analysis_patterns = [
            'juridiske implikationer', 'konsekvenser', 'påvirker', 'indvirkning',
            'anvendelse af', 'hvilke regler', 'lovgivning om'
        ]
        if any(pattern in query_lower for pattern in analysis_patterns):
            return "explanation"
        
        # 5. Specific paragraph lookup (simple Q&A)
        import re
        if re.search(r'§\s*\d+', query) and len(query.split()) <= 5:
            return "simple_qa"
        
        # 6. Default to explanation for complex queries
        if len(query.split()) > 8:
            return "explanation"
        else:
            return "simple_qa"
    
    def _generate_answer(self, query: str, context: str, template_key: str) -> str:
        """Generate answer using LLM"""
        try:
            # Get prompt template
            template = self.prompt_templates.get(template_key, self.prompt_templates["simple_qa"])
            
            # Format prompt
            system_prompt = template["system"]
            # Use correct variable names for the centralized template system
            user_prompt = template["user"].format(question=query, documents=context)
            
            # Generate answer
            response = self.llm_interface.generate(
                prompt=user_prompt,
                system_prompt=system_prompt
            )
            
            return response.content
            
        except Exception as e:
            logger.error(f"❌ Answer generation failed: {e}")
            return f"Beklager, kunne ikke generere svar: {e}"
    
    def _calculate_confidence(self, query: str, documents: List[Dict], answer: str) -> float:
        """Enhanced confidence calculation with multiple factors"""
        confidence = 0.2  # Base confidence (more conservative)
        
        # 1. Document Quality Assessment (0-0.2)
        doc_quality_score = self._assess_document_quality(query, documents)
        confidence += doc_quality_score * 0.2
        
        # 2. Answer Quality Assessment (0-0.25)
        answer_quality_score = self._assess_answer_quality(answer, documents)
        confidence += answer_quality_score * 0.25
        
        # 3. Query-Document Alignment (0-0.25)
        alignment_score = self._assess_query_document_alignment(query, documents)
        confidence += alignment_score * 0.25
        
        # 4. Legal Specificity Bonus (0-0.1)
        specificity_score = self._assess_legal_specificity(query, documents, answer)
        confidence += specificity_score * 0.1
        
        return max(0.0, min(1.0, confidence))
    
    def _assess_document_quality(self, query: str, documents: List[Dict]) -> float:
        """Assess quality of retrieved documents (0-1)"""
        if not documents:
            return 0.0
        
        score = 0.0
        
        # Document count factor
        if len(documents) >= 4:
            score += 0.4
        elif len(documents) >= 2:
            score += 0.3
        elif len(documents) >= 1:
            score += 0.2
        
        # Specific legal references
        has_paragraphs = sum(1 for doc in documents if doc.get('paragraph'))
        score += min(0.3, has_paragraphs * 0.1)
        
        # Document diversity (different paragraph coverage)
        unique_paragraphs = set(doc.get('paragraph', '') for doc in documents if doc.get('paragraph'))
        if len(unique_paragraphs) >= 2:
            score += 0.3  # Good coverage of different paragraphs
        elif len(unique_paragraphs) >= 1:
            score += 0.1
        
        return min(1.0, score)
    
    def _assess_answer_quality(self, answer: str, documents: List[Dict]) -> float:
        """Assess quality of generated answer (0-1)"""
        if not answer or len(answer) < 50:
            return 0.0
        
        score = 0.0
        
        # Answer length appropriateness
        if 200 <= len(answer) <= 1500:
            score += 0.3
        elif 100 <= len(answer) <= 2000:
            score += 0.2
        elif len(answer) >= 50:
            score += 0.1
        
        # Structure indicators
        if any(indicator in answer for indicator in ['1.', '2.', '•', '-']):
            score += 0.2  # Structured answer
        
        # Legal terminology usage
        legal_terms = ['bestemmelse', 'paragraf', 'stykke', 'nummer', 'lov', 'regler', 'skattepligt']
        legal_count = sum(1 for term in legal_terms if term in answer.lower())
        score += min(0.3, legal_count * 0.05)
        
        # Reference to sources
        if '[Dokument' in answer:
            score += 0.2
        
        return min(1.0, score)
    
    def _assess_query_document_alignment(self, query: str, documents: List[Dict]) -> float:
        """Assess how well documents match the query (0-1)"""
        if not documents:
            return 0.0
        
        import re
        
        # Extract paragraph references from query
        query_paragraphs = set(re.findall(r'§\s*(\d+(?:\s*[A-Z])?)', query, re.IGNORECASE))
        
        if not query_paragraphs:
            return 0.7  # Non-specific query, assume reasonable match
        
        # Check if documents contain the requested paragraphs
        doc_paragraphs = set()
        for doc in documents:
            para = doc.get('paragraph', '')
            if para:
                # Extract paragraph number from document
                para_match = re.search(r'§\s*(\d+(?:\s*[A-Z])?)', para, re.IGNORECASE)
                if para_match:
                    doc_paragraphs.add(para_match.group(1))
        
        if not doc_paragraphs:
            return 0.3  # No clear paragraph matches
        
        # Calculate overlap
        intersection = query_paragraphs.intersection(doc_paragraphs)
        if len(intersection) == len(query_paragraphs):
            return 1.0  # Perfect match
        elif len(intersection) > 0:
            return 0.5 + (len(intersection) / len(query_paragraphs)) * 0.5
        else:
            return 0.2  # No paragraph matches
    
    def _assess_legal_specificity(self, query: str, documents: List[Dict], answer: str) -> float:
        """Assess specificity of legal content (0-1)"""
        score = 0.0
        
        # Specific legal references in query
        import re
        if re.search(r'§\s*\d+', query):
            score += 0.3
        if re.search(r'stk\.\s*\d+', query):
            score += 0.2
        if re.search(r'nr\.\s*\d+', query):
            score += 0.2
        
        # Law name specificity
        law_names = ['kildeskatteloven', 'ligningsloven', 'aktieavancebeskatningsloven']
        if any(law in query.lower() for law in law_names):
            score += 0.3
        
        return min(1.0, score)
    
    def batch_ask(self, queries: List[str]) -> List[RAGResponse]:
        """Process multiple queries"""
        responses = []
        
        for query in queries:
            try:
                response = self.ask(query)
                responses.append(response)
            except Exception as e:
                logger.error(f"❌ Failed to process query '{query}': {e}")
                # Add error response
                error_response = RAGResponse(
                    answer=f"Fejl ved behandling af spørgsmål: {e}",
                    sources=[],
                    query=query,
                    confidence=0.0,
                    metadata={"error": str(e)}
                )
                responses.append(error_response)
        
        return responses

    def ask_multihop(self, query: str) -> 'MultihopResponse':
        """
        Enhanced query processing with multi-hop reasoning for complex legal queries
        """
        from dataclasses import dataclass
        from typing import List
        
        @dataclass
        class HopResult:
            hop_number: int
            query: str
            answer: str
            confidence: float
            documents: List[Dict[str, Any]]
            is_complete: bool

        @dataclass  
        class MultihopResponse:
            original_query: str
            hops: List[HopResult]
            final_answer: str
            total_confidence: float
            metadata: Dict[str, Any]
        
        # Analyze query complexity
        complexity, use_multihop = self._analyze_query_complexity(query)
        
        if not use_multihop:
            # Use standard single-hop processing
            response = self.ask(query)
            hop = HopResult(
                hop_number=1, 
                query=query, 
                answer=response.answer, 
                confidence=response.confidence, 
                documents=response.sources, 
                is_complete=True
            )
            return MultihopResponse(
                original_query=query, 
                hops=[hop], 
                final_answer=response.answer, 
                total_confidence=response.confidence, 
                metadata={"multihop_type": "single", "complexity": complexity}
            )
        
        # Perform multi-hop reasoning
        if self.config.verbose:
            print(f"🔄 Using multi-hop reasoning (complexity: {complexity})")
        
        hops = []
        all_documents = []
        
        # Simple decomposition
        sub_queries = self._decompose_query(query)
        
        for i, sub_query in enumerate(sub_queries[:3], 1):  # Max 3 hops
            if self.config.verbose:
                print(f"🔍 Hop {i}: {sub_query}")
                
            response = self.ask(sub_query)
            
            hop = HopResult(
                hop_number=i,
                query=sub_query,
                answer=response.answer,
                confidence=response.confidence,
                documents=response.sources,
                is_complete=i == len(sub_queries) or response.confidence > 0.8
            )
            
            hops.append(hop)
            all_documents.extend(response.sources)
        
        # Synthesize final answer
        final_answer = self._synthesize_multihop_answer(query, hops)
        total_confidence = sum(h.confidence for h in hops) / len(hops) if hops else 0
        
        return MultihopResponse(
            original_query=query,
            hops=hops,
            final_answer=final_answer,
            total_confidence=total_confidence,
            metadata={
                "multihop_type": "sequential", 
                "complexity": complexity,
                "total_hops": len(hops),
                "total_documents": len(all_documents)
            }
        )
    
    def _analyze_query_complexity(self, query: str) -> Tuple[str, bool]:
        """Analyze query complexity to determine if multi-hop is needed"""
        import re
        
        # Check for comparison patterns
        if re.search(r'forskellen.*mellem.*og', query, re.IGNORECASE):
            return "HIGH", True
        if re.search(r'hvordan.*påvirker', query, re.IGNORECASE):
            return "HIGH", True
        if re.search(r'sammenhæng.*mellem', query, re.IGNORECASE):
            return "HIGH", True
        if re.search(r'både.*og', query, re.IGNORECASE):
            return "HIGH", True
        
        # Check for multiple paragraphs
        paragraph_count = len(re.findall(r'§\s*\d+', query))
        if paragraph_count >= 2:
            return "MEDIUM", True
            
        # Check for long queries
        if len(query.split()) > 15:
            return "MEDIUM", True
            
        return "LAV", False
    
    def _decompose_query(self, query: str) -> List[str]:
        """Simple query decomposition for multi-hop reasoning"""
        import re
        
        # Split on common connectors
        if ' og ' in query.lower():
            parts = re.split(r'\s+og\s+', query, flags=re.IGNORECASE)
            return [part.strip() for part in parts if part.strip()]
        
        # For comparison queries, split into components
        if 'forskellen' in query.lower():
            # Try to extract the two things being compared
            match = re.search(r'forskellen.*mellem\s+(.+?)\s+og\s+(.+?)(?:\s|$)', query, re.IGNORECASE)
            if match:
                thing1, thing2 = match.groups()
                return [
                    f"Hvad er {thing1.strip()}?",
                    f"Hvad er {thing2.strip()}?",
                    f"Sammenligning mellem {thing1.strip()} og {thing2.strip()}"
                ]
        
        # For causal queries
        if 'hvordan' in query.lower() and 'påvirker' in query.lower():
            # Extract cause and effect
            return [
                query.replace('hvordan påvirker', 'hvad er'),
                query,
                "Praktiske konsekvenser og anvendelse"
            ]
        
        # Default: return original query
        return [query]
    
    def _synthesize_multihop_answer(self, original_query: str, hops: List) -> str:
        """Synthesize final answer from multiple hops"""
        if len(hops) == 1:
            return hops[0].answer
        
        # Build comprehensive answer
        synthesis = f"**Samlet svar på: {original_query}**\n\n"
        
        for hop in hops:
            synthesis += f"**{hop.query}:**\n{hop.answer}\n\n"
        
        # Add conclusion
        synthesis += "**Sammenfatning:**\n"
        synthesis += "Baseret på ovenstående analyser kan vi se sammenhængen mellem de forskellige juridiske aspekter. "
        synthesis += "Alle elementerne skal betragtes som en helhed for at forstå den fulde juridiske betydning."
        
        return synthesis

if __name__ == "__main__":
    # Simple test
    config = RAGConfig(verbose=True, max_documents=3)
    rag = SimpleRAG(config)
    
    test_query = "kildeskattelovens § 7, stk. 1"
    response = rag.ask(test_query)
    
    print(f"🔍 Query: {response.query}")
    print(f"💡 Answer: {response.answer}")
    print(f"📊 Confidence: {response.confidence:.2f}")
    print(f"📚 Sources: {len(response.sources)}") 