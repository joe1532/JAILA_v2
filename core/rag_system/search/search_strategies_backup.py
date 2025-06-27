#!/usr/bin/env python3
"""
Search Strategies - Different search approach implementations
Extracted from search_engine.py for modularity
"""

import re
import time
from typing import List, Dict, Optional, Any
from dataclasses import dataclass
from .weaviate_client import WeaviateClient
from .embedding_manager import EmbeddingManager

@dataclass
class SearchContext:
    """Search context for enhanced retrieval strategies"""
    original_query: str
    complexity: str = "MEDIUM"  # SIMPLE, MEDIUM, COMPLEX
    legal_entities: List[str] = None
    requires_multihop: bool = False
    detected_law: Optional[str] = None
    search_strategy: Optional[str] = None
    
    def __post_init__(self):
        if self.legal_entities is None:
            self.legal_entities = []

@dataclass
class SearchConfig:
    """Configuration for search strategies"""
    default_limit: int = 5
    semantic_threshold: float = 0.7
    paragraph_boost: float = 1.2
    keyword_boost: float = 1.0
    hybrid_weight_semantic: float = 0.6
    hybrid_weight_keyword: float = 0.4
    max_search_time: int = 30  # seconds
    enable_fallback: bool = True
    verbose: bool = False

# LOV-SPECIFIKKE FILTRE - OPTIMERET FOR PRÆCIS SØGNING
LAW_FILTERS = {
    'ligningsloven': 'Ligningsloven',
    'kildeskatteloven': 'Kildeskatteloven', 
    'aktieavancebeskatningsloven': 'Aktieavancebeskatningsloven',
    'statsskatteloven': 'Statsskatteloven',
    'ligningslov': 'Ligningsloven',
    'kildeskattelov': 'Kildeskatteloven',
    'aktieavancebeskatningslov': 'Aktieavancebeskatningsloven',
    'statsskattelov': 'Statsskatteloven'
}

# All fields that exist in the database
ALL_FIELDS = [
    # Grundlæggende felter
    "chunk_id", "title", "text", "text_for_embedding", "type", "topic", 
    "document_name", "law_number", "status", "date",
    
    # LLM genererede felter
    "summary", "keywords", "entities", "rule_type", "rule_type_confidence", 
    "rule_type_explanation", "interpretation_flag", "llm_model_used",
    
    # Strukturelle felter
    "section", "paragraph", "stk", "nr", "heading",
    
    # Relations felter
    "note_reference_ids", "related_note_chunks", "related_paragraph_chunk_id",
    "related_paragraph_ref", "related_paragraph_text", "related_paragraphs",
    
    # Metadata felter
    "note_references", "notes", "note_number", "dom_references"
]

class SearchStrategies:
    """
    Implements different search strategies for legal documents
    """
    
    def __init__(self, weaviate_client: WeaviateClient, embedding_manager: EmbeddingManager, verbose: bool = True):
        """
        Initialize search strategies
        
        Args:
            weaviate_client: Weaviate client instance
            embedding_manager: Embedding manager instance
            verbose: Print debug information
        """
        self.client = weaviate_client.get_client()
        self.embedding_manager = embedding_manager
        self.verbose = verbose
    
    def execute_search(self, query: str, limit: int = 5, search_type: str = "auto") -> List[Dict]:
        """
        Main search execution method - determines strategy and executes search
        
        Args:
            query: Search query
            limit: Maximum number of results
            search_type: "auto", "paragraph", "semantic", "keyword", "hybrid"
        """
        if search_type == "auto":
            # Automatic strategy selection
            strategy = self.determine_search_strategy(query)
            if self.verbose:
                print(f"🎯 Auto-selected strategy: {strategy}")
        else:
            strategy = search_type
        
        # Execute the chosen strategy
        if strategy == "paragraph_first":
            return self.search_paragraph_first(query, limit)
        elif strategy == "semantic_first":
            return self.search_semantic_first(query, limit)
        elif strategy == "hybrid":
            return self.search_hybrid(query, limit)
        elif strategy == "paragraph":
            return self.search_precise_paragraph(query, limit)
        elif strategy == "semantic":
            return self.search_semantic(query, limit)
        elif strategy == "keyword":
            return self.search_keyword(query, limit)
        else:
            # Default to paragraph_first for legal queries
            return self.search_paragraph_first(query, limit)
    
    def determine_search_strategy(self, query: str) -> str:
        """
        Intelligent choice of search strategy based on query content
        
        Priority:
        1. Paragraph search if § or legal references
        2. Paragraph_first for conceptual questions (ensures paragraph priority)
        3. Semantic search for general questions
        """
        query_lower = query.lower()
        
        # Check for legal references
        juridisk_patterns = [
            '§', 'paragraf', 'stk', 'stykke', 'nr', 'nummer', 
            'kildeskatteloven', 'ligningsloven', 'aktieavancebeskatningsloven',
            'ksl', 'lov nr', 'bekendtgørelse'
        ]
        
        if any(pattern in query_lower for pattern in juridisk_patterns):
            return "paragraph_first"
        
        # Check for conceptual questions - CHANGED to paragraph_first
        # Legal concepts should prioritize paragraphs over notes
        konceptuel_patterns = [
            'hvad er', 'hvordan', 'hvorfor', 'forskel', 'sammenhæng',
            'betydning', 'definition', 'forklaring', 'eksempel',
            'sammenlignende', 'forskel mellem', 'i forhold til'
        ]
        
        if any(pattern in query_lower for pattern in konceptuel_patterns):
            return "paragraph_first"  # CHANGED from "semantic_first"
        
        # Check for comparative questions
        sammenlignende_patterns = [
            'forskel mellem', 'sammenligne', 'versus', 'vs'
        ]
        
        if any(pattern in query_lower for pattern in sammenlignende_patterns):
            return "paragraph_first"  # CHANGED from "hybrid"
        
        # Default to paragraph_first for legal searches
        return "paragraph_first"
    
    def search_paragraph_first(self, query: str, limit: int) -> List[Dict]:
        """
        Paragraph-first strategy: Prioritizes legal paragraphs
        """
        results = []
        
        # 1. First: Precise paragraph search (if § references detected)
        paragraph_refs = self.detect_paragraph_references(query)
        if paragraph_refs:
            if self.verbose:
                print(f"   🎯 Detected § references, using precise search")
            paragraph_results = self.search_precise_paragraph(query, limit)  # FIXED: use full limit
            if paragraph_results:
                results.extend(paragraph_results)
                if self.verbose:
                    print(f"   ✅ Præcis søgning fandt {len(paragraph_results)} resultater")
                # FIXED: If precise search found results, don't fall back to semantic
                if len(results) >= limit:
                    return results[:limit]
        
        # 2. Only if precise search found no results: Semantic search in PARAGRAPHS
        if len(results) == 0:
            if self.verbose:
                print(f"   📖 Ingen præcise resultater - søger semantisk i paragraffer")
            
            # Use the working semantic paragraphs method
            semantic_para_results = self.search_semantic_paragraphs_only(query, limit)
            
            if semantic_para_results:
                results.extend(semantic_para_results)
        
        # 3. Only if still no results: Fill up with more semantic search
        elif len(results) < limit:
            remaining = limit - len(results)
            if self.verbose:
                print(f"   📖 Fylder op med semantisk søgning (remaining: {remaining})")
            
            # Use the working semantic paragraphs method
            semantic_para_results = self.search_semantic_paragraphs_only(query, remaining)
            
            if semantic_para_results:
                # Avoid duplicates
                existing_ids = {r.get('chunk_id') for r in results}
                for result in semantic_para_results:
                    if result and result.get('chunk_id') not in existing_ids:
                        results.append(result)
                        if len(results) >= limit:
                            break
        
        # 3. If still not enough: Regular semantic search as fallback
        if len(results) < limit:
            remaining = limit - len(results)
            if self.verbose:
                print(f"   🔄 Fallback to regular semantic (remaining: {remaining})")
            
            fallback_results = self.search_semantic(query, remaining)
            if fallback_results:
                existing_ids = {r.get('chunk_id') for r in results}
                for result in fallback_results:
                    if result and result.get('chunk_id') not in existing_ids:
                        results.append(result)
                        if len(results) >= limit:
                            break
        
        return results[:limit]
    
    def search_semantic_first(self, query: str, limit: int) -> List[Dict]:
        """
        Semantic-first strategy: Prioritizes semantic search but BOOST paragraphs
        """
        results = []
        
        # 1. First: Semantic search only in PARAGRAPHS (higher priority)
        paragraph_boost_limit = max(1, limit * 2 // 3)  # 2/3 of limit for paragraphs
        paragraph_results = self.search_semantic_paragraphs_only(query, paragraph_boost_limit)
        if paragraph_results:
            results.extend(paragraph_results)
            if self.verbose:
                print(f"   📖 Paragraph-boost found {len(paragraph_results)} paragraphs")
        
        # 2. Then: Regular semantic search to fill up
        if len(results) < limit:
            remaining = limit - len(results)
            all_semantic_results = self.search_semantic(query, remaining)
            
            if all_semantic_results:
                # Avoid duplicates
                existing_ids = {r.get('chunk_id') for r in results}
                for result in all_semantic_results:
                    if result and result.get('chunk_id') not in existing_ids:
                        results.append(result)
                        if len(results) >= limit:
                            break
        
        return results[:limit]
    
    def search_semantic_paragraphs_only(self, query: str, limit: int) -> List[Dict]:
        """Semantic search only in paragraphs"""
        try:
            # Get embedding for query
            embedding = self.embedding_manager.create_query_embedding(query)
            if not embedding:
                return []
            
            # Search only in paragraphs
            results = (
                self.client.query
                .get("LegalDocument", [
                    "text", "title", "topic", "heading", "paragraph", "stk", "nr", "type",
                    "chunk_id", "law_number", "document_name", "related_note_chunks"
                ])
                .with_near_vector({"vector": embedding})
                .with_where({
                    "path": ["type"],
                    "operator": "Equal",
                    "valueText": "paragraf"
                })
                .with_limit(limit)
                .with_additional(["certainty", "distance"])
                .do()
            )
            
            chunks = results.get('data', {}).get('Get', {}).get('LegalDocument', [])
            formatted_chunks = self._format_search_results(chunks, "semantic_paragraphs")
            
            # Ensure formatted_chunks is always a list
            if formatted_chunks is None:
                formatted_chunks = []
            
            # Expand paragraphs with their related notes
            expanded_results = []
            for chunk in formatted_chunks:
                if chunk:
                    expanded_results.append(chunk)
                    # Add related notes if available
                    related_notes = self._expand_paragraph_with_notes(chunk)
                    if related_notes:
                        expanded_results.extend(related_notes[:2])  # Max 2 notes per paragraph
            
            return expanded_results[:limit]
            
        except Exception as e:
            if self.verbose:
                print(f"   ❌ Semantic paragraphs search failed: {e}")
            return []
    
    def search_hybrid(self, query: str, limit: int) -> List[Dict]:
        """
        Hybrid search: Combines all methods with weighting
        """
        results = []
        per_method = max(1, limit // 3)
        
        # Get results from all methods
        paragraph_results = self.search_precise_paragraph(query, per_method)
        semantic_results = self.search_semantic(query, per_method)
        keyword_results = self.search_keyword(query, per_method)
        
        # Ensure all results are lists
        if paragraph_results is None:
            paragraph_results = []
        if semantic_results is None:
            semantic_results = []
        if keyword_results is None:
            keyword_results = []
        
        # Combine with priority
        all_results = []
        
        # Highest priority: paragraph results
        all_results.extend([(r, 'paragraph') for r in paragraph_results])
        
        # Medium priority: semantic results  
        all_results.extend([(r, 'semantic') for r in semantic_results])
        
        # Lowest priority: keyword results
        all_results.extend([(r, 'keyword') for r in keyword_results])
        
        # Remove duplicates and maintain priority
        seen_ids = set()
        for result, source in all_results:
            if result:  # Check result is not None
                chunk_id = result.get('chunk_id')
                if chunk_id not in seen_ids:
                    result['search_source'] = source
                    results.append(result)
                    seen_ids.add(chunk_id)
                    if len(results) >= limit:
                        break
        
        return results[:limit]
    
    def search_semantic(self, query: str, limit: int) -> List[Dict]:
        """Semantic vector search with manual vector search (1024-dim fix)"""
        try:
            # Get embedding for query
            embedding = self.embedding_manager.create_query_embedding(query)
            if not embedding:
                return self.search_keyword(query, limit)  # Fallback
            
            # Use manual vector search with the 1024-dim embedding
            results = (
                self.client.query
                .get("LegalDocument", [
                    "text", "title", "topic", "heading", "nr", "type",
                    "chunk_id", "law_number", "document_name"
                ])
                .with_near_vector({"vector": embedding})
                .with_limit(limit)
                .with_additional(["certainty", "distance"])
                .do()
            )
            
            chunks = results.get('data', {}).get('Get', {}).get('LegalDocument', [])
            return self._format_search_results(chunks, "semantic")
            
        except Exception as e:
            if self.verbose:
                print(f"   ❌ Semantic search failed: {e}")
            # Fallback to keyword search
            return self.search_keyword(query, limit)
    
    def search_keyword(self, query: str, limit: int) -> List[Dict]:
        """Keyword-based text search"""
        try:
            results = (
                self.client.query
                .get("LegalDocument", [
                    "text", "title", "topic", "heading", "nr", "type",
                    "chunk_id", "law_number", "document_name"  
                ])
                .with_bm25(query=query)
                .with_limit(limit)
                .do()
            )
            
            chunks = results.get('data', {}).get('Get', {}).get('LegalDocument', [])
            return self._format_search_results(chunks, "keyword")
            
        except Exception as e:
            if self.verbose:
                print(f"   ❌ Keyword search failed: {e}")
            return []
    
    def search_precise_paragraph(self, query: str, limit: int = 5) -> List[Dict]:
        """
        PRECISE PARAGRAPH SEARCH - Implementation from working simple_search.py
        """
        paragraph_refs = self.detect_paragraph_references(query)
        stykke_refs = self.detect_stykke_references(query)
        nummer_refs = self.detect_nummer_references(query)
        law_filter = self.detect_law_filter(query)
        
        if not paragraph_refs:
            # No specific paragraphs detected - try semantic search
            return self.search_semantic(query, limit)
            
        if self.verbose:
            print(f"🎯 Detekterede paragraffer: {', '.join([f'§ {ref}' for ref in paragraph_refs])}")
            if stykke_refs:
                print(f"🎯 Detekterede stykker: {', '.join([f'stk. {ref}' for ref in stykke_refs])}")
            if nummer_refs:
                print(f"🎯 Detekterede numre: {', '.join([f'nr. {ref}' for ref in nummer_refs])}")
        
        all_results = []
        
        for paragraph_ref in paragraph_refs:
            try:
                # HIERARCHICAL SEARCH - most specific first
                search_strategies = []
                
                # 1. Paragraph + stykke + nummer - HIGHEST PRIORITY  
                if stykke_refs and nummer_refs:
                    for stykke_ref in stykke_refs:
                        for nummer_ref in nummer_refs:
                            search_strategies.append({
                                'priority': 1,
                                'where': self._build_precise_where_clause_with_nummer(paragraph_ref, stykke_ref, nummer_ref, law_filter),
                                'description': f"§ {paragraph_ref}, stk. {stykke_ref}, nr. {nummer_ref}" + (f" i {law_filter}" if law_filter else ""),
                                'limit': 50
                            })
                
                # 2. Paragraph + stykke - HIGH PRIORITY
                elif stykke_refs:
                    for stykke_ref in stykke_refs:
                        search_strategies.append({
                            'priority': 2, 
                            'where': self._build_precise_where_clause(paragraph_ref, stykke_ref, law_filter),
                            'description': f"§ {paragraph_ref}, stk. {stykke_ref}" + (f" i {law_filter}" if law_filter else ""),
                            'limit': 50
                        })
                
                # 3. Paragraph + law filter - MEDIUM PRIORITY
                if law_filter:
                    search_strategies.append({
                        'priority': 3,
                        'where': self._build_paragraph_law_where_clause(paragraph_ref, law_filter),
                        'description': f"§ {paragraph_ref} i {law_filter}",
                        'limit': 100
                    })
                
                # 4. Only paragraph - LOW PRIORITY
                search_strategies.append({
                    'priority': 4,
                    'where': self._build_paragraph_where_clause(paragraph_ref),
                    'description': f"§ {paragraph_ref}",
                    'limit': 200
                })
                
                # Execute searches in priority order
                found_results = False
                for strategy in sorted(search_strategies, key=lambda x: x['priority']):
                    if self.verbose:
                        print(f"🔍 Søger: {strategy['description']}")
                    
                    try:
                        results = (
                            self.client.query
                            .get("LegalDocument", ALL_FIELDS)
                            .with_where(strategy['where'])
                            .with_limit(strategy['limit'])
                            .do()
                        )
                        
                        documents = results.get('data', {}).get('Get', {}).get('LegalDocument', [])
                        
                        if documents:
                            found_results = True
                            if self.verbose:
                                print(f"   ✅ Fandt {len(documents)} præcise resultater")
                            
                        for doc in documents:
                            if doc and not any(existing and existing.get('chunk_id') == doc.get('chunk_id') for existing in all_results):
                                all_results.append(doc)
                                
                                # Add related notes for paragraphs
                                if doc.get('type') == 'paragraf':
                                    related_notes = doc.get('related_note_chunks', [])
                                    if related_notes:
                                        for note_id in related_notes[:1]:  # Max 1 note per paragraph
                                            if note_id:
                                                note_results = self.client.query.get("LegalDocument", ALL_FIELDS).with_where({
                                                    "path": ["chunk_id"],
                                                    "operator": "Equal",
                                                    "valueText": note_id
                                                }).do()
                                                
                                                note_docs = note_results.get('data', {}).get('Get', {}).get('LegalDocument', [])
                                                for note_doc in note_docs:
                                                    if note_doc and not any(existing and existing.get('chunk_id') == note_doc.get('chunk_id') for existing in all_results):
                                                        all_results.append(note_doc)
                        
                        # Stop if we have enough high-priority results
                        if strategy['priority'] <= 2 and len(all_results) >= limit:
                            break
                            
                    except Exception as e:
                        if self.verbose:
                            print(f"❌ Error in strategy {strategy['description']}: {e}")
                        continue
                
                # CRITICAL FIX: Intelligent fallback for missing stykke/nummer
                if not found_results and len(all_results) == 0:
                    if self.verbose:
                        print(f"⚠️  § {paragraph_ref} med specificeret stk/nr ikke fundet")
                    
                    # Try fallback to just paragraph if stykke/nummer was specified
                    if (stykke_refs or nummer_refs) and law_filter:
                        if self.verbose:
                            print(f"🔄 Prøver fallback til bare § {paragraph_ref} i {law_filter}")
                        
                        fallback_where = self._build_paragraph_law_where_clause(paragraph_ref, law_filter)
                        
                        try:
                            fallback_results = (
                                self.client.query
                                .get("LegalDocument", ALL_FIELDS)
                                .with_where(fallback_where)
                                .with_limit(100)
                                .do()
                            )
                            
                            fallback_docs = fallback_results.get('data', {}).get('Get', {}).get('LegalDocument', [])
                            if fallback_docs:
                                if self.verbose:
                                    print(f"✅ Fallback fandt {len(fallback_docs)} docs for § {paragraph_ref}")
                                all_results.extend(fallback_docs)
                                found_results = True
                        except Exception as e:
                            if self.verbose:
                                print(f"❌ Fallback fejlede: {e}")
                    
                    # If still no results and law filter specified, don't cross-law fallback
                    if not found_results and law_filter:
                        if self.verbose:
                            print(f"❌ § {paragraph_ref} findes ikke i {law_filter} - ingen cross-law fallback")
                    elif not found_results:
                        # Only cross-law fallback if no law was specified
                        if self.verbose:
                            print(f"🔄 Prøver cross-law semantic fallback for § {paragraph_ref}")
                        fallback_results = self.search_semantic(query, limit)
                        if fallback_results:
                            all_results.extend(fallback_results)
                elif found_results and self.verbose:
                    print(f"✅ Præcis søgning fandt {len(all_results)} resultater - spring semantic over")
                        
            except Exception as e:
                if self.verbose:
                    print(f"❌ Fejl ved paragraf søgning for § {paragraph_ref}: {e}")
                # Try semantic search as fallback
                fallback_results = self.search_semantic(query, limit)
                if fallback_results:
                    all_results.extend(fallback_results)
                continue
        
        formatted_results = self._format_search_results(all_results[:limit], "precise_paragraph")
        return formatted_results if formatted_results else []

    def detect_law_filter(self, query: str) -> Optional[str]:
        """Detekterer hvilken lov der refereres til i forespørgslen"""
        query_lower = query.lower()
        
        for law_key, law_title in LAW_FILTERS.items():
            if law_key in query_lower:
                if self.verbose:
                    print(f"🎯 Detekteret lov-filter: {law_title}")
                return law_title
        
        return None

    def detect_stykke_references(self, query: str) -> List[str]:
        """Detekterer stykke-referencer i spørgsmål"""
        patterns = [
            r'stk\.?\s*(\d+)',     # stk. 7, stk 7
            r'stykke\s*(\d+)',     # stykke 7
        ]
        
        stykke_refs = []
        for pattern in patterns:
            matches = re.findall(pattern, query.lower())
            stykke_refs.extend(matches)
        
        return list(set(stykke_refs))

    def detect_nummer_references(self, query: str) -> List[str]:
        """Detekterer nummer-referencer i spørgsmål"""
        patterns = [
            r'nr\.?\s*(\d+)',      # nr. 5, nr 5
            r'nummer\s*(\d+)',     # nummer 5
        ]
        
        nummer_refs = []
        for pattern in patterns:
            matches = re.findall(pattern, query.lower())
            nummer_refs.extend(matches)
        
        return list(set(nummer_refs))

    def _build_precise_where_clause(self, paragraph_ref: str, stykke_ref: str, law_filter: Optional[str] = None) -> Dict:
        """Bygger præcis WHERE clause for paragraf + stykke + evt. lov"""
        conditions = [
            {
                "path": ["paragraph"],
                "operator": "Equal",
                "valueText": f"§ {paragraph_ref}"
            },
            {
                "path": ["stk"],
                "operator": "Equal",
                "valueText": stykke_ref
            },
            {
                "path": ["type"],
                "operator": "Equal",
                "valueText": "paragraf"
            }
        ]
        
        if law_filter:
            conditions.append({
                "path": ["title"],
                "operator": "Equal",
                "valueText": law_filter
            })
        
        return {"operator": "And", "operands": conditions}

    def _build_precise_where_clause_with_nummer(self, paragraph_ref: str, stykke_ref: str, nummer_ref: str, law_filter: Optional[str] = None) -> Dict:
        """Bygger præcis WHERE clause for paragraf + stykke + nummer + evt. lov"""
        conditions = [
            {
                "path": ["paragraph"],
                "operator": "Equal",
                "valueText": f"§ {paragraph_ref}"
            },
            {
                "path": ["stk"],
                "operator": "Equal",
                "valueText": stykke_ref
            },
            {
                "path": ["nr"],
                "operator": "Equal",
                "valueText": nummer_ref
            },
            {
                "path": ["type"],
                "operator": "Equal",
                "valueText": "paragraf"
            }
        ]
        
        if law_filter:
            conditions.append({
                "path": ["title"],
                "operator": "Equal",
                "valueText": law_filter
            })
        
        return {"operator": "And", "operands": conditions}

    def _build_paragraph_law_where_clause(self, paragraph_ref: str, law_filter: str) -> Dict:
        """Bygger WHERE clause for paragraf + lov"""
        return {
            "operator": "And",
            "operands": [
                {
                    "path": ["paragraph"],
                    "operator": "Equal",
                    "valueText": f"§ {paragraph_ref}"
                },
                {
                    "path": ["title"],
                    "operator": "Equal",
                    "valueText": law_filter
                },
                {
                    "path": ["type"],
                    "operator": "Equal",
                    "valueText": "paragraf"
                }
            ]
        }

    def _build_paragraph_where_clause(self, paragraph_ref: str) -> Dict:
        """Bygger WHERE clause for kun paragraf"""
        return {
            "operator": "And",
            "operands": [
                {
                    "path": ["paragraph"],
                    "operator": "Equal",
                    "valueText": f"§ {paragraph_ref}"
                },
                {
                    "path": ["type"],
                    "operator": "Equal",
                    "valueText": "paragraf"
                }
            ]
        }
    
    def detect_paragraph_references(self, query: str) -> List[str]:
        """Detect paragraph references in query"""
        paragraph_pattern = r'§\s*(\d+\s*[A-Za-z]*)'
        matches = re.findall(paragraph_pattern, query)
        return [match.strip() for match in matches]
    
    def _format_search_results(self, chunks: List[Dict], search_method: str) -> List[Dict]:
        """Format search results consistently"""
        if not chunks:
            return []
        
        formatted_results = []
        for chunk in chunks:
            if not chunk:
                continue
                
            # Build formatted result with normalized paragraph
            formatted_chunk = {
                'chunk_id': chunk.get('chunk_id', ''),
                'title': chunk.get('title', ''),
                'text': chunk.get('text', ''),
                'type': chunk.get('type', ''),
                'paragraph': self._normalize_paragraph(chunk.get('paragraph', '')),
                'stk': chunk.get('stk', ''),
                'nr': chunk.get('nr', ''),
                'law_number': chunk.get('law_number', ''),
                'document_name': chunk.get('document_name', ''),
                'search_method': search_method,
                'relevance': chunk.get('_additional', {}).get('certainty', 0.0)
            }
            
            formatted_results.append(formatted_chunk)
        
        return formatted_results
    
    def _normalize_paragraph(self, paragraph_text: str) -> str:
        """Normalize paragraph format for consistency"""
        if not paragraph_text:
            return ""
        
        # Convert "§ 7 P" to "§ 7P" (remove space before letter suffix)
        # Convert "§ 15 A" to "§ 15A" 
        normalized = re.sub(r'§\s*(\d+)\s*([A-ZÅ]+)', r'§ \1\2', paragraph_text)
        return normalized.strip()
    
    def _expand_paragraph_with_notes(self, paragraph_chunk: Dict) -> List[Dict]:
        """Expand paragraph with related notes"""
        # Simplified implementation - full implementation in next phase
        return [] 