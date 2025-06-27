#!/usr/bin/env python3
"""
Search Strategies - Different search approach implementations
Extracted from search_engine.py for modularity

EXTENDED WITH JURV MULTI-CLASS SEARCH SUPPORT - Phase 1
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

# JURV DETECTION PATTERNS - NEW FOR PHASE 1
JURV_INDICATORS = [
    # Direct JURV references
    'den juridiske vejledning', 'djv', 'vejledning',
    
    # JURV-specific topics  
    'dobbeltbeskatning', 'grænsegænger', 'subjektiv skattepligt', 'objektiv skattepligt',
    'begrænset skattepligt', 'fuld skattepligt', 'international skat', 'international skatteret',
    'lempelse', 'kreditlempelse', 'exemptionlempelse',
    
    # Individual skattepligt terms (ENHANCED FOR BETTER DETECTION)
    'subjektiv', 'objektiv', 'skattepligtig person', 'skattepligt',
    
    # DJV section references
    'c.a', 'c.b', 'c.f', 'c.d', 'c.e', 'c.c',
    
    # Cross-references and practice
    'praksis', 'fortolkning', 'vejledning om', 'administrativ praksis',
    'retspraksis', 'anvendelse af',
    
    # International tax concepts
    'dobbeltbeskatningsaftale', 'dbo', 'tax treaty', 'source state',
    'residence state', 'fast driftssted', 'permanent establishment'
]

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

# JURV fields for JURVDocument class
JURV_FIELDS = [
    "chunk_id", "content", "type", "section_title", "section_path", "heading",
    "keywords", "entities", "topic", "summary", "title", "document_type",
    "year", "version", "effective_from", "effective_to", "law_version",
    "document_class", "version_priority", "is_current_version"
]

class SearchStrategies:
    """
    Implements different search strategies for legal documents
    EXTENDED WITH JURV MULTI-CLASS SEARCH SUPPORT
    """
    
    def __init__(self, weaviate_client: WeaviateClient = None, embedding_manager: EmbeddingManager = None, verbose: bool = True):
        """
        Initialize search strategies
        
        Args:
            weaviate_client: Weaviate client instance (optional for testing)
            embedding_manager: Embedding manager instance (optional for testing)
            verbose: Print debug information
        """
        self.client = weaviate_client.get_client() if weaviate_client else None
        self.embedding_manager = embedding_manager
        self.verbose = verbose
    
    def execute_search(self, query: str, limit: int = 5, search_type: str = "auto") -> List[Dict]:
        """
        Main search execution method - determines strategy and executes search
        ENHANCED: Auto-detection for enhanced hybrid on paragraph queries
        
        Args:
            query: Search query
            limit: Maximum number of results
            search_type: "auto", "paragraph", "semantic", "keyword", "hybrid", "jurv"
        """
        # ENHANCED AUTO-DETECTION: Use hybrid for paragraph queries, multi-class for others
        if search_type == "auto":
            # Check for paragraph references (§ 33A, § 7, etc.)
            paragraph_refs = self.detect_paragraph_references(query)
            
            if paragraph_refs:
                # Use enhanced hybrid for paragraph queries (fixes § 33A problem)
                if self.verbose:
                    print(f"🎯 Auto-detected paragraph query → Enhanced hybrid search")
                return self.search_hybrid(query, limit)
            else:
                # Use semantic multi-class for general queries
                if self.verbose:
                    print(f"🔍 Auto-detected general query → Semantic multi-class search")
                return self.search_multi_class_semantic(query, limit)
        
        # Explicit JURV search
        if search_type == "jurv":
            if self.verbose:
                print(f"🔍 Semantic multi-class search (Legal + JURV)")
            return self.search_multi_class_semantic(query, limit)
        
        # Legacy single-class search for specific strategies
        if search_type == "auto":
            # Automatic strategy selection (legal only for compatibility)
            strategy = self.determine_search_strategy(query)
            if self.verbose:
                print(f"🎯 Auto-selected strategy: {strategy}")
        else:
            strategy = search_type
        
        # Execute the chosen strategy (including new DJV support)
        if strategy == "jurv_enhanced":
            return self.search_multi_class_semantic(query, limit)
        elif strategy == "paragraph_first":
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
            # Default to semantic multi-class search for broader coverage
            return self.search_multi_class_semantic(query, limit)
    
    # === SEMANTIC MULTI-CLASS METHODS - REPLACES HARDCODED DETECTION ===
    
    def search_multi_class_semantic(self, query: str, limit: int) -> List[Dict]:
        """
        Semantic search across both LegalDocument and JURVDocument classes
        No hardcoded detection - let semantic similarity decide relevance
        """
        if self.verbose:
            print(f"   📚 Semantic multi-class search: Legal + JURV")
        
        # Split limit between classes (slightly favor legal documents)
        legal_limit = max(1, (limit * 3) // 5)  # 60% to legal
        jurv_limit = max(1, limit - legal_limit)  # 40% to JURV
        
        start_time = time.time()
        
        # Search both classes semantically in parallel
        legal_results = self.search_legal_documents_semantic(query, legal_limit)
        jurv_results = self.search_jurv_documents_semantic(query, jurv_limit)
        
        search_time = (time.time() - start_time) * 1000
        
        if self.verbose:
            print(f"   ⚡ Semantic multi-class search: {search_time:.1f}ms")
            print(f"   📊 Legal: {len(legal_results)}, JURV: {len(jurv_results)}")
        
        # Merge and rank results by semantic similarity
        return self.merge_and_rank_semantic_results(legal_results, jurv_results, query, limit)
    
    def search_legal_documents_semantic(self, query: str, limit: int) -> List[Dict]:
        """
        Semantic search in LegalDocument class
        """
        try:
            # Skip if no client (testing mode)
            if not self.client:
                if self.verbose:
                    print(f"   🧪 Legal semantic search (test mode)")
                return []
            
            # Use semantic search for legal documents
            results = self.search_semantic(query, limit)
            
            # Add source type metadata
            for result in results:
                result['source_type'] = 'law'
                result['authority_score'] = 1.0
            
            return results
            
        except Exception as e:
            if self.verbose:
                print(f"   ❌ Legal semantic search error: {e}")
            return []
    
    def search_jurv_documents_semantic(self, query: str, limit: int) -> List[Dict]:
        """
        Semantic search in JURVDocument class
        """
        try:
            # Skip if no client (testing mode)
            if not self.client:
                if self.verbose:
                    print(f"   🧪 JURV semantic search (test mode)")
                return []
            
            # CRITICAL FIX: Ensure content field is included in query
            jurv_query_fields = [
                "chunk_id", "content", "type", "section_title", "section_path", "heading",
                "keywords", "entities", "topic", "summary", "title", "document_type",
                "year", "version", "effective_from", "effective_to", "law_version",
                "document_class", "version_priority", "is_current_version"
            ]
            
            results = (
                self.client.query
                .get("JURVDocument", jurv_query_fields)
                .with_near_text({
                    "concepts": [query]
                })
                .with_limit(limit)
                .with_additional(["score"])
                .do()
            )
            
            chunks = results.get('data', {}).get('Get', {}).get('JURVDocument', [])
            return self._format_jurv_results(chunks, "semantic_search")
                
        except Exception as e:
            if self.verbose:
                print(f"   ❌ JURV semantic search error: {e}")
            return []
    
    def merge_and_rank_semantic_results(self, legal_results: List[Dict], jurv_results: List[Dict], 
                                      query: str, final_limit: int) -> List[Dict]:
        """
        Merge and rank results purely by semantic similarity scores
        No hardcoded business logic - let the embeddings decide
        """
        combined_results = []
        
        # Add legal documents
        for result in legal_results:
            result['source_type'] = 'law'
            result['authority_score'] = 1.0  # High authority
            # Use semantic score directly
            score = result.get('score', 0.0)
            if isinstance(score, (str, list)):
                score = 0.8  # Fallback
            result['semantic_score'] = float(score)
            combined_results.append(result)
        
        # Add JURV documents
        for result in jurv_results:
            result['source_type'] = 'guidance'  
            result['authority_score'] = 0.9  # Slightly lower authority than law
            # Use semantic score directly
            score = result.get('score', 0.0)
            if isinstance(score, (str, list)):
                score = 0.7  # Fallback
            result['semantic_score'] = float(score)
            combined_results.append(result)
        
        # Sort purely by semantic similarity
        combined_results.sort(key=lambda x: x['semantic_score'], reverse=True)
        
        if self.verbose:
            print(f"   🔀 Merged {len(legal_results)} legal + {len(jurv_results)} JURV → {len(combined_results[:final_limit])}")
        
        return combined_results[:final_limit]
    
    # === LEGACY HARDCODED DETECTION METHODS - KEPT FOR COMPATIBILITY ===
    
    def determine_search_strategy(self, query: str) -> str:
        """
        Intelligent choice of search strategy based on query content
        
        Priority:
        1. DJV multi-class for guidance queries
        2. Paragraph search if § or legal references  
        3. Paragraph_first for conceptual questions (ensures paragraph priority)
        4. Semantic search for general questions
        """
        query_lower = query.lower()
        
        # Check for DJV/JURV-specific content - HIGHEST PRIORITY
        djv_indicators = [
            'dobbeltbeskatningsoverenskomst', 'dobbeltbeskatning', 'DJV', 'djv',
            'den juridiske vejledning', 'vejledning', 'artikel 4', 'hjemsted beskatning',
            'modeloverenskomst', 'sverige', 'norge', 'finland', 'grænsegænger'
        ]
        
        if any(indicator in query_lower for indicator in djv_indicators):
            return "jurv_enhanced"  # Trigger multi-class search
        
        # Check for specific legal provisions that require precise paragraph search
        high_precision_patterns = [
            '§', 'paragraf', 'stk', 'stykke', 'nr', 'nummer', 
            'kildeskatteloven', 'ligningsloven', 'aktieavancebeskatningsloven',
            'ksl', 'lov nr', 'bekendtgørelse'
        ]
        
        if any(pattern in query_lower for pattern in high_precision_patterns):
            return "paragraph_first"
        
        # Check for critical tax law concepts that require primary law sources
        critical_tax_concepts = [
            'skattepligt', 'fuld skattepligt', 'begrænset skattepligt',
            'bopæl', 'ophold', 'hjemsted', 'skattemæssig hjemsted',
            'kildestat', 'bopælsstat', 'indtræden af skattepligt'
        ]
        
        if any(concept in query_lower for concept in critical_tax_concepts):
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
        if len(results) < limit:
            remaining_limit = limit - len(results)
            if self.verbose:
                print(f"   🔍 Fylder op med {remaining_limit} semantiske resultater")
            additional_results = self.search_semantic(query, remaining_limit)
            results.extend(additional_results)
        
        return results[:limit]
    
    def search_semantic_first(self, query: str, limit: int) -> List[Dict]:
        """
        Semantic-first strategy: Uses semantic search as primary approach
        """
        if self.verbose:
            print(f"   🧠 Semantic-first search")
        
        # 1. Primary: Semantic search
        semantic_results = self.search_semantic(query, limit)
        
        # 2. If semantic found nothing: fallback to paragraph search
        if not semantic_results:
            if self.verbose:
                print(f"   📖 Semantic fandt intet - fallback til paragraf søgning")
            return self.search_precise_paragraph(query, limit)
        
        return semantic_results[:limit]
    
    def search_semantic_paragraphs_only(self, query: str, limit: int) -> List[Dict]:
        """
        Search semantically but only in paragraph type documents
        This combines semantic power with paragraph focus
        """
        try:
            if self.verbose:
                print(f"   📖 Semantic search (kun paragraffer)")
            
            # Semantic search with type filter for paragraphs
            results = (
                self.client.query
                .get("LegalDocument", ALL_FIELDS)
                .with_near_text({
                    "concepts": [query]
                })
                .with_where({
                    "operator": "And",
                    "operands": [
                        {
                            "path": ["type"],
                            "operator": "Equal",
                            "valueText": "paragraf"
                        },
                        {
                            "path": ["is_current_version"],
                            "operator": "Equal",
                            "valueBoolean": True
                        }
                    ]
                })
                .with_limit(limit)
                .with_additional(["score"])
                .do()
            )
            
            chunks = results.get('data', {}).get('Get', {}).get('LegalDocument', [])
            return self._format_search_results(chunks, "semantic_paragraphs")
            
        except Exception as e:
            if self.verbose:
                print(f"   ❌ Semantic paragraphs search fejl: {e}")
            return []
    
    def search_hybrid(self, query: str, limit: int) -> List[Dict]:
        """
        Enhanced hybrid search: Fixes paragraph chunk coverage issues + LAW-SPECIFIC FILTERING
        
        Problem with previous implementation:
        - Used limit//3 for each method, causing missing chunks
        - If 12 § 33 A chunks exist, only 1-2 were retrieved
        - No law filtering when user specifies "ligningslovens § 33A"
        
        Solution:
        - For paragraph queries: Get ALL matching chunks first (100% recall)
        - Add law-specific filtering when user specifies law
        - Rank them semantically for relevance (high precision)  
        - Combine with regular semantic search for context
        - Works generically for ANY paragraph reference
        """
        if self.verbose:
            print(f"   🔄 Enhanced hybrid search strategy")
        
        results = []
        
        # DETECT LAW-SPECIFIC FILTERING (NEW!)
        detected_law = self.detect_law_filter(query)
        if detected_law and self.verbose:
            print(f"   📚 Law-specific filter detected: {detected_law}")
        
        # Check if this is a paragraph-specific query
        paragraph_refs = self.detect_paragraph_references(query)
        
        if paragraph_refs:
            # ENHANCED: Paragraph-focused hybrid approach with semantic prioritization + LAW FILTERING
            if self.verbose:
                law_text = f" in {detected_law}" if detected_law else ""
                print(f"   🎯 Paragraph-focused hybrid for: {', '.join(['§ ' + ref for ref in paragraph_refs])}{law_text}")
            
            # STEP 1: Try semantic search first for better relevance
            # Many paragraphs (like § 33A) exist in multiple laws - semantic search finds the most relevant
            semantic_results = self.search_semantic_with_law_filter(query, limit * 2, detected_law)  # Law-aware search
            
            paragraph_chunks = []
            semantic_added = 0
            
            # Add relevant semantic results that match the paragraph
            for chunk in (semantic_results or []):
                if chunk:
                    # Check if this chunk is related to the requested paragraph
                    chunk_para = chunk.get('paragraph', '')
                    chunk_text = chunk.get('text', '')
                    
                    # Match if paragraph field contains our reference OR text contains it
                    # Handle spacing variations: § 33A, § 33 A, §33A, §33 A, etc.
                    for paragraph_ref in paragraph_refs:
                        # Create multiple search patterns for spacing variations
                        patterns = [
                            f"§ {paragraph_ref}",      # § 33A
                            f"§{paragraph_ref}",       # §33A
                            f"§ {paragraph_ref[:2]} {paragraph_ref[2:]}" if len(paragraph_ref) > 2 else f"§ {paragraph_ref}",  # § 33 A
                            f"§{paragraph_ref[:2]} {paragraph_ref[2:]}" if len(paragraph_ref) > 2 else f"§{paragraph_ref}",   # §33 A
                        ]
                        
                        # Check if any pattern matches
                        match_found = False
                        for pattern in patterns:
                            if pattern in chunk_para or pattern in chunk_text:
                                match_found = True
                                break
                        
                        if match_found:
                            chunk['search_source'] = 'semantic_paragraph'
                            paragraph_chunks.append(chunk)
                            semantic_added += 1
                            break
            
            if self.verbose:
                print(f"   🧠 Added {semantic_added} semantic paragraph matches")
            
            # STEP 2: ALWAYS supplement with precise paragraph search + LAW FILTERING
            # This ensures we catch chunks that have low semantic similarity to query
            # but are actually relevant (like our § 33A case)
            if self.verbose:
                print(f"   📋 Adding precise paragraph search as backup...")
                
            for paragraph_ref in paragraph_refs:
                precise_results = self.search_precise_paragraph_with_law_filter(
                    f"§ {paragraph_ref}", 
                    limit=20,  # Moderate limit for backup
                    law_filter=detected_law  # NEW: Law-specific filtering
                )
                
                existing_ids = {chunk.get('chunk_id') for chunk in paragraph_chunks}
                added_precise = 0
                
                for chunk in (precise_results or []):
                    if chunk and chunk.get('chunk_id') not in existing_ids:
                        chunk['search_source'] = 'paragraph_precise'
                        paragraph_chunks.append(chunk)
                        added_precise += 1
                        if len(paragraph_chunks) >= limit * 2:  # Allow more candidates for ranking
                            break
                
                if self.verbose:
                    print(f"   📋 Added {added_precise} precise paragraph results for § {paragraph_ref}")
            
            if paragraph_chunks:
                if self.verbose:
                    print(f"   ✅ Found {len(paragraph_chunks)} total paragraph chunks")
                
                # STEP 2: Rank paragraph chunks semantically for relevance
                try:
                    # Get semantic ranking by running semantic search
                    semantic_results = self.search_semantic(query, 100)
                    
                    # Create ranking lookup
                    semantic_rank = {}
                    for i, chunk in enumerate(semantic_results or []):
                        if chunk:
                            semantic_rank[chunk.get('chunk_id')] = (100 - i) / 100.0
                    
                    # Add semantic scores to paragraph chunks
                    for chunk in paragraph_chunks:
                        chunk_id = chunk.get('chunk_id')
                        semantic_score = semantic_rank.get(chunk_id, 0.0)
                        chunk['semantic_score'] = semantic_score
                        chunk['hybrid_score'] = 0.7 + 0.3 * semantic_score  # Base 0.7 for exact match + 0.3 semantic
                    
                    # Sort by hybrid score
                    paragraph_chunks.sort(key=lambda x: x.get('hybrid_score', 0), reverse=True)
                    
                    if self.verbose:
                        print(f"   🧠 Ranked paragraph chunks semantically")
                    
                except Exception as e:
                    if self.verbose:
                        print(f"   ⚠️ Semantic ranking failed, using original order: {e}")
                
                # Add top paragraph chunks (at least half the limit)
                paragraph_limit = min(len(paragraph_chunks), max(limit // 2, 1))
                results.extend(paragraph_chunks[:paragraph_limit])
                
                if self.verbose:
                    print(f"   📋 Added {len(results)} top-ranked paragraph chunks")
            
            # STEP 3: Fill remaining slots with contextual semantic search
            remaining_limit = limit - len(results)
            if remaining_limit > 0:
                semantic_results = self.search_semantic(query, remaining_limit * 2)
                
                existing_ids = {r.get('chunk_id') for r in results}
                added_semantic = 0
                
                for chunk in (semantic_results or []):
                    if chunk and chunk.get('chunk_id') not in existing_ids:
                        chunk['search_source'] = 'semantic_context'
                        results.append(chunk)
                        added_semantic += 1
                        if added_semantic >= remaining_limit:
                            break
                
                if self.verbose and added_semantic > 0:
                    print(f"   🧠 Added {added_semantic} contextual semantic results")
        
        else:
            # ORIGINAL: Regular hybrid approach for non-paragraph queries
            if self.verbose:
                print(f"   🔄 Regular hybrid approach")
            
            # Better distribution than previous limit//3 approach
            semantic_limit = max(limit // 2, 1)
            keyword_limit = max(limit // 4, 1)
            
            # Get semantic results
            semantic_results = self.search_semantic(query, semantic_limit)
            if semantic_results:
                for result in semantic_results:
                    if result:
                        result['search_source'] = 'semantic'
                        results.append(result)
            
            # Fill gaps with keyword results
            remaining_limit = limit - len(results)
            if remaining_limit > 0:
                keyword_results = self.search_keyword(query, remaining_limit)
                
                existing_ids = {r.get('chunk_id') for r in results}
                for result in (keyword_results or []):
                    if result and result.get('chunk_id') not in existing_ids:
                        result['search_source'] = 'keyword'
                        results.append(result)
                        if len(results) >= limit:
                            break
        
        return results[:limit]
    
    def search_semantic(self, query: str, limit: int) -> List[Dict]:
        """
        Pure semantic search across all document types
        """
        try:
            if self.verbose:
                print(f"   🧠 Semantic search")
            
            results = (
                self.client.query
                .get("LegalDocument", ALL_FIELDS)
                .with_near_text({
                    "concepts": [query]
                })
                .with_where({
                    "path": ["is_current_version"],
                    "operator": "Equal",
                    "valueBoolean": True
                })
                .with_limit(limit)
                .with_additional(["score"])
                .do()
            )
            
            chunks = results.get('data', {}).get('Get', {}).get('LegalDocument', [])
            return self._format_search_results(chunks, "semantic")
            
        except Exception as e:
            if self.verbose:
                print(f"   ❌ Semantic search fejl: {e}")
            return []
    
    def search_keyword(self, query: str, limit: int) -> List[Dict]:
        """
        Keyword-based search using BM25
        """
        try:
            if self.verbose:
                print(f"   🔍 Keyword (BM25) search")
            
            results = (
                self.client.query
                .get("LegalDocument", ALL_FIELDS)
                .with_bm25(query=query)
                .with_where({
                    "path": ["is_current_version"],
                    "operator": "Equal",
                    "valueBoolean": True
                })
                .with_limit(limit)
                .with_additional(["score"])
                .do()
            )
            
            chunks = results.get('data', {}).get('Get', {}).get('LegalDocument', [])
            return self._format_search_results(chunks, "keyword")
            
        except Exception as e:
            if self.verbose:
                print(f"   ❌ Keyword search fejl: {e}")
            return []
    
    def search_precise_paragraph(self, query: str, limit: int = 5) -> List[Dict]:
        """
        Precise paragraph search with support for complex legal references
        Handles: § X, § X stk Y, § X stk Y nr Z, law-specific searches
        """
        try:
            if self.verbose:
                print(f"   🎯 Precise paragraph search: '{query}'")
            
            # Detect paragraph references
            paragraph_refs = self.detect_paragraph_references(query)
            if not paragraph_refs:
                return []
            
            # Detect law filter
            law_filter = self.detect_law_filter(query)
            
            # Detect stykke references
            stykke_refs = self.detect_stykke_references(query)
            
            # Detect nummer references  
            nummer_refs = self.detect_nummer_references(query)
            
            all_results = []
            
            for paragraph_ref in paragraph_refs:
                # Build search for each paragraph reference
                for stykke_ref in (stykke_refs if stykke_refs else [None]):
                    for nummer_ref in (nummer_refs if nummer_refs else [None]):
                        
                        # Build where clause based on available references
                        if nummer_ref:
                            where_clause = self._build_precise_where_clause_with_nummer(
                                paragraph_ref, stykke_ref, nummer_ref, law_filter
                            )
                        elif stykke_ref:
                            where_clause = self._build_precise_where_clause(
                                paragraph_ref, stykke_ref, law_filter
                            )
                        elif law_filter:
                            where_clause = self._build_paragraph_law_where_clause(
                                paragraph_ref, law_filter
                            )
                        else:
                            where_clause = self._build_paragraph_where_clause(paragraph_ref)
                        
                        if self.verbose:
                            print(f"   🔍 Søger: § {paragraph_ref}" + 
                                  (f" stk {stykke_ref}" if stykke_ref else "") + 
                                  (f" nr {nummer_ref}" if nummer_ref else "") +
                                  (f" i {law_filter}" if law_filter else ""))
                        
                        # Execute search
                        results = (
                            self.client.query
                            .get("LegalDocument", ALL_FIELDS)
                            .with_where(where_clause)
                            .with_limit(limit)
                            .do()
                        )
                        
                        chunks = results.get('data', {}).get('Get', {}).get('LegalDocument', [])
                        
                        if chunks:
                            formatted_chunks = self._format_search_results(chunks, "precise_paragraph")
                            all_results.extend(formatted_chunks)
                            
                            if self.verbose:
                                print(f"      ✅ Fandt {len(chunks)} resultater")
                        else:
                            if self.verbose:
                                print(f"      ❌ Ingen resultater")
            
            # Remove duplicates and return top results
            seen_ids = set()
            unique_results = []
            for result in all_results:
                chunk_id = result.get('chunk_id')
                if chunk_id not in seen_ids:
                    seen_ids.add(chunk_id)
                    unique_results.append(result)
            
            if self.verbose and unique_results:
                print(f"   ✅ Precise paragraph fandt {len(unique_results)} unikke resultater")
            
            return unique_results[:limit]
            
        except Exception as e:
            if self.verbose:
                print(f"   ❌ Precise paragraph search fejl: {e}")
            return []
    
    def detect_law_filter(self, query: str) -> Optional[str]:
        """Detect specific law mentioned in query"""
        query_lower = query.lower()
        
        for pattern, law_name in LAW_FILTERS.items():
            if pattern in query_lower:
                return law_name
        return None
    
    def detect_stykke_references(self, query: str) -> List[str]:
        """Detect stykke references in format: stk 1, stk. 2, etc."""
        stykke_pattern = r'stk\.?\s*(\d+)'
        matches = re.findall(stykke_pattern, query.lower())
        return matches
    
    def detect_nummer_references(self, query: str) -> List[str]:
        """Detect nummer references in format: nr 1, nr. 2, etc."""
        nummer_pattern = r'nr\.?\s*(\d+)'
        matches = re.findall(nummer_pattern, query.lower())
        return matches
    
    def _build_precise_where_clause(self, paragraph_ref: str, stykke_ref: str, law_filter: Optional[str] = None) -> Dict:
        """Build precise where clause for § X stk Y"""
        operands = [
            {
                "path": ["type"],
                "operator": "Equal", 
                "valueText": "paragraf"
            },
            {
                "path": ["paragraph"],
                "operator": "Equal",
                "valueText": paragraph_ref
            },
            {
                "path": ["stk"],
                "operator": "Equal",
                "valueText": stykke_ref
            },
            {
                "path": ["is_current_version"],
                "operator": "Equal",
                "valueBoolean": True
            }
        ]
        
        if law_filter:
            operands.append({
                "path": ["title"],
                "operator": "Equal",
                "valueText": law_filter
            })
        
        return {
            "operator": "And",
            "operands": operands
        }
    
    def _build_precise_where_clause_with_nummer(self, paragraph_ref: str, stykke_ref: str, nummer_ref: str, law_filter: Optional[str] = None) -> Dict:
        """Build precise where clause for § X stk Y nr Z"""
        operands = [
            {
                "path": ["type"],
                "operator": "Equal", 
                "valueText": "paragraf"
            },
            {
                "path": ["paragraph"],
                "operator": "Equal",
                "valueText": paragraph_ref
            }
        ]
        
        if stykke_ref:
            operands.append({
                "path": ["stk"],
                "operator": "Equal",
                "valueText": stykke_ref
            })
        
        if nummer_ref:
            operands.append({
                "path": ["nr"],
                "operator": "Equal",
                "valueText": nummer_ref
            })
        
        operands.append({
            "path": ["is_current_version"],
            "operator": "Equal",
            "valueBoolean": True
        })
        
        if law_filter:
            operands.append({
                "path": ["title"],
                "operator": "Equal",
                "valueText": law_filter
            })
        
        return {
            "operator": "And",
            "operands": operands
        }
    
    def _build_paragraph_law_where_clause(self, paragraph_ref: str, law_filter: str) -> Dict:
        """Build where clause for § X in specific law"""
        return {
            "operator": "And",
            "operands": [
                {
                    "path": ["type"],
                    "operator": "Equal",
                    "valueText": "paragraf"
                },
                {
                    "path": ["paragraph"],
                    "operator": "Equal",
                    "valueText": paragraph_ref
                },
                {
                    "path": ["title"],
                    "operator": "Like",
                    "valueText": f"*{law_filter}*"
                },
                {
                    "path": ["is_current_version"],
                    "operator": "Equal",
                    "valueBoolean": True
                }
            ]
        }
    
    def _build_paragraph_where_clause(self, paragraph_ref: str) -> Dict:
        """Build simple where clause for § X"""
        return {
            "operator": "And",
            "operands": [
                {
                    "path": ["type"],
                    "operator": "Equal",
                    "valueText": "paragraf"
                },
                {
                    "path": ["paragraph"],
                    "operator": "Equal",
                    "valueText": paragraph_ref
                },
                {
                    "path": ["is_current_version"],
                    "operator": "Equal",
                    "valueBoolean": True
                }
            ]
        }
    
    def detect_paragraph_references(self, query: str) -> List[str]:
        """Extract paragraph numbers from query (§ 16, §16, § 33A, § 33 A, etc.)"""
        # Enhanced pattern to handle spacing: § 33A, § 33 A, §33A, §33 A
        paragraph_pattern = r'§\s*(\d+(?:\s*[A-Za-z]*)?)'
        raw_matches = re.findall(paragraph_pattern, query)
        
        # Clean up matches: remove internal spaces (§ 33 A → 33A)
        cleaned_matches = []
        for match in raw_matches:
            cleaned = re.sub(r'\s+', '', match)  # Remove all spaces
            if cleaned:  # Only add non-empty matches
                cleaned_matches.append(cleaned)
        
        return cleaned_matches
    
    def _format_search_results(self, chunks: List[Dict], search_method: str) -> List[Dict]:
        """Format search results with metadata"""
        results = []
        
        for chunk in chunks:
            # Add search metadata
            chunk['search_method'] = search_method
            
            # Ensure score exists
            if '_additional' in chunk and 'score' in chunk['_additional']:
                chunk['score'] = chunk['_additional']['score']
            else:
                chunk['score'] = 0.8  # Default score
            
            # Expand paragraph with related notes if applicable
            if chunk.get('type') == 'paragraf':
                expanded_chunks = self._expand_paragraph_with_notes(chunk)
                results.extend(expanded_chunks)
            else:
                results.append(chunk)
        
        return results
    
    def _normalize_paragraph(self, paragraph_text: str) -> str:
        """Normalize paragraph text for consistent comparison"""
        # Remove extra whitespace and normalize
        normalized = re.sub(r'\s+', ' ', paragraph_text.strip())
        return normalized
    
    def _expand_paragraph_with_notes(self, paragraph_chunk: Dict) -> List[Dict]:
        """
        Expand paragraph with related notes for comprehensive context
        """
        results = [paragraph_chunk]  # Start with the paragraph itself
        
        # TODO: Implement note expansion logic here if needed
        # For now, just return the paragraph
        
        return results
    
    def _format_jurv_results(self, chunks: List[Dict], search_method: str) -> List[Dict]:
        """Format JURV search results to match expected structure"""
        results = []
        
        for chunk in chunks:
            # Map JURV fields to expected structure
            formatted_chunk = {
                'chunk_id': chunk.get('chunk_id', ''),
                'text': chunk.get('content', ''),  # JURV uses 'content' field
                'content': chunk.get('content', ''),
                'title': chunk.get('title', '') or chunk.get('section_title', ''),
                'topic': chunk.get('topic', '') or chunk.get('heading', ''),
                'type': chunk.get('type', 'jurv_document'),
                'document_name': 'Den Juridiske Vejledning',
                'source_class': 'JURVDocument',
                'section_title': chunk.get('section_title', ''),
                'section_path': chunk.get('section_path', ''),
                'keywords': chunk.get('keywords', []),
                'search_method': search_method,
                'score': chunk.get('_additional', {}).get('score', 0.7)
            }
            
            results.append(formatted_chunk)
        
        return results
    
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
        if len(results) < limit:
            remaining_limit = limit - len(results)
            if self.verbose:
                print(f"   🔍 Fylder op med {remaining_limit} semantiske resultater")
            additional_results = self.search_semantic(query, remaining_limit)
            results.extend(additional_results)
        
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
        """
        Search semantically but only in paragraph type documents
        This combines semantic power with paragraph focus
        Enhanced for better legal concept discovery
        """
        try:
            if self.verbose:
                print(f"   📖 Semantic search (kun paragraffer)")
            
            # Create enriched query for better legal concept matching
            enriched_query = self._enrich_legal_query(query)
            
            # Semantic search with type filter for paragraphs
            results = (
                self.client.query
                .get("LegalDocument", ALL_FIELDS)
                .with_near_text({
                    "concepts": [enriched_query, query]  # Use both original and enriched
                })
                .with_where({
                    "operator": "And",
                    "operands": [
                        {
                            "path": ["type"],
                            "operator": "Equal",
                            "valueText": "paragraf"
                        },
                        {
                            "path": ["is_current_version"],
                            "operator": "Equal",
                            "valueBoolean": True
                        }
                    ]
                })
                .with_limit(limit)
                .with_additional(["score"])
                .do()
            )
            
            chunks = results.get('data', {}).get('Get', {}).get('LegalDocument', [])
            return self._format_search_results(chunks, "semantic_paragraphs")
            
        except Exception as e:
            if self.verbose:
                print(f"   ❌ Semantic paragraphs search fejl: {e}")
            return []
    
    def _enrich_legal_query(self, query: str) -> str:
        """
        Enrich query with related legal concepts for better discovery
        """
        query_lower = query.lower()
        enrichments = []
        
        # Add related concepts for skattepligt queries
        if any(term in query_lower for term in ['skattepligt', 'beskatning']):
            enrichments.extend(['kildeskatteloven', 'KSL', 'bopæl', 'ophold'])
        
        # Add related concepts for bopæl queries  
        if 'bopæl' in query_lower:
            enrichments.extend(['KSL § 1', 'helårsbolig', 'hjemsted'])
        
        # Add related concepts for international queries
        if any(term in query_lower for term in ['international', 'udland', 'sverige', 'dobbelt']):
            enrichments.extend(['dobbeltbeskatningsoverenskomst', 'kildestat', 'bopælsstat'])
        
        # Add related concepts for time-based queries
        if any(term in query_lower for term in ['indtræder', 'hvornår', 'ophold']):
            enrichments.extend(['6 måneder', 'KSL § 8', 'perioder'])
        
        if enrichments:
            return f"{query} {' '.join(enrichments)}"
        return query
    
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
    
    def search_semantic_with_law_filter(self, query: str, limit: int, law_filter: Optional[str] = None) -> List[Dict]:
        """
        Semantic search with optional law filtering
        """
        try:
            if self.verbose and law_filter:
                print(f"   🧠 Semantic search (filtered: {law_filter})")
            elif self.verbose:
                print(f"   🧠 Semantic search")
            
            query_builder = (
                self.client.query
                .get("LegalDocument", ALL_FIELDS)
                .with_near_text({
                    "concepts": [query]
                })
            )
            
            # Build where clause with law filtering
            where_conditions = [{
                "path": ["is_current_version"],
                "operator": "Equal",
                "valueBoolean": True
            }]
            
            # Add law filter if specified - USE TITLE FIELD (not document_name which is None)
            if law_filter:
                where_conditions.append({
                    "path": ["title"],
                    "operator": "Equal",
                    "valueText": law_filter
                })
            
            # Apply where conditions
            if len(where_conditions) == 1:
                query_builder = query_builder.with_where(where_conditions[0])
            else:
                query_builder = query_builder.with_where({
                    "operator": "And",
                    "operands": where_conditions
                })
            
            results = query_builder.with_limit(limit).do()
            
            chunks = results.get('data', {}).get('Get', {}).get('LegalDocument', [])
            
            if self.verbose:
                filtered_text = f" (law-filtered)" if law_filter else ""
                print(f"   ✅ Found {len(chunks)} semantic results{filtered_text}")
            
            return self._format_search_results(chunks, "semantic")
            
        except Exception as e:
            if self.verbose:
                print(f"   ❌ Semantic search error: {e}")
            return []
    
    def search_precise_paragraph_with_law_filter(self, query: str, limit: int = 5, law_filter: Optional[str] = None) -> List[Dict]:
        """
        Precise paragraph search with optional law filtering
        Enhanced to handle spacing variations in database (§ 33A vs § 33 A)
        """
        try:
            if self.verbose:
                filter_text = f" (law: {law_filter})" if law_filter else ""
                print(f"   📋 Precise paragraph search{filter_text}")
            
            # Detect paragraph and stykke references
            paragraph_refs = self.detect_paragraph_references(query)
            stykke_refs = self.detect_stykke_references(query)
            
            if not paragraph_refs:
                return []
            
            all_results = []
            
            for paragraph_ref in paragraph_refs:
                # Generate spacing variations for database search
                # paragraph_ref is now clean (e.g., "33A") due to fixed regex
                paragraph_patterns = self._generate_paragraph_spacing_patterns(paragraph_ref)
                
                if self.verbose:
                    print(f"   🔍 Searching paragraph patterns: {paragraph_patterns}")
                
                for pattern in paragraph_patterns:
                    if stykke_refs:
                        for stykke_ref in stykke_refs:
                            where_clause = self._build_precise_where_clause_for_pattern(pattern, stykke_ref, law_filter)
                            results = self._execute_pattern_query(where_clause, limit)
                            all_results.extend(results)
                    else:
                        where_clause = self._build_precise_where_clause_for_pattern(pattern, "", law_filter)
                        results = self._execute_pattern_query(where_clause, limit)
                        all_results.extend(results)
            
            # Remove duplicates
            seen_ids = set()
            unique_results = []
            for result in all_results:
                chunk_id = result.get('chunk_id')
                if chunk_id and chunk_id not in seen_ids:
                    seen_ids.add(chunk_id)
                    unique_results.append(result)
            
            if self.verbose:
                print(f"   ✅ Found {len(unique_results)} unique precise results")
            
            return self._format_search_results(unique_results[:limit], "precise_paragraph")
            
        except Exception as e:
            if self.verbose:
                print(f"   ❌ Precise paragraph search error: {e}")
            return []
    
    def _generate_paragraph_spacing_patterns(self, paragraph_ref: str) -> List[str]:
        """
        Generate all spacing patterns for a paragraph reference
        Input: "33A" -> Output: ["§ 33A", "§ 33 A", "§33A", "§33 A"]
        """
        patterns = []
        
        # Pattern 1: § 33A (space before, no space in middle)
        patterns.append(f"§ {paragraph_ref}")
        
        # Pattern 2: §33A (no spaces)
        patterns.append(f"§{paragraph_ref}")
        
        # For multi-character suffixes, add spaced versions
        if len(paragraph_ref) > 2 and paragraph_ref[2:].isalpha():
            number_part = paragraph_ref[:2]  # "33"
            letter_part = paragraph_ref[2:]  # "A"
            
            # Pattern 3: § 33 A (spaces before and in middle)
            patterns.append(f"§ {number_part} {letter_part}")
            
            # Pattern 4: §33 A (no space before, space in middle)
            patterns.append(f"§{number_part} {letter_part}")
        
        return patterns
    
    def _build_precise_where_clause_for_pattern(self, paragraph_pattern: str, stykke_ref: str, law_filter: Optional[str] = None) -> Dict:
        """Build where clause for a specific paragraph pattern"""
        operands = [
            {
                "path": ["type"],
                "operator": "Equal", 
                "valueText": "paragraf"
            },
            {
                "path": ["paragraph"],
                "operator": "Equal",
                "valueText": paragraph_pattern
            },
            {
                "path": ["is_current_version"],
                "operator": "Equal",
                "valueBoolean": True
            }
        ]
        
        if stykke_ref:
            operands.append({
                "path": ["stk"],
                "operator": "Equal",
                "valueText": stykke_ref
            })
        
        if law_filter:
            operands.append({
                "path": ["title"],
                "operator": "Equal",
                "valueText": law_filter
            })
        
        return {
            "operator": "And",
            "operands": operands
        }
    
    def _execute_pattern_query(self, where_clause: Dict, limit: int) -> List[Dict]:
        """Execute a single pattern query"""
        try:
            query_result = (
                self.client.query
                .get("LegalDocument", ALL_FIELDS)
                .with_where(where_clause)
                .with_limit(limit)
                .do()
            )
            return query_result.get('data', {}).get('Get', {}).get('LegalDocument', [])
        except Exception as e:
            if self.verbose:
                print(f"   ❌ Pattern query error: {e}")
            return [] 