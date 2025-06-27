#!/usr/bin/env python3
"""
SEARCH ENGINE - Modular juridisk søgemaskine
Opgraderet til modulær arkitektur - kan importeres af andre systemer
"""

import weaviate
import os
from dotenv import load_dotenv
from typing import List, Dict, Optional, Any
import time
from openai import OpenAI
import re

# Import token tracking
from token_tracker import track_embedding_global, get_global_tracker

# Indlæs miljøvariabler
load_dotenv()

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

class SearchEngine:
    """
    Modular juridisk søgemaskine - kan genbruges af andre systemer
    
    Funktioner:
    - Præcis paragraf søgning (§, stk, nr)
    - Semantisk søgning
    - Keyword søgning  
    - Auto-valg af optimal søgestrategi
    - Hybrid søgning
    - Token tracking integration
    """
    
    def __init__(self, weaviate_url: str = "http://localhost:8080", verbose: bool = True, enable_graph_retrieval: bool = False):
        """
        Initialize søgemaskinen
        
        Args:
            weaviate_url: URL til Weaviate database
            verbose: Print debug information
            enable_graph_retrieval: Enable graph-enhanced retrieval
        """
        self.weaviate_url = weaviate_url
        self.verbose = verbose
        self.enable_graph_retrieval = enable_graph_retrieval
        self.graph_retriever = None
        
        # Get OpenAI API key
        openai_api_key = os.getenv("OPENAI_API_KEY")
        if not openai_api_key and verbose:
            print("⚠️ ADVARSEL: OPENAI_API_KEY miljøvariabel mangler - semantic search vil ikke virke!")
        
        # Connect til Weaviate MED OpenAI API key og dimension fix
        additional_headers = {}
        if openai_api_key:
            additional_headers["X-OpenAI-Api-Key"] = openai_api_key
            # Force 1024 dimensions for compatibility with existing data
            additional_headers["X-OpenAI-Dimensions"] = "1024"
        
        self.client = weaviate.Client(
            url=weaviate_url,
            additional_headers=additional_headers
        )
        
        # Test forbindelse
        if not self.test_connection():
            raise ConnectionError(f"Kan ikke forbinde til Weaviate på {weaviate_url}")
        
        if self.verbose:
            print(f"✅ Søgemaskine forbundet til Weaviate ({weaviate_url})")
            if openai_api_key:
                print(f"✅ OpenAI API key konfigureret - semantic search aktiveret (1024 dims)")
        
        # Initialize graph retrieval if enabled
        if enable_graph_retrieval:
            try:
                import sys
                import os
                parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                sys.path.append(parent_dir)
                from graph_retriever import get_graph_retriever
                self.graph_retriever = get_graph_retriever()
                if self.verbose:
                    print(f"✅ Graph retrieval aktiveret - {len(self.graph_retriever.get_available_graphs())} grafer tilgængelige")
            except Exception as e:
                if self.verbose:
                    print(f"⚠️ Graph retrieval kunne ikke initialiseres: {e}")
                self.graph_retriever = None
    
    def test_connection(self) -> bool:
        """Test om Weaviate forbindelse virker"""
        try:
            self.client.schema.get()
            return True
        except Exception as e:
            if self.verbose:
                print(f"❌ Weaviate forbindelse fejlede: {e}")
            return False
    
    def search(self, query: str, limit: int = 5, search_type: str = "auto") -> List[Dict]:
        """
        Hovedsøgefunktion - automatisk valg af optimal strategi
        
        Args:
            query: Søgeforespørgsel
            limit: Maksimalt antal resultater
            search_type: "auto", "paragraph", "semantic", "keyword", "hybrid"
            
        Returns:
            Liste af søgeresultater
        """
        start_time = time.time()
        
        if self.verbose:
            print(f"\n🔍 SØGER: {query} (type: {search_type}, limit: {limit})")
        
        # Automatisk valg af søgestrategi
        if search_type == "auto":
            search_type = self._determine_search_strategy(query)
            if self.verbose:
                print(f"   📊 Auto-valgt strategi: {search_type}")
        
        # Udfør søgning baseret på strategi
        if search_type == "paragraph_first" or search_type == "paragraph":
            results = self._search_paragraph_first(query, limit)
        elif search_type == "semantic_first" or search_type == "semantic":
            results = self._search_semantic_first(query, limit)
        elif search_type == "keyword":
            results = self._search_keyword(query, limit)
        elif search_type == "hybrid":
            results = self._search_hybrid(query, limit)
        else:
            # Fallback til paragraph_first
            results = self._search_paragraph_first(query, limit)
        
        search_time = time.time() - start_time
        
        if self.verbose:
            print(f"   📄 Fandt {len(results)} resultater på {search_time:.2f}s")
            
        return results
    
    def _determine_search_strategy(self, query: str) -> str:
        """
        Intelligent valg af søgestrategi baseret på query indhold
        
        Prioritering:
        1. Paragraf søgning hvis § eller juridiske referencer
        2. Paragraph_first for konceptuelle spørgsmål (sikrer paragraph prioritet)
        3. Semantisk søgning for helt generelle spørgsmål
        """
        query_lower = query.lower()
        
        # Check for juridiske referencer
        juridisk_patterns = [
            '§', 'paragraf', 'stk', 'stykke', 'nr', 'nummer', 
            'kildeskatteloven', 'ligningsloven', 'aktieavancebeskatningsloven',
            'ksl', 'lov nr', 'bekendtgørelse'
        ]
        
        if any(pattern in query_lower for pattern in juridisk_patterns):
            return "paragraph_first"
        
        # Check for konceptuelle spørgsmål - ÆNDRET til paragraph_first
        # Juridiske koncepter bør prioritere paragraffer over noter
        konceptuel_patterns = [
            'hvad er', 'hvordan', 'hvorfor', 'forskel', 'sammenhæng',
            'betydning', 'definition', 'forklaring', 'eksempel',
            'sammenlignende', 'forskel mellem', 'i forhold til'
        ]
        
        if any(pattern in query_lower for pattern in konceptuel_patterns):
            return "paragraph_first"  # ÆNDRET fra "semantic_first"
        
        # Check for sammenlignende spørgsmål
        sammenlignende_patterns = [
            'forskel mellem', 'sammenligne', 'versus', 'vs'
        ]
        
        if any(pattern in query_lower for pattern in sammenlignende_patterns):
            return "paragraph_first"  # ÆNDRET fra "hybrid"
        
        # Default til paragraph_first for juridiske søgninger
        return "paragraph_first"
    
    def _search_paragraph_first(self, query: str, limit: int) -> List[Dict]:
        """
        Paragraf-først strategi: Prioriterer juridiske paragraffer
        """
        results = []
        
        # 1. Først: Præcis paragraf søgning (hvis § referencer detekteret)
        paragraph_refs = self.detect_paragraph_references(query)
        if paragraph_refs:
            if self.verbose:
                print(f"   🎯 Detekterede § referencer, bruger præcis søgning")
            paragraph_results = self._search_precise_paragraph(query, limit // 2)
            if paragraph_results:
                results.extend(paragraph_results)
        
        # 2. Ellers/Derefter: Semantisk søgning kun i PARAGRAFFER (denne metode virker bedst!)
        if len(results) < limit:
            remaining = limit - len(results)
            if self.verbose:
                print(f"   📖 Søger semantisk i paragraffer (remaining: {remaining})")
            
            # Use the working semantic paragraphs method
            semantic_para_results = self._search_semantic_paragraphs_only(query, remaining)
            
            if semantic_para_results:
                # Undgå dubletter
                existing_ids = {r.get('chunk_id') for r in results}
                for result in semantic_para_results:
                    if result and result.get('chunk_id') not in existing_ids:
                        results.append(result)
                        if len(results) >= limit:
                            break
        
        # 3. Hvis stadig ikke nok: Almindelig semantisk søgning som fallback
        if len(results) < limit:
            remaining = limit - len(results)
            if self.verbose:
                print(f"   🔄 Fallback til almindelig semantic (remaining: {remaining})")
            
            fallback_results = self._search_semantic(query, remaining)
            if fallback_results:
                existing_ids = {r.get('chunk_id') for r in results}
                for result in fallback_results:
                    if result and result.get('chunk_id') not in existing_ids:
                        results.append(result)
                        if len(results) >= limit:
                            break
        
        return results[:limit]
    
    def _search_semantic_first(self, query: str, limit: int) -> List[Dict]:
        """
        Semantisk-først strategi: Prioriterer semantisk søgning men BOOST paragraffer
        """
        results = []
        
        # 1. Først: Semantisk søgning kun i PARAGRAFFER (højere prioritet)
        paragraph_boost_limit = max(1, limit * 2 // 3)  # 2/3 af limit til paragraffer
        paragraph_results = self._search_semantic_paragraphs_only(query, paragraph_boost_limit)
        if paragraph_results:
            results.extend(paragraph_results)
            if self.verbose:
                print(f"   📖 Paragraph-boost fandt {len(paragraph_results)} paragraffer")
        
        # 2. Derefter: Almindelig semantisk søgning for at fylde op
        if len(results) < limit:
            remaining = limit - len(results)
            all_semantic_results = self._search_semantic(query, remaining)
            
            if all_semantic_results:
                # Undgå dubletter
                existing_ids = {r.get('chunk_id') for r in results}
                for result in all_semantic_results:
                    if result and result.get('chunk_id') not in existing_ids:
                        results.append(result)
                        if len(results) >= limit:
                            break
        
        return results[:limit]
    
    def _search_semantic_paragraphs_only(self, query: str, limit: int) -> List[Dict]:
        """Semantisk søgning kun i paragraffer"""
        try:
            # Create OpenAI client and get 1024-dimensional embedding
            openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
            
            response = openai_client.embeddings.create(
                model="text-embedding-3-large",
                input=query,
                dimensions=1024
            )
            
            # Track token usage
            track_embedding_global(
                process_name="search_engine",
                query=query,
                response=response,
                model="text-embedding-3-large",
                metadata={
                    "search_type": "semantic_paragraphs_only",
                    "limit": limit,
                    "dimensions": 1024
                }
            )
            
            embedding = response.data[0].embedding
            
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
                if chunk:  # Check chunk is not None
                    expanded_results.append(chunk)
                    
                    # Add related notes for each paragraph found
                    if chunk.get('type') == 'paragraf':
                        related_notes = chunk.get('related_note_chunks', [])
                        
                        # Ensure related_notes is always a list, handle None case
                        if related_notes is None:
                            related_notes = []
                        
                        if related_notes:
                            for note_id in related_notes[:1]:  # Max 1 note per paragraph
                                if note_id:
                                    note_result = self.get_chunk_by_id(note_id)
                                    if note_result and not any(existing.get('chunk_id') == note_result.get('chunk_id') for existing in expanded_results):
                                        expanded_results.append(note_result)
            
            return expanded_results[:limit]
            
        except Exception as e:
            if self.verbose:
                print(f"   ❌ Semantic paragraphs-only fejlede: {e}")
            return []
    
    def _search_hybrid(self, query: str, limit: int) -> List[Dict]:
        """
        Hybrid søgning: Kombinerer alle metoder med vægtning
        """
        results = []
        per_method = max(1, limit // 3)
        
        # Få resultater fra alle metoder
        paragraph_results = self._search_precise_paragraph(query, per_method)
        semantic_results = self._search_semantic(query, per_method)
        keyword_results = self._search_keyword(query, per_method)
        
        # Ensure all results are lists
        if paragraph_results is None:
            paragraph_results = []
        if semantic_results is None:
            semantic_results = []
        if keyword_results is None:
            keyword_results = []
        
        # Kombiner med prioritering
        all_results = []
        
        # Højeste prioritet: paragraf resultater
        all_results.extend([(r, 'paragraph') for r in paragraph_results])
        
        # Mellem prioritet: semantisk resultater  
        all_results.extend([(r, 'semantic') for r in semantic_results])
        
        # Laveste prioritet: keyword resultater
        all_results.extend([(r, 'keyword') for r in keyword_results])
        
        # Fjern dubletter og behold prioritering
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
    
    def _search_precise_paragraph(self, query: str, limit: int) -> List[Dict]:
        """
        PRÆCIS PARAGRAF SØGNING - Advanced hierarchical search from simple_search.py
        """
        # Detect paragraph components
        paragraph_refs = self.detect_paragraph_references(query)
        stykke_refs = self.detect_stykke_references(query)  
        nummer_refs = self.detect_nummer_references(query)
        law_filter = self.detect_law_filter(query)
        
        if not paragraph_refs:
            # No specific paragraphs detected - try semantic search
            return self._search_semantic(query, limit)
            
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
                            .get("LegalDocument", [
                                "text", "title", "topic", "heading", "paragraph", "stk", "nr", "type",
                                "chunk_id", "law_number", "document_name", "related_note_chunks"
                            ])
                            .with_where(strategy['where'])
                            .with_limit(strategy['limit'])
                            .do()
                        )
                        
                        documents = results.get('data', {}).get('Get', {}).get('LegalDocument', [])
                        
                        if documents:
                            found_results = True
                            
                        for doc in documents:
                            if doc and not any(existing and existing.get('chunk_id') == doc.get('chunk_id') for existing in all_results):
                                all_results.append(doc)
                                
                                # Add related notes for paragraphs
                                if doc.get('type') == 'paragraf':
                                    related_notes = doc.get('related_note_chunks', [])
                                    
                                    # Ensure related_notes is always a list, handle None case
                                    if related_notes is None:
                                        related_notes = []
                                    
                                    if related_notes:
                                        for note_id in related_notes[:1]:  # Max 1 note per paragraph
                                            if note_id:
                                                note_result = self.get_chunk_by_id(note_id)
                                                if note_result and not any(existing and existing.get('chunk_id') == note_result.get('chunk_id') for existing in all_results):
                                                    all_results.append(note_result)
                        
                        # Stop if we have enough high-priority results
                        if strategy['priority'] <= 2 and len(all_results) >= limit:
                            break
                            
                    except Exception as e:
                        if self.verbose:
                            print(f"   ❌ Strategy fejl: {e}")
                        continue
                
                # If no results found, try semantic search as fallback
                if not found_results:
                    if self.verbose:
                        print(f"⚠️  WHERE-søgning gav ingen resultater - prøver semantic fallback")
                    fallback_results = self._search_semantic(query, limit)
                    if fallback_results:
                        all_results.extend(fallback_results)
                        
            except Exception as e:
                if self.verbose:
                    print(f"❌ Fejl ved paragraf søgning for § {paragraph_ref}: {e}")
                # Try semantic search as fallback
                fallback_results = self._search_semantic(query, limit)
                if fallback_results:
                    all_results.extend(fallback_results)
                continue
        
        formatted_results = self._format_search_results(all_results[:limit], "precise_paragraph")
        return formatted_results if formatted_results else []
    
    def _build_precise_where_clause(self, paragraph_ref: str, stykke_ref: str, law_filter: Optional[str] = None) -> Dict:
        """Build precise WHERE clause for paragraph + stykke + optional law"""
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
        """Build precise WHERE clause for paragraph + stykke + nummer + optional law"""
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
        """Build WHERE clause for paragraph + law"""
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
        """Build WHERE clause for paragraph only"""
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
    
    def _search_semantic(self, query: str, limit: int) -> List[Dict]:
        """Semantisk vektorsøgning med manual vector search (1024-dim fix)"""
        try:
            # Create OpenAI client and get 1024-dimensional embedding
            openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
            
            # Force 1024 dimensions to match existing data
            response = openai_client.embeddings.create(
                model="text-embedding-3-large",
                input=query,
                dimensions=1024
            )
            
            # Track token usage
            track_embedding_global(
                process_name="search_engine",
                query=query,
                response=response,
                model="text-embedding-3-large",
                metadata={
                    "search_type": "semantic",
                    "limit": limit,
                    "dimensions": 1024
                }
            )
            
            embedding = response.data[0].embedding
            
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
                print(f"   ❌ Semantisk søgning fejlede: {e}")
            # Fallback to keyword search
            return self._search_keyword(query, limit)
    
    def _search_keyword(self, query: str, limit: int) -> List[Dict]:
        """Keyword-baseret tekstsøgning"""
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
                print(f"   ❌ Keyword søgning fejlede: {e}")
            return []
    
    def _search_semantic_with_juridisk_boost(self, query: str, limit: int) -> List[Dict]:
        """Semantisk søgning med boost til juridiske dokumenter"""
        try:
            # Ensure limit is always positive
            boost_limit = max(1, limit // 2)
            
            # Først: Søg kun i paragraffer
            paragraph_results = (
                self.client.query
                .get("LegalDocument", [
                    "text", "title", "topic", "heading", "nr", "type",
                    "chunk_id", "law_number", "document_name"
                ])
                .with_near_text({"concepts": [query]})
                .with_where({
                    "path": ["type"],
                    "operator": "Equal", 
                    "valueText": "paragraf"
                })
                .with_limit(boost_limit)
                .with_additional(["certainty"])
                .do()
            )
            
            results = paragraph_results.get('data', {}).get('Get', {}).get('LegalDocument', [])
            if results is None:
                results = []
            
            # Hvis ikke nok resultater, søg i alle dokumenter
            if len(results) < limit:
                remaining = limit - len(results)
                remaining = max(1, remaining)  # Ensure remaining is positive
                all_results = self._search_semantic(query, remaining * 2)
                
                # Ensure all_results is always a list
                if all_results is None:
                    all_results = []
                
                # Format results first to ensure we have proper structure
                formatted_results = self._format_search_results(results, "paragraph_semantic")
                if formatted_results is None:
                    formatted_results = []
                
                # Tilføj dem der ikke allerede er med
                existing_ids = {r.get('chunk_id') for r in formatted_results if r}
                for result in all_results:
                    if result and result.get('chunk_id') not in existing_ids:
                        results.append(result)
                        if len(results) >= limit:
                            break
            
            return self._format_search_results(results, "semantic_boosted")[:limit]
            
        except Exception as e:
            if self.verbose:
                print(f"   ⚠️ Juridisk boost fejlede: {e}")
            fallback_results = self._search_semantic(query, limit)
            return fallback_results if fallback_results is not None else []
    
    def _build_juridisk_where_filter(self, query: str) -> Optional[Dict]:
        """Byg where filter for juridiske referencer"""
        
        # Udtræk § referencer  
        import re
        
        # Match § nummer
        section_match = re.search(r'§\s*(\d+[a-z]*)', query.lower())
        if section_match:
            section_num = section_match.group(1)
            return {
                "path": ["topic"],
                "operator": "Like",
                "valueText": f"*§ {section_num}*"
            }
        
        # Match lovnavne
        if 'kildeskatteloven' in query.lower() or 'ksl' in query.lower():
            return {
                "path": ["title"],
                "operator": "Like", 
                "valueText": "*kildeskattelov*"
            }
        
        if 'ligningsloven' in query.lower():
            return {
                "path": ["title"],
                "operator": "Like",
                "valueText": "*ligningslov*"
            }
        
        if 'aktieavancebeskatningsloven' in query.lower():
            return {
                "path": ["title"],
                "operator": "Like",
                "valueText": "*aktieavancebeskatning*"
            }
        
        return None
    
    def _expand_paragraph_with_notes(self, paragraph_chunk: Dict) -> List[Dict]:
        """
        Smart chunk expansion - hent ALLE noter automatisk når en paragraf findes
        
        Args:
            paragraph_chunk: En paragraf chunk der skal udvides med noter
            
        Returns:
            Liste med paragraf + alle dens noter
        """
        expanded_chunks = [paragraph_chunk]
        
        # Tjek om det er en paragraf med relaterede noter
        if paragraph_chunk.get('type') == 'paragraf':
            related_note_ids = paragraph_chunk.get('related_note_chunks', [])
            
            # Ensure related_note_ids is always a list, handle None case
            if related_note_ids is None:
                related_note_ids = []
            
            if related_note_ids and self.verbose:
                print(f"   📝 Udvider med {len(related_note_ids)} relaterede noter...")
            
            # Hent hver relateret note
            for note_id in related_note_ids:
                if note_id:  # Sikr at note_id ikke er None/tom
                    try:
                        note_results = (
                            self.client.query
                            .get("LegalDocument", [
                                "text", "title", "topic", "heading", "nr", "type",
                                "chunk_id", "law_number", "document_name"
                            ])
                            .with_where({
                                "path": ["chunk_id"],
                                "operator": "Equal",
                                "valueText": note_id
                            })
                            .with_limit(1)
                            .do()
                        )
                        
                        note_docs = note_results.get('data', {}).get('Get', {}).get('LegalDocument', [])
                        if note_docs:
                            expanded_chunks.extend(note_docs)
                            
                    except Exception as e:
                        if self.verbose:
                            print(f"   ⚠️ Kunne ikke hente note {note_id}: {e}")
        
        return expanded_chunks
    
    def _format_search_results(self, chunks: List[Dict], search_method: str) -> List[Dict]:
        """Formater søgeresultater til standard format med smart chunk expansion"""
        # Ensure chunks is always a list
        if chunks is None:
            chunks = []
        
        # Smart expansion: udvid paragraffer med deres noter
        expanded_chunks = []
        seen_chunk_ids = set()
        
        for chunk in chunks:
            if chunk and chunk.get('chunk_id') not in seen_chunk_ids:
                # Udvid paragraf med noter
                if chunk.get('type') == 'paragraf':
                    expanded = self._expand_paragraph_with_notes(chunk)
                    for expanded_chunk in expanded:
                        if expanded_chunk and expanded_chunk.get('chunk_id') not in seen_chunk_ids:
                            expanded_chunks.append(expanded_chunk)
                            seen_chunk_ids.add(expanded_chunk.get('chunk_id', ''))
                else:
                    # For ikke-paragraffer, tilføj direkte
                    expanded_chunks.append(chunk)
                    seen_chunk_ids.add(chunk.get('chunk_id', ''))
        
        # Nu formater de udvidede chunks
        formatted_results = []
        
        for chunk in expanded_chunks:
            # Håndter både direkte chunks og nested structure
            if isinstance(chunk, dict) and '_additional' in chunk:
                # Weaviate format med _additional
                additional = chunk.get('_additional', {})
                result = {
                    'chunk_id': chunk.get('chunk_id', ''),
                    'text': chunk.get('text', ''),
                    'title': chunk.get('title', ''),
                    'paragraph': chunk.get('topic', ''),  # Use topic as paragraph
                    'stk': chunk.get('heading', ''),      # Use heading as stk
                    'nr': chunk.get('nr', ''),
                    'type': chunk.get('type', ''),
                    'law_number': chunk.get('law_number', ''),
                    'source_file': chunk.get('document_name', ''),  # Use document_name as source_file
                    'search_method': search_method,
                    'certainty': additional.get('certainty', 0.0),
                    'distance': additional.get('distance', 0.0)
                }
            else:
                # Simpelt dictionary format
                result = {
                    'chunk_id': chunk.get('chunk_id', ''),
                    'text': chunk.get('text', ''),
                    'title': chunk.get('title', ''),
                    'paragraph': chunk.get('topic', ''),  # Use topic as paragraph
                    'stk': chunk.get('heading', ''),      # Use heading as stk  
                    'nr': chunk.get('nr', ''),
                    'type': chunk.get('type', ''),
                    'law_number': chunk.get('law_number', ''),
                    'source_file': chunk.get('document_name', ''),  # Use document_name as source_file
                    'search_method': search_method,
                    'certainty': 0.0,
                    'distance': 0.0
                }
            
            formatted_results.append(result)
        
        return formatted_results
    
    def get_chunk_by_id(self, chunk_id: str) -> Optional[Dict]:
        """Hent specifik chunk baseret på ID"""
        try:
            results = (
                self.client.query
                .get("LegalDocument", [
                    "text", "title", "topic", "heading", "nr", "type",
                    "chunk_id", "law_number", "document_name"
                ])
                .with_where({
                    "path": ["chunk_id"],
                    "operator": "Equal",
                    "valueText": chunk_id
                })
                .with_limit(1)
                .do()
            )
            
            chunks = results.get('data', {}).get('Get', {}).get('LegalDocument', [])
            if chunks:
                return self._format_search_results(chunks, "direct_id")[0]
            
        except Exception as e:
            if self.verbose:
                print(f"❌ Fejl ved hentning af chunk {chunk_id}: {e}")
        
        return None
    
    def get_database_stats(self) -> Dict:
        """Hent statistikker om databasen"""
        try:
            # Totalt antal chunks
            total_results = (
                self.client.query
                .aggregate("LegalDocument")
                .with_meta_count()
                .do()
            )
            
            total_count = total_results.get('data', {}).get('Aggregate', {}).get('LegalDocument', [{}])[0].get('meta', {}).get('count', 0)
            
            # Simple count per type (compatibility fix for v3)
            type_counts = {}
            try:
                # Try the old v3 API first  
                for doc_type in ['paragraf', 'stykke', 'nummer', 'other']:
                    type_results = (
                        self.client.query
                        .aggregate("LegalDocument")
                        .with_where({
                            "path": ["type"],
                            "operator": "Equal",
                            "valueText": doc_type
                        })
                        .with_meta_count()
                        .do()
                    )
                    count = type_results.get('data', {}).get('Aggregate', {}).get('LegalDocument', [{}])[0].get('meta', {}).get('count', 0)
                    if count > 0:
                        type_counts[doc_type] = count
            except Exception:
                # If type counting fails, just use total
                type_counts = {"total": total_count}
            
            return {
                'total_chunks': total_count,
                'chunks_by_type': type_counts,
                'connection_status': 'connected'
            }
            
        except Exception as e:
            if self.verbose:
                print(f"❌ Fejl ved hentning af database stats: {e}")
            return {
                'total_chunks': 0,
                'chunks_by_type': {},
                'connection_status': 'error',
                'error': str(e)
            }
    
    def semantic_search(self, query: str, limit: int = 5) -> List[Dict]:
        """
        Public semantic search method - for kompatibilitet med andre systemer
        """
        return self._search_semantic(query, limit)
    
    def paragraph_search(self, query: str, limit: int = 5) -> List[Dict]:
        """
        Public paragraph search method - for kompatibilitet med andre systemer
        """
        return self._search_precise_paragraph(query, limit)
    
    def keyword_search(self, query: str, limit: int = 5) -> List[Dict]:
        """
        Public keyword search method - for kompatibilitet med andre systemer
        """
        return self._search_keyword(query, limit)

    # === PARAGRAPH DETECTION METHODS ===
    # From simple_search.py - for improved paragraph finding
    
    def detect_law_filter(self, query: str) -> Optional[str]:
        """Detekterer hvilken lov der refereres til i forespørgslen"""
        query_lower = query.lower()
        
        for law_key, law_title in LAW_FILTERS.items():
            if law_key in query_lower:
                if self.verbose:
                    print(f"🎯 Detekteret lov-filter: {law_title}")
                return law_title
        
        return None

    def detect_paragraph_references(self, query: str) -> List[str]:
        """Detekterer §-referencer i spørgsmål - FORBEDRET med stykke-matching"""
        patterns = [
            r'§\s*(\d+\s*[a-zA-Z]*)',       # § 15, § 33 A, § 15a osv.
            r'paragraf\s*(\d+\s*[a-zA-Z]*)', # paragraf 15, paragraf 33 A osv.
            r'section\s*(\d+\s*[a-zA-Z]*)',  # section 15, section 33 A osv.
        ]
        
        references = []
        for pattern in patterns:
            matches = re.findall(pattern, query.lower())
            # Normaliser mellemrum og store/små bogstaver
            normalized_matches = [match.strip().upper() for match in matches]
            references.extend(normalized_matches)
        
        return list(set(references))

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

# === INTERACTIVE FUNCTIONS ===

def interactive_search():
    """Interaktiv søgning - kan importeres og bruges"""
    
    # Initialize søgemaskine
    try:
        engine = SearchEngine()
    except Exception as e:
        print(f"❌ Kunne ikke initialisere søgemaskine: {e}")
        return
    
    print("\n🔍 INTERAKTIV JURIDISK SØGNING")
    print("=" * 50)
    print("Kommandoer:")
    print("  /stats    - Vis database statistikker")
    print("  /help     - Vis hjælp")
    print("  quit      - Afslut")
    print("\nEksempler:")
    print("  § 2")
    print("  kildeskattelovens § 33A")
    print("  hvad er skattepligt")
    
    while True:
        try:
            query = input("\n🔍 Søg: ").strip()
            
            if query.lower() in ['quit', 'q', 'exit']:
                print("👋 Farvel!")
                break
            elif query == '/stats':
                stats = engine.get_database_stats()
                print(f"\n📊 DATABASE STATISTIKKER:")
                print(f"   Total chunks: {stats['total_chunks']:,}")
                print(f"   Status: {stats['connection_status']}")
                if stats['chunks_by_type']:
                    print("   Per type:")
                    for type_name, count in stats['chunks_by_type'].items():
                        print(f"     {type_name}: {count:,}")
                continue
            elif query == '/help':
                print("\n💡 SØGETIPS:")
                print("• § nummer (f.eks. '§ 2')")  
                print("• Lovnavn + paragraf (f.eks. 'kildeskattelovens § 33A')")
                print("• Konceptuelle spørgsmål (f.eks. 'hvad er skattepligt')")
                print("• Stykke/nummer (f.eks. 'stk 3', 'nr 2')")
                continue
            elif not query:
                continue
            
            # Udfør søgning
            results = engine.search(query, limit=5)
            
            if results:
                print(f"\n📄 RESULTATER ({len(results)}):")
                print("-" * 60)
                
                for i, result in enumerate(results, 1):
                    print(f"\n{i}. {result.get('title', 'Ingen titel')}")
                    
                    # Vis juridisk reference hvis tilgængelig
                    ref_parts = []
                    if result.get('paragraph'):
                        ref_parts.append(result['paragraph'])
                    if result.get('stk'):
                        ref_parts.append(f"stk. {result['stk']}")
                    if result.get('nr'):
                        ref_parts.append(f"nr. {result['nr']}")
                    
                    if ref_parts:
                        print(f"   📍 {', '.join(ref_parts)}")
                    
                    print(f"   🔍 Metode: {result.get('search_method', 'unknown')}")
                    print(f"   📄 Type: {result.get('type', 'unknown')}")
                    
                    # Vis tekst preview
                    text = result.get('text', '')
                    preview = text[:200] + "..." if len(text) > 200 else text
                    print(f"   📝 {preview}")
                    
                    if result.get('certainty'):
                        print(f"   🎯 Certainty: {result['certainty']:.2f}")
            else:
                print("\n❌ Ingen resultater fundet")
                print("💡 Prøv at:")
                print("   • Formulere spørgsmålet anderledes")
                print("   • Bruge specifikke juridiske termer")
                print("   • Søge på paragraf numre (§ X)")
        
        except KeyboardInterrupt:
            print("\n👋 Afbrudt")
            break
        except EOFError:
            break

def main():
    """Hovedprogram for standalone brug"""
    import sys
    
    if len(sys.argv) > 1:
        # Kommandolinje søgning
        query = ' '.join(sys.argv[1:])
        engine = SearchEngine()
        results = engine.search(query)
        
        print(f"Søgeresultater for: {query}")
        for i, result in enumerate(results, 1):
            print(f"{i}. {result.get('title', 'N/A')}")
            print(f"   {result.get('text', '')[:200]}...")
    else:
        # Interaktiv mode
        interactive_search()

if __name__ == "__main__":
    main() 