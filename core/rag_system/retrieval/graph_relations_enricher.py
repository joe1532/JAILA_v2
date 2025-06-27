import logging
from typing import List, Dict, Any, Optional, Tuple
from core.retrieval.unified_graph_retriever import UnifiedGraphRetriever
from core.search.search_orchestrator import SearchOrchestrator
from core.llm.llm_manager import LLMManager
import time
import re

logger = logging.getLogger(__name__)

class GraphRelationsEnricher:
    """
    Graph Relations Enricher - CORRECT ARCHITECTURE
    ===============================================
    
    DESIGN PRINCIPLE:
    1. Graph = Relations discovery tool ("What should I be aware of?")
    2. LegalDocuments = Content source ("What is the text?") 
    3. Flow: Graph relations → Query enrichment → Search LegalDocuments ONLY
    
    Graph is NEVER used as data source, only for relationship discovery!
    """
    
    def __init__(self, weaviate_client, llm_manager: Optional[LLMManager] = None):
        self.client = weaviate_client
        self.llm_manager = llm_manager
        self.graph_retriever = UnifiedGraphRetriever(weaviate_client)
        self.search_orchestrator = SearchOrchestrator(weaviate_client)
        logger.info("✅ Graph Relations Enricher initialized")
    
    def search(self, query: str, limit: int = 10) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        CORRECT Graph Enhanced Search Architecture:
        1. Discover relations via graph (NO chunk mapping)
        2. Enrich query with relation context using LLM
        3. Search ONLY in LegalDocuments with enriched query
        4. Return LegalDocuments chunks + relation metadata
        """
        start_time = time.time()
        logger.info(f"🔍 Graph Relations Enhanced Search: '{query}'")
        
        # Step 1: Discover Relations via Graph (NO CHUNKS)
        logger.info("📊 Step 1: Graph Relations Discovery")
        relations_context = self._discover_relations(query)
        
        # Step 2: Enrich Query with Relations Context
        logger.info("🧠 Step 2: Query Enrichment with Relations")
        enriched_query = self._enrich_query_with_relations(query, relations_context)
        
        # Step 3: Search ONLY in LegalDocuments
        logger.info("📚 Step 3: Search ONLY in LegalDocuments")
        legal_results = self._search_legal_documents_only(enriched_query, limit)
        
        # Step 4: Prepare metadata with relations context
        metadata = {
            'original_query': query,
            'enriched_query': enriched_query,
            'relations_found': len(relations_context.get('relations', [])),
            'relations_context': relations_context,
            'search_time': time.time() - start_time,
            'source': 'graph_relations_enriched_legal_only',
            'legal_results_count': len(legal_results)
        }
        
        logger.info(f"✅ Graph Relations Enhanced Search completed: {len(legal_results)} LegalDocuments results in {metadata['search_time']:.3f}s")
        
        return legal_results, metadata
    
    def _discover_relations(self, query: str) -> Dict[str, Any]:
        """Discover relations via graph - NO chunk mapping, ONLY relations"""
        try:
            # Use graph ONLY for relations discovery
            graph_results = self.graph_retriever.search(query, limit=10, max_hops=2)
            
            relations_context = {
                'relations': [],
                'entities': [],
                'domains': set(),
                'cross_law_refs': [],
                'paragraph_refs': [],
                'related_concepts': []
            }
            
            for result in graph_results:
                # Extract relation information (NOT chunk content)
                entity_id = result.get('id', '')
                domain = result.get('domain', '')
                relations = result.get('relations', [])
                entity_type = result.get('entity_type', '')
                
                relations_context['entities'].append(entity_id)
                relations_context['domains'].add(domain)
                relations_context['relations'].extend(relations)
                
                # Extract paragraph references
                if '§' in entity_id:
                    relations_context['paragraph_refs'].append(entity_id)
                
                # Check for cross-law references
                if any(law in entity_id.lower() for law in ['kildeskatteloven', 'statsskatteloven', 'ejendomsavancebeskatning']):
                    relations_context['cross_law_refs'].append(entity_id)
                
                # Extract related concepts from entity types
                if entity_type and entity_type not in relations_context['related_concepts']:
                    relations_context['related_concepts'].append(entity_type)
            
            # Convert sets to lists for JSON serialization
            relations_context['domains'] = list(relations_context['domains'])
            
            logger.info(f"✅ Discovered {len(relations_context['relations'])} relations, {len(relations_context['entities'])} entities, {len(relations_context['cross_law_refs'])} cross-law refs")
            return relations_context
            
        except Exception as e:
            logger.warning(f"⚠️ Graph relations discovery failed: {e}")
            return {'relations': [], 'entities': [], 'domains': [], 'cross_law_refs': [], 'paragraph_refs': [], 'related_concepts': []}
    
    def _enrich_query_with_relations(self, original_query: str, relations_context: Dict[str, Any]) -> str:
        """Enrich query with relations context"""
        
        # If no relations found, return original query
        if not any([
            relations_context.get('relations'),
            relations_context.get('cross_law_refs'),
            relations_context.get('paragraph_refs'),
            relations_context.get('related_concepts')
        ]):
            logger.info("🔄 No relations found - using original query")
            return original_query
        
        # Simple enrichment without LLM if no LLM manager available
        if not self.llm_manager:
            return self._simple_query_enrichment(original_query, relations_context)
        
        try:
            # Create enrichment prompt for LLM
            context_parts = []
            
            if relations_context.get('paragraph_refs'):
                context_parts.append(f"Relaterede paragraffer: {', '.join(relations_context['paragraph_refs'][:5])}")
            
            if relations_context.get('cross_law_refs'):
                context_parts.append(f"Cross-law referencer: {', '.join(relations_context['cross_law_refs'][:3])}")
            
            if relations_context.get('domains'):
                context_parts.append(f"Domæner: {', '.join(relations_context['domains'])}")
            
            if relations_context.get('related_concepts'):
                context_parts.append(f"Relaterede begreber: {', '.join(relations_context['related_concepts'][:3])}")
            
            context_text = "\n".join(context_parts)
            
            enrichment_prompt = f"""Du er en juridisk ekspert der skal berige en søgequery med relevante juridiske termer.

ORIGINAL QUERY: {original_query}

FUNDNE RELATIONER:
{context_text}

OPGAVE: Berig den originale query med relevante juridiske termer og synonymer, men behold den oprindelige intention. Tilføj kun relevante termer der kan hjælpe med at finde de rigtige lovtekster.

Eksempel:
Original: "betingelser for § 33 A"  
Beriget: "betingelser for § 33 A lempelse udlandslempelse dobbeltbeskatning international skat arbejde udlandet"

Returner kun den berigede søgeterm - ingen forklaring:"""

            enriched = self.llm_manager.generate_response(
                enrichment_prompt,
                temperature=0.1,
                max_tokens=100
            )
            
            enriched_query = enriched.strip().strip('"').strip("'")
            logger.info(f"✅ Query enriched via LLM: '{original_query}' → '{enriched_query}'")
            return enriched_query
            
        except Exception as e:
            logger.warning(f"⚠️ LLM query enrichment failed: {e}, using simple enrichment")
            return self._simple_query_enrichment(original_query, relations_context)
    
    def _simple_query_enrichment(self, original_query: str, relations_context: Dict[str, Any]) -> str:
        """Simple query enrichment without LLM"""
        enrichment_terms = []
        
        # Add related paragraph references
        if relations_context.get('paragraph_refs'):
            for ref in relations_context['paragraph_refs'][:3]:
                if ref not in original_query:
                    enrichment_terms.append(ref)
        
        # Add domain-specific terms
        domain_terms = {
            'ligningsloven': ['ligning', 'indkomst', 'skat'],
            'kildeskatteloven': ['kildeskatte', 'A-skat', 'indeholdelse'],
            'international': ['udlandslempelse', 'dobbeltbeskatning', 'international'],
            'arbejde': ['løn', 'arbejde', 'ansættelse'],
            'erhverv': ['erhverv', 'virksomhed', 'drift']
        }
        
        for domain in relations_context.get('domains', []):
            if domain.lower() in domain_terms:
                for term in domain_terms[domain.lower()][:2]:
                    if term not in original_query.lower():
                        enrichment_terms.append(term)
        
        if enrichment_terms:
            enriched_query = f"{original_query} {' '.join(enrichment_terms[:5])}"
            logger.info(f"✅ Query enriched simply: '{original_query}' → '{enriched_query}'")
            return enriched_query
        else:
            return original_query
    
    def _search_legal_documents_only(self, query: str, limit: int) -> List[Dict[str, Any]]:
        """Search ONLY in LegalDocuments classes - the actual content source"""
        try:
            # Use search orchestrator to search in LegalDocuments
            results = self.search_orchestrator.search(
                query=query,
                limit=limit * 2,  # Get more to filter
                strategy="auto"
            )
            
            # Filter to ensure we ONLY get results from LegalDocuments classes
            legal_results = []
            for result in results:
                class_name = result.get('_additional', {}).get('className', '')
                
                # STRICT filtering - only LegalDocuments classes
                if any(legal_class in class_name for legal_class in [
                    'LegalDocument', 'LigningslovenCurrent', 'StatsskattelovenCurrent', 
                    'KildeskattelovenCurrent', 'Complete'
                ]):
                    # Ensure this is actual legal content, not graph content
                    text = result.get('text', '')
                    if text and len(text) > 50:  # Actual legal text should be substantial
                        result['source'] = 'legal_documents_only'
                        result['enrichment_source'] = 'graph_relations'
                        legal_results.append(result)
            
            logger.info(f"✅ Found {len(legal_results)} results from LegalDocuments ONLY (filtered from {len(results)} total)")
            return legal_results[:limit]
            
        except Exception as e:
            logger.error(f"❌ LegalDocuments search failed: {e}")
            return []
    
    def _extract_specific_paragraph(self, query: str) -> Optional[str]:
        """Extract specific paragraph reference from query"""
        patterns = [
            r'§\s*(\d+[A-Z]*)',  # § 33 A, § 15, etc.
            r'paragraf\s*(\d+[A-Z]*)',
            r'stk\.?\s*(\d+)',  # stk. 1, stk 2
        ]
        
        for pattern in patterns:
            match = re.search(pattern, query, re.IGNORECASE)
            if match:
                return match.group(1)
        
        return None 