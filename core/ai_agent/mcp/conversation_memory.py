"""
Conversation Memory Engine - Phase 1: Bidirectional Memory
Tracks conversation context, entities, and patterns for intelligent agent guidance
"""

import json
import uuid
import logging
from typing import Dict, List, Optional, Set, Tuple
from datetime import datetime, timedelta
from pathlib import Path
import re

from .mcp_data_models import (
    ConversationContext, EntityContext, UserIntent, 
    QueryComplexity, LegalDomainInfo
)

class ConversationMemoryEngine:
    """
    Advanced conversation memory engine that provides intelligent context
    for MCP agent guidance generation
    """
    
    def __init__(self, memory_dir: str = "memory/conversations", verbose: bool = False):
        self.memory_dir = Path(memory_dir)
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        self.verbose = verbose
        self.logger = logging.getLogger(__name__)
        
        # Active conversation contexts
        self.active_contexts: Dict[str, ConversationContext] = {}
        
        # Entity recognition patterns
        self.entity_patterns = self._load_entity_patterns()
        
        # Legal domain mappings
        self.legal_domains = self._load_legal_domain_mappings()
        
        # Conversation patterns for intent inference
        self.intent_patterns = self._load_intent_patterns()
        
    def _load_entity_patterns(self) -> Dict[str, List[str]]:
        """Load patterns for entity recognition in legal conversations"""
        return {
            "person": [
                r"\b([A-Z][a-z]+)\s+(?:er|har|arbejder|bor|flytter|køber|sælger)",
                r"(?:Hr\.|Fru|herr|fru)\s+([A-Z][a-z]+)",
                r"\b([A-Z][a-z]+)s?\s+(?:skattepligt|indkomst|bolig|ejendom)"
            ],
            "location": [
                r"\b(Danmark|Sverige|Norge|Finland|Tyskland|Østrig|Schweiz|Holland|Belgien)\b",
                r"\b(København|Århus|Odense|Aalborg|Stockholm|Oslo|Berlin|Wien)\b",
                r"i\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)",
                r"til\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)"
            ],
            "legal_concept": [
                r"\b(skattepligt|bopæl|hjemsted|ophold|tilknytning|lempelse)\b",
                r"\b(dobbeltbeskatning|grænsegænger|udlandslempelse|creditlempelse)\b",
                r"\b(fuld skattepligt|begrænset skattepligt|objektiv skattepligt)\b"
            ],
            "law_reference": [
                r"\b(§\s*\d+[A-Z]?)\b",
                r"\b(kildeskatteloven|ligningsloven|personskatteloven)\b",
                r"\b(KSL|LL|PSL|DBO)\b",
                r"\b(artikel\s+\d+)\b"
            ],
            "property": [
                r"\b(ejerlejlighed|ejerbolig|helårsbolig|sommerhus|ejendom)\b",
                r"\b(lejlighed|hus|villa|grund|bygning)\b"
            ],
            "financial": [
                r"\b(indkomst|løn|honorar|provision|pension|aktier|udbytte)\b",
                r"\b(fradrag|bundfradrag|personfradrag|standardfradrag)\b",
                r"\b(\d+(?:\.\d{3})*)\s*(?:kr|kroner|DKK)\b"
            ]
        }
    
    def _load_legal_domain_mappings(self) -> Dict[str, LegalDomainInfo]:
        """Load legal domain information for cross-domain analysis"""
        return {
            "tax_law": LegalDomainInfo(
                domain_name="tax_law",
                primary_laws=["Kildeskatteloven", "Ligningsloven", "Personskatteloven"],
                key_concepts=["skattepligt", "bopæl", "indkomst", "fradrag"],
                confidence=0.9
            ),
            "international_tax": LegalDomainInfo(
                domain_name="international_tax", 
                primary_laws=["Dobbeltbeskatningsoverenskomst", "EU-direktiver"],
                key_concepts=["udlandslempelse", "grænsegænger", "kildestat", "bopælsstat"],
                confidence=0.85
            ),
            "property_law": LegalDomainInfo(
                domain_name="property_law",
                primary_laws=["Ejendomsavancebeskatningsloven"],
                key_concepts=["ejerbolig", "helårsbolig", "ejendomsavance"],
                confidence=0.8
            )
        }
    
    def _load_intent_patterns(self) -> Dict[UserIntent, List[str]]:
        """Load patterns for user intent inference"""
        return {
            UserIntent.FACTUAL_LOOKUP: [
                r"^hvad\s+(?:er|betyder|siger)",
                r"^kan\s+du\s+(?:finde|fortælle)",
                r"definition\s+af"
            ],
            UserIntent.LEGAL_ANALYSIS: [
                r"(?:skal|må|kan)\s+(?:han|hun|jeg|vi|de)",
                r"hvornår\s+(?:indtræder|ophører|skal)",
                r"(?:gælder|anvendes)\s+.*?(?:regel|lov|bestemmelse)"
            ],
            UserIntent.COMPARISON_ANALYSIS: [
                r"(?:forskel|forskellen)\s+(?:mellem|på)",
                r"sammenlign.*?(?:med|og)",
                r"(?:kontra|versus|vs\.?)\s+"
            ],
            UserIntent.CROSS_BORDER_TAX: [
                r"(?:udland|international|grænse|DBO)",
                r"(?:Sverige|Norge|Tyskland|Østrig).*?(?:skat|beskatning)",
                r"(?:dobbeltbeskatning|lempelse|grænsegænger)"
            ],
            UserIntent.PROCEDURAL_GUIDANCE: [
                r"hvordan\s+(?:skal|gør|beregner)",
                r"(?:procedure|proces|fremgangsmåde)",
                r"(?:trin|skridt).*?(?:for|til)"
            ]
        }
    
    def get_or_create_context(self, session_id: str) -> ConversationContext:
        """Get existing or create new conversation context"""
        if session_id not in self.active_contexts:
            self.active_contexts[session_id] = ConversationContext(session_id=session_id)
            if self.verbose:
                self.logger.info(f"Created new conversation context for session {session_id}")
        
        return self.active_contexts[session_id]
    
    def update_context_with_query(self, session_id: str, query: str) -> ConversationContext:
        """Update conversation context with new query and extracted entities"""
        context = self.get_or_create_context(session_id)
        
        # Add query to history
        context.query_history.append(query)
        
        # Extract and update entities
        entities = self._extract_entities(query)
        for entity_name, entity_type in entities:
            context.add_entity(entity_name, entity_type, query)
        
        # Update legal domains
        detected_domains = self._detect_legal_domains(query)
        for domain in detected_domains:
            if domain not in context.legal_domains:
                context.legal_domains.append(domain)
        
        # Extract case facts
        case_facts = self._extract_case_facts(query, context)
        context.inferred_case_facts.extend(case_facts)
        
        if self.verbose:
            self.logger.info(f"Updated context for session {session_id}: "
                           f"{len(entities)} entities, {len(detected_domains)} domains")
        
        return context
    
    def _extract_entities(self, query: str) -> List[Tuple[str, str]]:
        """Extract entities from query using pattern matching"""
        entities = []
        query_lower = query.lower()
        
        for entity_type, patterns in self.entity_patterns.items():
            for pattern in patterns:
                matches = re.finditer(pattern, query, re.IGNORECASE)
                for match in matches:
                    entity_name = match.group(1) if match.groups() else match.group(0)
                    entities.append((entity_name.strip(), entity_type))
        
        return list(set(entities))  # Remove duplicates
    
    def _detect_legal_domains(self, query: str) -> List[str]:
        """Detect which legal domains are relevant to the query"""
        detected_domains = []
        query_lower = query.lower()
        
        for domain_name, domain_info in self.legal_domains.items():
            # Check if any key concepts are mentioned
            concept_matches = sum(1 for concept in domain_info.key_concepts 
                                if concept.lower() in query_lower)
            
            # Check if any primary laws are mentioned
            law_matches = sum(1 for law in domain_info.primary_laws
                            if law.lower() in query_lower)
            
            # Domain is relevant if we have matches
            if concept_matches > 0 or law_matches > 0:
                detected_domains.append(domain_name)
        
        return detected_domains
    
    def _extract_case_facts(self, query: str, context: ConversationContext) -> List[str]:
        """Extract factual statements that could be relevant for legal analysis"""
        facts = []
        
        # Look for factual statements about entities
        for entity_name, entity_info in context.entities.items():
            if entity_info.entity_type == "person" and entity_name.lower() in query.lower():
                # Extract facts about this person
                person_facts = self._extract_person_facts(query, entity_name)
                facts.extend(person_facts)
        
        return facts
    
    def _extract_person_facts(self, query: str, person_name: str) -> List[str]:
        """Extract facts about a specific person from the query"""
        facts = []
        query_lower = query.lower()
        person_lower = person_name.lower()
        
        # Fact patterns
        fact_patterns = [
            (rf"{person_lower}\s+(?:er|har|bliver)\s+([^.!?]+)", "status"),
            (rf"{person_lower}\s+(?:arbejder|bor|flytter|køber)\s+([^.!?]+)", "action"),
            (rf"{person_lower}s?\s+(ejerlejlighed|bolig|ejendom|indkomst)\s+([^.!?]+)", "property")
        ]
        
        for pattern, fact_type in fact_patterns:
            matches = re.finditer(pattern, query_lower)
            for match in matches:
                fact = f"{person_name} {match.group(1).strip()}"
                facts.append(fact)
        
        return facts
    
    def infer_user_intent(self, query: str, context: ConversationContext) -> UserIntent:
        """Infer user intent from query and conversation context"""
        query_lower = query.lower()
        
        # Check patterns for each intent type
        for intent, patterns in self.intent_patterns.items():
            for pattern in patterns:
                if re.search(pattern, query_lower):
                    return intent
        
        # Context-based inference
        if len(context.legal_domains) > 1:
            return UserIntent.COMPARISON_ANALYSIS
        
        if "international_tax" in context.legal_domains:
            return UserIntent.CROSS_BORDER_TAX
        
        # Default to legal analysis for legal queries
        return UserIntent.LEGAL_ANALYSIS
    
    def get_relevant_past_queries(self, current_query: str, context: ConversationContext, 
                                limit: int = 5) -> List[str]:
        """Get past queries that are relevant to the current query"""
        if not context.query_history:
            return []
        
        current_entities = set(entity[0] for entity in self._extract_entities(current_query))
        relevant_queries = []
        
        for past_query in reversed(context.query_history[-10:]):  # Look at last 10 queries
            past_entities = set(entity[0] for entity in self._extract_entities(past_query))
            
            # Calculate entity overlap
            overlap = len(current_entities.intersection(past_entities))
            if overlap > 0:
                relevant_queries.append(past_query)
                
                if len(relevant_queries) >= limit:
                    break
        
        return relevant_queries
    
    def suggest_follow_up_questions(self, query: str, context: ConversationContext) -> List[str]:
        """Generate intelligent follow-up questions based on context"""
        suggestions = []
        
        # Entity-based suggestions
        for entity_name, entity_info in context.entities.items():
            if entity_info.entity_type == "person":
                suggestions.extend([
                    f"Skal jeg analysere {entity_name}s skattemæssige situation yderligere?",
                    f"Vil du vide mere om {entity_name}s forpligtelser?"
                ])
            elif entity_info.entity_type == "location" and entity_name != "Danmark":
                suggestions.append(f"Skal jeg tjekke dobbeltbeskatningsoverenskomsten med {entity_name}?")
        
        # Domain-based suggestions
        if "international_tax" in context.legal_domains:
            suggestions.extend([
                "Skal jeg undersøge EU-direktiver der kan være relevante?",
                "Vil du vide om særlige regler for grænsegængere?"
            ])
        
        if "property_law" in context.legal_domains:
            suggestions.append("Skal jeg tjekke reglerne for ejendomsavancebeskatning?")
        
        return suggestions[:3]  # Return top 3 suggestions
    
    def calculate_context_confidence(self, context: ConversationContext) -> float:
        """Calculate confidence level based on available context"""
        confidence = 0.5  # Base confidence
        
        # More entities = higher confidence
        if len(context.entities) > 0:
            confidence += min(len(context.entities) * 0.1, 0.3)
        
        # More query history = higher confidence
        if len(context.query_history) > 1:
            confidence += min(len(context.query_history) * 0.05, 0.2)
        
        # Legal domain knowledge = higher confidence
        if len(context.legal_domains) > 0:
            confidence += min(len(context.legal_domains) * 0.1, 0.2)
        
        # Case facts = higher confidence
        if len(context.inferred_case_facts) > 0:
            confidence += min(len(context.inferred_case_facts) * 0.05, 0.15)
        
        return min(confidence, 1.0)
    
    def save_context(self, session_id: str) -> None:
        """Save conversation context to persistent storage"""
        if session_id not in self.active_contexts:
            return
        
        context = self.active_contexts[session_id]
        context_file = self.memory_dir / f"context_{session_id}.json"
        
        try:
            # Convert to serializable format
            context_data = {
                "session_id": context.session_id,
                "entities": {
                    name: {
                        "entity_name": entity.entity_name,
                        "entity_type": entity.entity_type,
                        "first_mentioned": entity.first_mentioned.isoformat(),
                        "last_mentioned": entity.last_mentioned.isoformat(),
                        "mention_count": entity.mention_count,
                        "related_queries": entity.related_queries,
                        "confidence": entity.confidence
                    }
                    for name, entity in context.entities.items()
                },
                "query_history": context.query_history,
                "legal_domains": context.legal_domains,
                "user_preferences": context.user_preferences,
                "inferred_case_facts": context.inferred_case_facts
            }
            
            with open(context_file, 'w', encoding='utf-8') as f:
                json.dump(context_data, f, indent=2, ensure_ascii=False)
                
            if self.verbose:
                self.logger.info(f"Saved context for session {session_id}")
                
        except Exception as e:
            self.logger.error(f"Error saving context for session {session_id}: {e}")
    
    def load_context(self, session_id: str) -> Optional[ConversationContext]:
        """Load conversation context from persistent storage"""
        context_file = self.memory_dir / f"context_{session_id}.json"
        
        if not context_file.exists():
            return None
        
        try:
            with open(context_file, 'r', encoding='utf-8') as f:
                context_data = json.load(f)
            
            # Reconstruct context
            context = ConversationContext(session_id=session_id)
            context.query_history = context_data.get("query_history", [])
            context.legal_domains = context_data.get("legal_domains", [])
            context.user_preferences = context_data.get("user_preferences", {})
            context.inferred_case_facts = context_data.get("inferred_case_facts", [])
            
            # Reconstruct entities
            for name, entity_data in context_data.get("entities", {}).items():
                context.entities[name] = EntityContext(
                    entity_name=entity_data["entity_name"],
                    entity_type=entity_data["entity_type"],
                    first_mentioned=datetime.fromisoformat(entity_data["first_mentioned"]),
                    last_mentioned=datetime.fromisoformat(entity_data["last_mentioned"]),
                    mention_count=entity_data["mention_count"],
                    related_queries=entity_data["related_queries"],
                    confidence=entity_data.get("confidence", 0.0)
                )
            
            self.active_contexts[session_id] = context
            
            if self.verbose:
                self.logger.info(f"Loaded context for session {session_id}")
            
            return context
            
        except Exception as e:
            self.logger.error(f"Error loading context for session {session_id}: {e}")
            return None 