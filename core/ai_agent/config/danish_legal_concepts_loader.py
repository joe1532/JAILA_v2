"""
Danish Legal Concepts Loader with Hybrid Learning Integration
Combines static concepts with supervised learning workflow
"""

import yaml
import json
import logging
import os
from typing import Dict, List, Optional, Set, Tuple
from datetime import datetime
from dataclasses import dataclass, asdict

@dataclass
class NewTermDetection:
    """Represents a newly detected term that might be added to concepts"""
    term: str
    context: str
    suggested_concept: str
    confidence: float
    usage_count: int
    first_detected: str
    last_used: str

@dataclass
class LegalConcept:
    """Represents a legal concept with its synonyms and metadata"""
    primary_terms: List[str]
    synonyms: List[str]
    related_concepts: List[str]
    legal_sources: List[str]
    confidence_weight: float
    usage_count: int
    last_used: Optional[str]
    
    def all_terms(self) -> List[str]:
        """Get all terms including primary and synonyms"""
        return self.primary_terms + self.synonyms

class DanishLegalConceptsLoader:
    """
    Manages Danish legal concepts with hybrid learning capabilities
    """
    
    def __init__(self, 
                 concepts_file: str = "config/danish_legal_concepts.yaml",
                 enable_learning: bool = True):
        self.concepts_file = concepts_file
        self.enable_learning = enable_learning
        self.logger = logging.getLogger(__name__)
        
        # Learning configuration
        self.learning_config = {
            "enable_auto_expansion": True,
            "confidence_threshold_for_detection": 0.65,
            "minimum_usage_count": 2,
            "auto_approval_threshold": 0.90,
            "daily_detection_limit": 10
        }
        
        # Concept storage
        self.concepts: Dict[str, LegalConcept] = {}
        self.detected_terms: Dict[str, NewTermDetection] = {}
        
        # Load existing concepts
        self.load_concepts()
        
        # Initialize approval system if learning is enabled
        if self.enable_learning:
            self._init_approval_system()
    
    def _init_approval_system(self):
        """Initialize the approval system integration"""
        try:
            from core.ai_agent.config.legal_concepts_approval_system import LegalConceptsApprovalSystem
            self.approval_system = LegalConceptsApprovalSystem()
            self.logger.info("Approval system initialized")
        except ImportError:
            self.logger.warning("Approval system not available - learning disabled")
            self.enable_learning = False
    
    def load_concepts(self) -> None:
        """Load legal concepts from YAML file"""
        try:
            if not os.path.exists(self.concepts_file):
                self._create_default_concepts_file()
            
            with open(self.concepts_file, 'r', encoding='utf-8') as file:
                data = yaml.safe_load(file)
            
            if not data:
                self._load_fallback_concepts()
                return
                
            # Load learning configuration
            if 'learning_config' in data:
                self.learning_config.update(data['learning_config'])
            
            # Load concepts
            concepts_data = data.get('concepts', {})
            for concept_name, concept_data in concepts_data.items():
                self.concepts[concept_name] = LegalConcept(**concept_data)
            
            self.logger.info(f"Loaded {len(self.concepts)} legal concepts")
            
        except Exception as e:
            self.logger.error(f"Error loading concepts: {e}")
            self._load_fallback_concepts()
    
    def _create_default_concepts_file(self) -> None:
        """Create default concepts file with basic Danish legal concepts"""
        os.makedirs(os.path.dirname(self.concepts_file), exist_ok=True)
        
        default_concepts = {
            'metadata': {
                'version': '1.0.0',
                'created': datetime.now().isoformat(),
                'description': 'Danish legal concepts for AI-Agent system'
            },
            'learning_config': self.learning_config,
            'concepts': {
                'skattepligt': {
                    'primary_terms': ['skattepligt', 'skattesubjekt', 'skatteyderen'],
                    'synonyms': ['fuldt skattepligtig', 'begrænset skattepligtig', 'skatteansvarlig'],
                    'related_concepts': ['bopael', 'tilknytning', 'skattedomicil'],
                    'legal_sources': ['KSL paragraph1', 'KSL paragraph2', 'JURV C.F.2.1'],
                    'confidence_weight': 0.95,
                    'usage_count': 0,
                    'last_used': None
                },
                'bopael': {
                    'primary_terms': ['bopael', 'hjemsted', 'bolig'],
                    'synonyms': ['ophold', 'tilknytning', 'hjemting', 'domicil'],
                    'related_concepts': ['skattepligt', 'tilknytning'],
                    'legal_sources': ['KSL paragraph1', 'KSL paragraph7', 'JURV C.F.2.2'],
                    'confidence_weight': 0.90,
                    'usage_count': 0,
                    'last_used': None
                },
                'indkomst': {
                    'primary_terms': ['indkomst', 'indtaegt', 'erhverv'],
                    'synonyms': ['loen', 'honorar', 'provision', 'udbytte', 'renter'],
                    'related_concepts': ['skattepligt', 'fradrag'],
                    'legal_sources': ['PSL paragraph4', 'LL paragraph7', 'JURV C.A.2.1'],
                    'confidence_weight': 0.85,
                    'usage_count': 0,
                    'last_used': None
                }
            }
        }
        
        with open(self.concepts_file, 'w', encoding='utf-8') as file:
            yaml.dump(default_concepts, file, default_flow_style=False, allow_unicode=True)
        
        self.logger.info("Created default concepts file")
    
    def _load_fallback_concepts(self) -> None:
        """Load hardcoded fallback concepts if file loading fails"""
        self.concepts = {
            'skattepligt': LegalConcept(
                primary_terms=['skattepligt', 'skattesubjekt'],
                synonyms=['fuldt skattepligtig', 'begraenset skattepligtig'],
                related_concepts=['bopael', 'tilknytning'],
                legal_sources=['KSL paragraph1', 'KSL paragraph2'],
                confidence_weight=0.95,
                usage_count=0,
                last_used=None
            ),
            'bopael': LegalConcept(
                primary_terms=['bopael', 'hjemsted'],
                synonyms=['ophold', 'tilknytning'],
                related_concepts=['skattepligt'],
                legal_sources=['KSL paragraph1', 'KSL paragraph7'],
                confidence_weight=0.90,
                usage_count=0,
                last_used=None
            ),
            'indkomst': LegalConcept(
                primary_terms=['indkomst', 'indtaegt'],
                synonyms=['loen', 'honorar', 'provision'],
                related_concepts=['skattepligt', 'fradrag'],
                legal_sources=['PSL paragraph4', 'LL paragraph7'],
                confidence_weight=0.85,
                usage_count=0,
                last_used=None
            )
        }
        
        self.logger.warning("Using fallback concepts")
    
    def get_concept_for_term(self, term: str, context: str = "") -> Optional[str]:
        """Get the concept category for a given term"""
        term_lower = term.lower()
        
        for concept_name, concept in self.concepts.items():
            if term_lower in [t.lower() for t in concept.all_terms()]:
                # Update usage statistics
                concept.usage_count += 1
                concept.last_used = datetime.now().isoformat()
                return concept_name
        
        # If learning is enabled, detect new term
        if self.enable_learning:
            self._detect_new_term(term, context)
        
        return None
    
    def _detect_new_term(self, term: str, context: str = "") -> None:
        """Detect and potentially submit a new term for approval"""
        
        # Check if we've already detected this term
        if term in self.detected_terms:
            detection = self.detected_terms[term]
            detection.usage_count += 1
            detection.last_used = datetime.now().isoformat()
            
            # Check if it meets criteria for submission
            if (detection.usage_count >= self.learning_config["minimum_usage_count"] and
                detection.confidence >= self.learning_config["confidence_threshold_for_detection"]):
                
                self._submit_for_approval(detection)
                
        else:
            # New term detection
            suggested_concept = self._suggest_concept_for_term(term, context)
            confidence = self._calculate_term_confidence(term, context, suggested_concept)
            
            if confidence >= self.learning_config["confidence_threshold_for_detection"]:
                detection = NewTermDetection(
                    term=term,
                    context=context,
                    suggested_concept=suggested_concept,
                    confidence=confidence,
                    usage_count=1,
                    first_detected=datetime.now().isoformat(),
                    last_used=datetime.now().isoformat()
                )
                
                self.detected_terms[term] = detection
                self.logger.info(f"Detected new term: {term} -> {suggested_concept} (confidence: {confidence:.2f})")
    
    def _suggest_concept_for_term(self, term: str, context: str) -> str:
        """Suggest which concept category a term belongs to"""
        
        # Simple keyword-based suggestion
        term_lower = term.lower()
        context_lower = context.lower()
        
        # Check for skattepligt indicators
        if any(keyword in term_lower + context_lower for keyword in 
               ['skat', 'pligt', 'subjekt', 'ansvar', 'skattepligtig']):
            return 'skattepligt'
        
        # Check for bopael indicators
        if any(keyword in term_lower + context_lower for keyword in 
               ['bopael', 'hjemsted', 'bolig', 'ophold', 'tilknytning']):
            return 'bopael'
        
        # Check for indkomst indicators
        if any(keyword in term_lower + context_lower for keyword in 
               ['indkomst', 'indtaegt', 'loen', 'honorar', 'provision']):
            return 'indkomst'
        
        # Default to most general concept
        return 'indkomst'
    
    def _calculate_term_confidence(self, term: str, context: str, suggested_concept: str) -> float:
        """Calculate confidence score for term categorization"""
        
        confidence = 0.5  # Base confidence
        
        # Increase confidence based on context relevance
        if context and len(context) > 20:
            confidence += 0.1
        
        # Increase confidence for legal-sounding terms
        if any(legal_indicator in term.lower() for legal_indicator in 
               ['skat', 'pligt', 'bopael', 'indkomst', 'lov', 'regel']):
            confidence += 0.2
        
        # Increase confidence for known patterns
        if suggested_concept in self.concepts:
            concept = self.concepts[suggested_concept]
            for existing_term in concept.all_terms():
                if self._terms_similar(term, existing_term):
                    confidence += 0.15
                    break
        
        return min(confidence, 1.0)
    
    def _terms_similar(self, term1: str, term2: str) -> bool:
        """Check if two terms are similar"""
        # Simple similarity check
        term1_lower = term1.lower()
        term2_lower = term2.lower()
        
        # Check for common roots or substrings
        if len(term1_lower) > 4 and len(term2_lower) > 4:
            if term1_lower[:4] == term2_lower[:4] or term1_lower[-4:] == term2_lower[-4:]:
                return True
        
        return False
    
    def _submit_for_approval(self, detection: NewTermDetection) -> None:
        """Submit a detected term for approval"""
        
        if not self.enable_learning or not hasattr(self, 'approval_system'):
            return
        
        # Check daily limits
        today = datetime.now().strftime('%Y-%m-%d')
        daily_submissions = len([d for d in self.detected_terms.values() 
                               if d.first_detected.startswith(today)])
        
        if daily_submissions >= self.learning_config["daily_detection_limit"]:
            self.logger.warning("Daily detection limit reached")
            return
        
        # Submit for approval
        try:
            term_id = self.approval_system.submit_for_approval(
                term=detection.term,
                context=detection.context,
                suggested_concept=detection.suggested_concept,
                confidence=detection.confidence,
                usage_count=detection.usage_count
            )
            
            self.logger.info(f"Submitted term '{detection.term}' for approval with ID {term_id}")
            
            # Remove from detected terms to avoid resubmission
            del self.detected_terms[detection.term]
            
        except Exception as e:
            self.logger.error(f"Failed to submit term for approval: {e}")
    
    def add_synonym(self, concept_name: str, synonym: str) -> bool:
        """Add a synonym to an existing concept (used by approval system)"""
        
        if concept_name not in self.concepts:
            self.logger.error(f"Concept '{concept_name}' not found")
            return False
        
        concept = self.concepts[concept_name]
        
        # Check if synonym already exists
        if synonym.lower() in [t.lower() for t in concept.all_terms()]:
            self.logger.warning(f"Synonym '{synonym}' already exists in concept '{concept_name}'")
            return True
        
        # Add synonym
        concept.synonyms.append(synonym)
        self.logger.info(f"Added synonym '{synonym}' to concept '{concept_name}'")
        
        return True
    
    def save_concepts(self) -> None:
        """Save concepts to file"""
        try:
            os.makedirs(os.path.dirname(self.concepts_file), exist_ok=True)
            
            data = {
                'metadata': {
                    'version': '1.0.0',
                    'last_updated': datetime.now().isoformat(),
                    'total_concepts': len(self.concepts)
                },
                'learning_config': self.learning_config,
                'concepts': {
                    name: asdict(concept) for name, concept in self.concepts.items()
                }
            }
            
            with open(self.concepts_file, 'w', encoding='utf-8') as file:
                yaml.dump(data, file, default_flow_style=False, allow_unicode=True)
            
            self.logger.info(f"Saved {len(self.concepts)} concepts to file")
            
        except Exception as e:
            self.logger.error(f"Error saving concepts: {e}")
    
    def get_statistics(self) -> Dict:
        """Get usage statistics for concepts"""
        stats = {
            'total_concepts': len(self.concepts),
            'total_terms': sum(len(concept.all_terms()) for concept in self.concepts.values()),
            'usage_statistics': {
                name: {
                    'usage_count': concept.usage_count,
                    'last_used': concept.last_used,
                    'total_terms': len(concept.all_terms())
                }
                for name, concept in self.concepts.items()
            },
            'learning_enabled': self.enable_learning,
            'detected_terms': len(self.detected_terms) if self.enable_learning else 0
        }
        
        return stats

# Global instance for easy access
_concepts_loader = None

def get_concepts_loader() -> DanishLegalConceptsLoader:
    """Get global concepts loader instance"""
    global _concepts_loader
    if _concepts_loader is None:
        _concepts_loader = DanishLegalConceptsLoader()
    return _concepts_loader 