"""
JAILA AI-Agent - Legal Entity Recognizer
Advanced entity recognition for legal documents using NLP and pattern matching
"""

import re
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from enum import Enum

class EntityType(Enum):
    """Types of legal entities that can be recognized"""
    PERSON = "person"
    ORGANIZATION = "organization"
    LOCATION = "location"
    DATE = "date"
    MONEY = "money"
    LAW = "law"
    COURT = "court"
    CASE_NUMBER = "case_number"
    CONTRACT_TYPE = "contract_type"
    LEGAL_ACTION = "legal_action"
    LEGAL_CONCEPT = "legal_concept"

@dataclass
class Entity:
    """Represents a recognized legal entity"""
    text: str
    entity_type: EntityType
    start_pos: int
    end_pos: int
    confidence: float
    context: str
    metadata: Dict[str, Any] = None

class LegalEntityRecognizer:
    """
    Recognizes legal entities in Danish legal documents
    Combines rule-based patterns with contextual analysis
    """
    
    def __init__(self):
        self.setup_patterns()
        self.setup_legal_vocabularies()
    
    def setup_patterns(self):
        """Setup regex patterns for entity recognition"""
        
        # Person patterns (Danish names)
        self.person_patterns = [
            r'\b([A-ZÆØÅ][a-zæøå]+(?:\s+[A-ZÆØÅ][a-zæøå]*)*(?:\s+[A-ZÆØÅ][a-zæøå]+))\b',
            r'\b(sagsøger|sagsøgte|klageren|indklagede|appellanten|indstævnte)\s+([A-ZÆØÅ][a-zæøå\s]+)',
        ]
        
        # Organization patterns
        self.org_patterns = [
            r'\b([A-ZÆØÅ][A-ZÆØÅ\s&\-\.]+(?:A/S|ApS|I/S|K/S|AS|APS|IS|KS))\b',
            r'\b([A-ZÆØÅ][A-ZÆØÅ\s&\-\.]*(?:Kommune|Region|Ministerium|Styrelse|Direktorat))\b',
            r'\b([A-ZÆØÅ][A-ZÆØÅ\s&\-\.]*(?:Bank|Forsikring|Pension|Fond))\b',
        ]
        
        # Court patterns
        self.court_patterns = [
            r'\b(Højesteret|Landsretten|Byretten|Sø- og Handelsretten)\b',
            r'\b(Vestre Landsret|Østre Landsret|Retten i [A-ZÆØÅ][a-zæøå]+)\b',
            r'\b([A-ZÆØÅ][a-zæøå\s]+(?:ret|Ret))\b',
        ]
        
        # Case number patterns
        self.case_patterns = [
            r'\b(U\.\d{4}\.\d+[A-Z]*)\b',           # U.2024.1234H
            r'\b(BS\s*\d+-\d+)\b',                   # BS 1-234
            r'\b(T\s*\d+-\d+)\b',                    # T 1-234
            r'\b(V\s*\d+-\d+)\b',                    # V 1-234
            r'\b(Ø\s*\d+-\d+)\b',                    # Ø 1-234
            r'\b(sag\s*nr\.?\s*\d+[-/]\d+)\b',       # sag nr. 123-45
        ]
        
        # Legal concept patterns
        self.legal_concept_patterns = [
            r'\b(erstatning|skadeserstatning|godtgørelse|kompensation)\b',
            r'\b(misligholdelse|kontraktbrud|mangler|forsinkelse)\b',
            r'\b(aftale|kontrakt|overenskomst|vedtagelse|accept)\b',
            r'\b(forpligtelse|ansvar|hæftelse|kaution)\b',
            r'\b(frist|deadline|opsigelse|ophør)\b',
            r'\b(retsvirkning|tilsidesættelse|ugyldig|bindende)\b',
        ]
        
        # Money patterns (more comprehensive)
        self.money_patterns = [
            r'\b(\d{1,3}(?:\.\d{3})*(?:,\d{2})?)\s*(?:kr\.?|kroner|DKK)\b',
            r'\bDKK\s*(\d{1,3}(?:\.\d{3})*(?:,\d{2})?)\b',
            r'\b(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)\s*(?:kr\.?|dollars?|USD|EUR|euro)\b',
        ]
        
        # Date patterns (comprehensive Danish)
        self.date_patterns = [
            r'\b(\d{1,2})\.\s*(\w+)\s*(\d{4})\b',
            r'\b(\d{1,2})[\./-](\d{1,2})[\./-](\d{4})\b',
            r'\b(\w+)\s*(\d{4})\b',
        ]
    
    def setup_legal_vocabularies(self):
        """Setup vocabularies for legal domain recognition"""
        
        # Legal action terms
        self.legal_actions = {
            'sagsanlæg', 'stævning', 'påstand', 'krav', 'søgsmål',
            'anke', 'kære', 'appel', 'indsigelse', 'indsigelse',
            'opsigelse', 'ophævelse', 'tilsidesættelse', 'annullation',
            'betalingspåkrav', 'udlæg', 'arrest', 'fogedforbud'
        }
        
        # Contract types
        self.contract_types = {
            'købeaftale', 'salgsaftale', 'lejeaftale', 'lejekontrakt',
            'ansættelseskontrakt', 'tjenesteaftale', 'entreprisekontrakt',
            'leveringsaftale', 'distributionsaftale', 'agenturaftale',
            'licensaftale', 'franchiseaftale', 'partnerskabsaftale'
        }
        
        # Legal concepts
        self.legal_concepts = {
            'culpa', 'kausalitet', 'adequat kausalitet', 'force majeure',
            'værneting', 'voldgift', 'forældelse', 'præklusion',
            'god tro', 'rimelig grund', 'væsentlig misligholdelse',
            'aftalefrihed', 'naturalopfyldelse', 'surrogatopfyldelse'
        }
        
        # Danish courts
        self.courts = {
            'Højesteret', 'Vestre Landsret', 'Østre Landsret',
            'Sø- og Handelsretten', 'Retten i København', 'Retten i Århus',
            'Retten i Odense', 'Retten i Aalborg', 'Retten i Roskilde'
        }
        
        # Danish months
        self.danish_months = {
            'januar', 'februar', 'marts', 'april', 'maj', 'juni',
            'juli', 'august', 'september', 'oktober', 'november', 'december'
        }
    
    def recognize_entities(self, text: str) -> List[Entity]:
        """
        Recognize all entities in the given text
        
        Args:
            text: Input text to analyze
            
        Returns:
            List of recognized entities
        """
        entities = []
        
        # Recognize different entity types
        entities.extend(self._recognize_persons(text))
        entities.extend(self._recognize_organizations(text))
        entities.extend(self._recognize_courts(text))
        entities.extend(self._recognize_case_numbers(text))
        entities.extend(self._recognize_money(text))
        entities.extend(self._recognize_dates(text))
        entities.extend(self._recognize_legal_concepts(text))
        entities.extend(self._recognize_contract_types(text))
        entities.extend(self._recognize_legal_actions(text))
        
        # Sort by position and confidence
        entities.sort(key=lambda x: (x.start_pos, -x.confidence))
        
        # Remove overlapping entities (keep highest confidence)
        entities = self._remove_overlaps(entities)
        
        return entities
    
    def _recognize_persons(self, text: str) -> List[Entity]:
        """Recognize person names"""
        entities = []
        
        for pattern in self.person_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                # Extract person name from groups
                if match.groups():
                    name = match.group(2) if len(match.groups()) > 1 else match.group(1)
                else:
                    name = match.group(0)
                
                # Filter out common false positives
                if self._is_likely_person_name(name):
                    context = self._get_context(text, match.start(), match.end())
                    
                    entities.append(Entity(
                        text=name.strip(),
                        entity_type=EntityType.PERSON,
                        start_pos=match.start(),
                        end_pos=match.end(),
                        confidence=0.85,
                        context=context,
                        metadata={'pattern': pattern}
                    ))
        
        return entities
    
    def _recognize_organizations(self, text: str) -> List[Entity]:
        """Recognize organization names"""
        entities = []
        
        for pattern in self.org_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                org_name = match.group(1) if match.groups() else match.group(0)
                context = self._get_context(text, match.start(), match.end())
                
                entities.append(Entity(
                    text=org_name.strip(),
                    entity_type=EntityType.ORGANIZATION,
                    start_pos=match.start(),
                    end_pos=match.end(),
                    confidence=0.90,
                    context=context,
                    metadata={'pattern': pattern}
                ))
        
        return entities
    
    def _recognize_courts(self, text: str) -> List[Entity]:
        """Recognize court names"""
        entities = []
        
        for pattern in self.court_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                court_name = match.group(1) if match.groups() else match.group(0)
                context = self._get_context(text, match.start(), match.end())
                
                entities.append(Entity(
                    text=court_name.strip(),
                    entity_type=EntityType.COURT,
                    start_pos=match.start(),
                    end_pos=match.end(),
                    confidence=0.95,
                    context=context,
                    metadata={'pattern': pattern}
                ))
        
        return entities
    
    def _recognize_case_numbers(self, text: str) -> List[Entity]:
        """Recognize legal case numbers"""
        entities = []
        
        for pattern in self.case_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                case_num = match.group(1) if match.groups() else match.group(0)
                context = self._get_context(text, match.start(), match.end())
                
                entities.append(Entity(
                    text=case_num.strip(),
                    entity_type=EntityType.CASE_NUMBER,
                    start_pos=match.start(),
                    end_pos=match.end(),
                    confidence=0.95,
                    context=context,
                    metadata={'pattern': pattern}
                ))
        
        return entities
    
    def _recognize_money(self, text: str) -> List[Entity]:
        """Recognize monetary amounts"""
        entities = []
        
        for pattern in self.money_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                context = self._get_context(text, match.start(), match.end())
                
                entities.append(Entity(
                    text=match.group(0).strip(),
                    entity_type=EntityType.MONEY,
                    start_pos=match.start(),
                    end_pos=match.end(),
                    confidence=0.95,
                    context=context,
                    metadata={'pattern': pattern}
                ))
        
        return entities
    
    def _recognize_dates(self, text: str) -> List[Entity]:
        """Recognize dates"""
        entities = []
        
        for pattern in self.date_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                context = self._get_context(text, match.start(), match.end())
                
                entities.append(Entity(
                    text=match.group(0).strip(),
                    entity_type=EntityType.DATE,
                    start_pos=match.start(),
                    end_pos=match.end(),
                    confidence=0.90,
                    context=context,
                    metadata={'pattern': pattern}
                ))
        
        return entities
    
    def _recognize_legal_concepts(self, text: str) -> List[Entity]:
        """Recognize legal concepts"""
        entities = []
        
        for concept in self.legal_concepts:
            pattern = r'\b' + re.escape(concept) + r'\b'
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                context = self._get_context(text, match.start(), match.end())
                
                entities.append(Entity(
                    text=match.group(0).strip(),
                    entity_type=EntityType.LEGAL_CONCEPT,
                    start_pos=match.start(),
                    end_pos=match.end(),
                    confidence=0.88,
                    context=context,
                    metadata={'concept_type': 'legal_concept'}
                ))
        
        return entities
    
    def _recognize_contract_types(self, text: str) -> List[Entity]:
        """Recognize contract types"""
        entities = []
        
        for contract_type in self.contract_types:
            pattern = r'\b' + re.escape(contract_type) + r'\b'
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                context = self._get_context(text, match.start(), match.end())
                
                entities.append(Entity(
                    text=match.group(0).strip(),
                    entity_type=EntityType.CONTRACT_TYPE,
                    start_pos=match.start(),
                    end_pos=match.end(),
                    confidence=0.92,
                    context=context,
                    metadata={'contract_category': 'contract_type'}
                ))
        
        return entities
    
    def _recognize_legal_actions(self, text: str) -> List[Entity]:
        """Recognize legal actions"""
        entities = []
        
        for action in self.legal_actions:
            pattern = r'\b' + re.escape(action) + r'\b'
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                context = self._get_context(text, match.start(), match.end())
                
                entities.append(Entity(
                    text=match.group(0).strip(),
                    entity_type=EntityType.LEGAL_ACTION,
                    start_pos=match.start(),
                    end_pos=match.end(),
                    confidence=0.85,
                    context=context,
                    metadata={'action_type': 'legal_action'}
                ))
        
        return entities
    
    def _is_likely_person_name(self, name: str) -> bool:
        """Check if text is likely a person name"""
        # Filter out common false positives
        false_positives = {
            'sagsøger', 'sagsøgte', 'klageren', 'indklagede',
            'appellanten', 'indstævnte', 'part', 'parten'
        }
        
        name_lower = name.lower().strip()
        
        # Too short or in false positives
        if len(name_lower) < 3 or name_lower in false_positives:
            return False
        
        # Should have at least one capital letter
        if not any(c.isupper() for c in name):
            return False
        
        # Should not be all capitals (likely organization)
        if name.isupper():
            return False
        
        return True
    
    def _get_context(self, text: str, start: int, end: int, window: int = 50) -> str:
        """Get context around an entity"""
        context_start = max(0, start - window)
        context_end = min(len(text), end + window)
        return text[context_start:context_end].strip()
    
    def _remove_overlaps(self, entities: List[Entity]) -> List[Entity]:
        """Remove overlapping entities, keeping highest confidence"""
        if not entities:
            return entities
        
        # Sort by start position
        entities.sort(key=lambda x: x.start_pos)
        
        result = []
        for entity in entities:
            # Check if this entity overlaps with any in result
            overlaps = False
            for existing in result:
                if (entity.start_pos < existing.end_pos and 
                    entity.end_pos > existing.start_pos):
                    # Keep the one with higher confidence
                    if entity.confidence > existing.confidence:
                        result.remove(existing)
                    else:
                        overlaps = True
                    break
            
            if not overlaps:
                result.append(entity)
        
        return result
    
    def generate_entity_summary(self, entities: List[Entity]) -> Dict[str, Any]:
        """Generate summary of recognized entities"""
        summary = {
            'total_entities': len(entities),
            'by_type': {},
            'high_confidence_entities': [],
            'entity_relationships': []
        }
        
        # Group by type
        for entity in entities:
            entity_type = entity.entity_type.value
            if entity_type not in summary['by_type']:
                summary['by_type'][entity_type] = []
            summary['by_type'][entity_type].append({
                'text': entity.text,
                'confidence': entity.confidence,
                'context': entity.context[:100] + '...' if len(entity.context) > 100 else entity.context
            })
        
        # High confidence entities
        summary['high_confidence_entities'] = [
            {
                'text': entity.text,
                'type': entity.entity_type.value,
                'confidence': entity.confidence
            }
            for entity in entities if entity.confidence > 0.9
        ]
        
        return summary

if __name__ == "__main__":
    # Test the entity recognizer
    recognizer = LegalEntityRecognizer()
    
    test_text = """
    Vestre Landsret har den 15. marts 2024 afsagt dom i sag V-1234-23 mellem
    sagsøgeren John Hansen og sagsøgte ABC A/S. Sagen angik en købeaftale
    indgået den 1. januar 2024 om levering af varer til en værdi af 500.000 kr.
    Sagsøgeren påstod skadeserstatning på 100.000 kr. for forsinkelse.
    Jf. købelovens § 45 skulle leveringen ske senest den 15. februar 2024.
    """
    
    print("🧪 TESTING LEGAL ENTITY RECOGNIZER")
    print("=" * 60)
    
    entities = recognizer.recognize_entities(test_text)
    
    print(f"📊 Recognized {len(entities)} entities:")
    for i, entity in enumerate(entities, 1):
        print(f"{i}. {entity.entity_type.value.upper()}: '{entity.text}'")
        print(f"   Confidence: {entity.confidence:.2f}")
        print(f"   Position: {entity.start_pos}-{entity.end_pos}")
        print(f"   Context: ...{entity.context[:80]}...")
        print()
    
    summary = recognizer.generate_entity_summary(entities)
    print("📋 ENTITY SUMMARY:")
    for entity_type, entity_list in summary['by_type'].items():
        print(f"{entity_type.upper()}: {len(entity_list)} entities")
        for entity in entity_list[:3]:  # Show first 3
            print(f"  - {entity['text']} (conf: {entity['confidence']:.2f})")
        print()