"""
JAILA AI-Agent - Legal Fact Extractor
Extracts structured legal facts from document text using pattern matching and NLP
"""

import re
import json
from datetime import datetime
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict
from enum import Enum

class FactType(Enum):
    """Types of legal facts that can be extracted"""
    DATE = "date"
    PARTY = "party"
    AMOUNT = "amount"
    CONTRACT = "contract"
    DEADLINE = "deadline"
    LAW_REFERENCE = "law_reference"
    ACTION = "action"
    OBLIGATION = "obligation"
    RIGHT = "right"
    ADDRESS = "address"
    COMPANY = "company"
    PERSON = "person"

@dataclass
class ExtractedFact:
    """Represents a single extracted legal fact"""
    fact_type: FactType
    value: str
    context: str
    confidence: float
    source_text: str
    metadata: Dict[str, Any] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization"""
        result = asdict(self)
        result['fact_type'] = self.fact_type.value
        return result

class LegalFactExtractor:
    """
    Extracts structured legal facts from document text
    Uses pattern matching and contextual analysis
    """
    
    def __init__(self):
        self.setup_patterns()
    
    def setup_patterns(self):
        """Setup regex patterns for fact extraction"""
        
        # Date patterns (various Danish formats)
        self.date_patterns = [
            r'\b(\d{1,2})[\./-](\d{1,2})[\./-](\d{4})\b',  # DD.MM.YYYY
            r'\b(\d{1,2})\.\s*(\w+)\s*(\d{4})\b',          # DD. month YYYY
            r'\b(\d{4})[\./-](\d{1,2})[\./-](\d{1,2})\b',  # YYYY-MM-DD
            r'\b(\d{1,2})\s*(\w+)\s*(\d{4})\b',            # DD month YYYY
        ]
        
        # Amount patterns (Danish currency)
        self.amount_patterns = [
            r'\b(\d{1,3}(?:\.\d{3})*(?:,\d{2})?)\s*kr\.?\b',           # 1.000,00 kr
            r'\b(\d{1,3}(?:\.\d{3})*)\s*kroner\b',                     # 1.000 kroner
            r'\bDKK\s*(\d{1,3}(?:\.\d{3})*(?:,\d{2})?)\b',            # DKK 1.000,00
            r'\b(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)\s*kr\.?\b',           # 1,000.00 kr (US format)
        ]
        
        # Law reference patterns
        self.law_patterns = [
            r'§\s*(\d+[a-z]?)\s*(?:stk\.?\s*(\d+))?\s*(?:i\s+)?([a-zA-ZæøåÆØÅ\s]+loven?)',
            r'([a-zA-ZæøåÆØÅ\s]+loven?)\s*§\s*(\d+[a-z]?)\s*(?:stk\.?\s*(\d+))?',
            r'lovbekendtgørelse\s*nr\.?\s*(\d+)\s*af\s*(\d{1,2})[\./-](\d{1,2})[\./-](\d{4})',
            r'jf\.?\s*([a-zA-ZæøåÆØÅ\s]+loven?)\s*§\s*(\d+[a-z]?)',  # "jf. købelovens § 45"
            r'§\s*(\d+[a-z]?)',  # Simple § references
        ]
        
        # Party identification patterns
        self.party_patterns = [
            r'\b([A-ZÆØÅ][a-zæøå]+\s+[A-ZÆØÅ][a-zæøå]+)\b',  # Person names
            r'\b([A-ZÆØÅ][A-ZÆØÅ\s&]+(?:A/S|ApS|I/S|K/S))\b',  # Company names
            r'\b(sagsøger|sagsøgte|klageren|indklagede|køber|sælger|kreditor|debitor)\b',
        ]
        
        # Contract type patterns
        self.contract_patterns = [
            r'\b(købeaftale|lejeaftale|ansættelseskontrakt|leveringsaftale|serviceaftale)\b',
            r'\b(kontrakt|aftale|overenskomst|vedtagelse)\s+(?:om|vedrørende|angående)\s+([^.]+)',
        ]
        
        # Action patterns
        self.action_patterns = [
            r'\b(underskrev|indgik|opsagde|leverede|betalte|modtog|fremsatte krav)\b',
            r'\b(misligholdelse|forsinkelse|mangler|aflevering|betaling)\b',
        ]
        
        # Danish months for date parsing
        self.danish_months = {
            'januar': 1, 'februar': 2, 'marts': 3, 'april': 4,
            'maj': 5, 'juni': 6, 'juli': 7, 'august': 8,
            'september': 9, 'oktober': 10, 'november': 11, 'december': 12,
            'jan': 1, 'feb': 2, 'mar': 3, 'apr': 4,
            'jun': 6, 'jul': 7, 'aug': 8, 'sep': 9, 'okt': 10, 'nov': 11, 'dec': 12
        }
    
    def extract_facts(self, text: str) -> List[ExtractedFact]:
        """
        Extract all legal facts from text
        
        Args:
            text: Document text to analyze
            
        Returns:
            List of extracted facts with metadata
        """
        facts = []
        
        # Extract different types of facts
        facts.extend(self._extract_dates(text))
        facts.extend(self._extract_amounts(text))
        facts.extend(self._extract_law_references(text))
        facts.extend(self._extract_parties(text))
        facts.extend(self._extract_contracts(text))
        facts.extend(self._extract_actions(text))
        
        # Sort by confidence score
        facts.sort(key=lambda x: x.confidence, reverse=True)
        
        return facts
    
    def _extract_dates(self, text: str) -> List[ExtractedFact]:
        """Extract dates from text"""
        facts = []
        
        for pattern in self.date_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                context = self._get_context(text, match.start(), match.end())
                
                # Determine if it's a deadline based on context
                fact_type = FactType.DEADLINE if any(word in context.lower() for word in 
                    ['frist', 'deadline', 'skal', 'senest', 'inden', 'før']) else FactType.DATE
                
                facts.append(ExtractedFact(
                    fact_type=fact_type,
                    value=match.group(0),
                    context=context,
                    confidence=0.9,
                    source_text=match.group(0),
                    metadata={'pattern': pattern, 'position': match.start()}
                ))
        
        return facts
    
    def _extract_amounts(self, text: str) -> List[ExtractedFact]:
        """Extract monetary amounts from text"""
        facts = []
        
        for pattern in self.amount_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                context = self._get_context(text, match.start(), match.end())
                
                facts.append(ExtractedFact(
                    fact_type=FactType.AMOUNT,
                    value=match.group(0),
                    context=context,
                    confidence=0.95,
                    source_text=match.group(0),
                    metadata={'pattern': pattern, 'position': match.start()}
                ))
        
        return facts
    
    def _extract_law_references(self, text: str) -> List[ExtractedFact]:
        """Extract legal references from text"""
        facts = []
        
        for pattern in self.law_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                context = self._get_context(text, match.start(), match.end())
                
                facts.append(ExtractedFact(
                    fact_type=FactType.LAW_REFERENCE,
                    value=match.group(0),
                    context=context,
                    confidence=0.92,
                    source_text=match.group(0),
                    metadata={'pattern': pattern, 'position': match.start()}
                ))
        
        return facts
    
    def _extract_parties(self, text: str) -> List[ExtractedFact]:
        """Extract party information from text"""
        facts = []
        
        for pattern in self.party_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                context = self._get_context(text, match.start(), match.end())
                party_text = match.group(1) if match.groups() else match.group(0)
                
                # Determine if it's a company or person
                fact_type = FactType.COMPANY if any(ending in party_text.upper() for ending in 
                    ['A/S', 'APS', 'I/S', 'K/S']) else FactType.PERSON
                
                facts.append(ExtractedFact(
                    fact_type=fact_type,
                    value=party_text,
                    context=context,
                    confidence=0.85,
                    source_text=match.group(0),
                    metadata={'pattern': pattern, 'position': match.start()}
                ))
        
        return facts
    
    def _extract_contracts(self, text: str) -> List[ExtractedFact]:
        """Extract contract information from text"""
        facts = []
        
        for pattern in self.contract_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                context = self._get_context(text, match.start(), match.end())
                
                facts.append(ExtractedFact(
                    fact_type=FactType.CONTRACT,
                    value=match.group(0),
                    context=context,
                    confidence=0.88,
                    source_text=match.group(0),
                    metadata={'pattern': pattern, 'position': match.start()}
                ))
        
        return facts
    
    def _extract_actions(self, text: str) -> List[ExtractedFact]:
        """Extract legal actions from text"""
        facts = []
        
        for pattern in self.action_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                context = self._get_context(text, match.start(), match.end())
                
                facts.append(ExtractedFact(
                    fact_type=FactType.ACTION,
                    value=match.group(0),
                    context=context,
                    confidence=0.80,
                    source_text=match.group(0),
                    metadata={'pattern': pattern, 'position': match.start()}
                ))
        
        return facts
    
    def _get_context(self, text: str, start: int, end: int, window: int = 100) -> str:
        """Get context around a match"""
        context_start = max(0, start - window)
        context_end = min(len(text), end + window)
        return text[context_start:context_end].strip()
    
    def generate_fact_summary(self, facts: List[ExtractedFact]) -> Dict[str, Any]:
        """
        Generate a structured summary of extracted facts
        
        Args:
            facts: List of extracted facts
            
        Returns:
            Structured summary by fact type
        """
        summary = {
            'total_facts': len(facts),
            'by_type': {},
            'high_confidence_facts': [],
            'dates_timeline': [],
            'parties_involved': [],
            'amounts_mentioned': [],
            'legal_references': []
        }
        
        # Group by type
        for fact in facts:
            fact_type = fact.fact_type.value
            if fact_type not in summary['by_type']:
                summary['by_type'][fact_type] = []
            summary['by_type'][fact_type].append(fact.to_dict())
        
        # High confidence facts (>0.9)
        summary['high_confidence_facts'] = [
            fact.to_dict() for fact in facts if fact.confidence > 0.9
        ]
        
        # Specific summaries
        summary['dates_timeline'] = [
            fact.value for fact in facts 
            if fact.fact_type in [FactType.DATE, FactType.DEADLINE]
        ]
        
        summary['parties_involved'] = [
            fact.value for fact in facts 
            if fact.fact_type in [FactType.PERSON, FactType.COMPANY]
        ]
        
        summary['amounts_mentioned'] = [
            fact.value for fact in facts if fact.fact_type == FactType.AMOUNT
        ]
        
        summary['legal_references'] = [
            fact.value for fact in facts if fact.fact_type == FactType.LAW_REFERENCE
        ]
        
        return summary
    
    def export_facts_json(self, facts: List[ExtractedFact], filepath: str):
        """Export facts to JSON file"""
        facts_data = {
            'extraction_timestamp': datetime.now().isoformat(),
            'total_facts': len(facts),
            'facts': [fact.to_dict() for fact in facts],
            'summary': self.generate_fact_summary(facts)
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(facts_data, f, indent=2, ensure_ascii=False)

if __name__ == "__main__":
    # Test the fact extractor
    extractor = LegalFactExtractor()
    
    # Test text with various legal elements
    test_text = """
    Den 15. januar 2025 indgik ABC A/S en købeaftale med XYZ ApS om levering af varer.
    Kontrakten specificerede en leveringsfrist den 1. februar 2025.
    Købesummen var på 250.000 kr. plus moms.
    Jf. købelovens § 45 stk. 1 skal leveringen ske rettidigt.
    Sagsøgeren John Hansen fremsatte krav om erstatning på 50.000 kr.
    """
    
    print("🧪 TESTING LEGAL FACT EXTRACTOR")
    print("=" * 50)
    
    facts = extractor.extract_facts(test_text)
    
    print(f"📊 Extracted {len(facts)} facts:")
    for i, fact in enumerate(facts[:10], 1):  # Show first 10
        print(f"{i}. {fact.fact_type.value.upper()}: {fact.value}")
        print(f"   Confidence: {fact.confidence:.2f}")
        print(f"   Context: {fact.context[:100]}...")
        print()
    
    # Generate summary
    summary = extractor.generate_fact_summary(facts)
    print("📋 FACT SUMMARY:")
    print(f"Total facts: {summary['total_facts']}")
    print(f"Dates: {len(summary['dates_timeline'])}")
    print(f"Parties: {len(summary['parties_involved'])}")
    print(f"Amounts: {len(summary['amounts_mentioned'])}")
    print(f"Legal refs: {len(summary['legal_references'])}")