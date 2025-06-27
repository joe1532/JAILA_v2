#!/usr/bin/env python3
"""
Intelligent Law Detection Module
Replaces hardcoded law patterns with dynamic detection of ALL Danish laws
"""

import re
from typing import List, Dict, Set, Tuple, Optional
from dataclasses import dataclass
from enum import Enum

@dataclass
class LawReference:
    """Represents a detected law reference"""
    full_name: str  # Full law name
    abbreviation: str  # Common abbreviation
    confidence: float  # Detection confidence (0.0-1.0)
    position: int  # Position in text
    context: str  # Surrounding context

class LawType(Enum):
    """Types of Danish laws"""
    SKATTELOV = "skattelov"  # Tax law
    RETSPLEJELOV = "retsplejelov"  # Court procedure
    STRAFFELOV = "straffelov"  # Criminal law
    ERHVERVSLOV = "erhvervslov"  # Business law
    SOCIALLOV = "sociallov"  # Social law
    MILJØLOV = "miljølov"  # Environmental law
    BYGGELOV = "byggelov"  # Building law
    TRAFIKLOV = "trafiklov"  # Traffic law
    ARBEJDSLOV = "arbejdslov"  # Labor law
    GRUNDLOV = "grundlov"  # Constitutional law
    EU_FORORDNING = "eu_forordning"  # EU regulation
    BEKENDTGØRELSE = "bekendtgørelse"  # Executive order
    UNKNOWN = "unknown"

class IntelligentLawDetector:
    """
    Intelligent Danish law detection system
    Dynamically recognizes all types of Danish laws and regulations
    """
    
    def __init__(self):
        # Danish law patterns - comprehensive coverage
        self.law_database = self._build_comprehensive_law_database()
        
        # Dynamic law patterns for unknown laws
        self.dynamic_patterns = self._build_dynamic_patterns()
        
        # Paragraph patterns
        self.paragraph_patterns = [
            r"§\s*(\d+(?:[a-z]?))(?:\s*(?:stk\.?\s*(\d+)))?(?:\s*(?:nr\.?\s*(\d+)))?",
            r"paragraf\s*(\d+(?:[a-z]?))",
            r"artikel\s*(\d+(?:[a-z]?))"
        ]
        
        # Multiple law conjunction patterns
        self.conjunction_patterns = [
            r"\bog\b", r"\bsamt\b", r"\beller\b", r",", r";"
        ]
    
    def _build_comprehensive_law_database(self) -> Dict[str, Dict]:
        """Build comprehensive database of Danish laws"""
        
        # 🎯 COMPREHENSIVE DANISH LAW DATABASE
        return {
            # SKATTELOVE
            "aktieavancebeskatningsloven": {
                "abbreviations": ["abl", "aktieavancebeskatningsloven"],
                "type": LawType.SKATTELOV,
                "full_name": "Aktieavancebeskatningsloven",
                "keywords": ["aktieindkomst", "aktieavance", "aktiegevinst"]
            },
            "ligningsloven": {
                "abbreviations": ["ll", "lov", "ligningsloven"],
                "type": LawType.SKATTELOV,
                "full_name": "Ligningsloven",
                "keywords": ["fradrag", "indkomst", "skatteberegning"]
            },
            "kildeskatteloven": {
                "abbreviations": ["ksl", "kildeskatteloven"],
                "type": LawType.SKATTELOV,
                "full_name": "Kildeskatteloven",
                "keywords": ["kildeskattepligt", "a-skat", "forskudsopgørelse"]
            },
            "personskatteloven": {
                "abbreviations": ["psl", "personskatteloven"],
                "type": LawType.SKATTELOV,
                "full_name": "Personskatteloven",
                "keywords": ["personlig indkomst", "bundskat", "topskat"]
            },
            "selskabsskatteloven": {
                "abbreviations": ["ssl", "selskabsskatteloven"],
                "type": LawType.SKATTELOV,
                "full_name": "Selskabsskatteloven",
                "keywords": ["selskabsskat", "erhvervsvirksomhed", "datterselskab"]
            },
            "skatteforvaltningsloven": {
                "abbreviations": ["sfl", "skatteforvaltningsloven"],
                "type": LawType.SKATTELOV,
                "full_name": "Skatteforvaltningsloven",
                "keywords": ["skatteansættelse", "klage", "genoptagelse"]
            },
            "momsloven": {
                "abbreviations": ["ml", "momsloven"],
                "type": LawType.SKATTELOV,
                "full_name": "Momsloven",
                "keywords": ["moms", "merværdiafgift", "afgiftspligtig"]
            },
            "opkrævningsloven": {
                "abbreviations": ["ol", "opkrævningsloven"],
                "type": LawType.SKATTELOV,
                "full_name": "Opkrævningsloven",
                "keywords": ["restance", "inddrivelse", "renter"]
            },
            
            # STRAFFELOVE
            "straffeloven": {
                "abbreviations": ["sl", "straffeloven", "strl"],
                "type": LawType.STRAFFELOV,
                "full_name": "Straffeloven",
                "keywords": ["straf", "forbrydelse", "lovovertrædelse"]
            },
            "retsplejeloven": {
                "abbreviations": ["rpl", "retsplejeloven"],
                "type": LawType.RETSPLEJELOV,
                "full_name": "Retsplejeloven",
                "keywords": ["retssag", "procedure", "domstol"]
            },
            
            # ERHVERVSLOVE
            "selskabsloven": {
                "abbreviations": ["sl", "selskabsloven"],
                "type": LawType.ERHVERVSLOV,
                "full_name": "Selskabsloven",
                "keywords": ["aktieselskab", "anpartsselskab", "kapitalselskab"]
            },
            "årsregnskabsloven": {
                "abbreviations": ["årl", "årsregnskabsloven"],
                "type": LawType.ERHVERVSLOV,
                "full_name": "Årsregnskabsloven",
                "keywords": ["regnskab", "balance", "resultatopgørelse"]
            },
            "bogføringsloven": {
                "abbreviations": ["bl", "bogføringsloven"],
                "type": LawType.ERHVERVSLOV,
                "full_name": "Bogføringsloven",
                "keywords": ["bogføring", "bilag", "regnskabsmateriale"]
            },
            "markedsføringsloven": {
                "abbreviations": ["mfl", "markedsføringsloven"],
                "type": LawType.ERHVERVSLOV,
                "full_name": "Markedsføringsloven",
                "keywords": ["reklame", "forbruger", "vildledende"]
            },
            
            # ARBEJDSLOVE
            "funktionærloven": {
                "abbreviations": ["fl", "funktionærloven"],
                "type": LawType.ARBEJDSLOV,
                "full_name": "Funktionærloven",
                "keywords": ["funktionær", "ansættelse", "opsigelse"]
            },
            "ferieloven": {
                "abbreviations": ["fl", "ferieloven"],
                "type": LawType.ARBEJDSLOV,
                "full_name": "Ferieloven",
                "keywords": ["ferie", "feriegodtgørelse", "feriedage"]
            },
            
            # SOCIALLOVE
            "serviceloven": {
                "abbreviations": ["sel", "serviceloven"],
                "type": LawType.SOCIALLOV,
                "full_name": "Serviceloven",
                "keywords": ["sociale ydelser", "hjælp", "støtte"]
            },
            "pensionsloven": {
                "abbreviations": ["pl", "pensionsloven"],
                "type": LawType.SOCIALLOV,
                "full_name": "Pensionsloven",
                "keywords": ["pension", "alderspension", "førtidspension"]
            },
            
            # MILJØLOVE
            "miljøbeskyttelsesloven": {
                "abbreviations": ["mbl", "miljøbeskyttelsesloven"],
                "type": LawType.MILJØLOV,
                "full_name": "Miljøbeskyttelsesloven",
                "keywords": ["miljø", "forurening", "miljøgodkendelse"]
            },
            
            # BYGGELOVE
            "byggeloven": {
                "abbreviations": ["bl", "byggeloven"],
                "type": LawType.BYGGELOV,
                "full_name": "Byggeloven",
                "keywords": ["byggeri", "byggetilladelse", "bygningsreglement"]
            },
            
            # TRAFIKLOVE
            "færdselsloven": {
                "abbreviations": ["fl", "færdselsloven"],
                "type": LawType.TRAFIKLOV,
                "full_name": "Færdselsloven",
                "keywords": ["trafik", "køretøj", "færdselsregler"]
            },
            
            # GRUNDLOV
            "grundloven": {
                "abbreviations": ["gl", "grundloven"],
                "type": LawType.GRUNDLOV,
                "full_name": "Danmarks Riges Grundlov",
                "keywords": ["grundrettigheder", "forfatning", "demokrati"]
            }
        }
    
    def _build_dynamic_patterns(self) -> List[str]:
        """Build patterns for detecting unknown Danish laws"""
        
        return [
            # Danish law name patterns
            r"([a-zæøå]+(?:s|)lov(?:en|))",  # *loven, *sloven
            r"([a-zæøå]+(?:s|)bekendtgørelse(?:n|))",  # *bekendtgørelsen
            r"([a-zæøå]+(?:s|)forordning(?:en|))",  # *forordningen
            r"([a-zæøå]+(?:s|)direktiv(?:et|))",  # *direktivet
            
            # Common Danish law abbreviations
            r"\b([A-Z]{2,4})\b",  # 2-4 letter abbreviations (KSL, ABL, etc.)
            
            # EU regulations
            r"forordning\s*(?:\(EU\)|EU)\s*(?:nr\.?\s*)?(\d+/\d+)",
            r"direktiv\s*(?:\(EU\)|EU)\s*(?:nr\.?\s*)?(\d+/\d+)",
            
            # Law numbers
            r"lov\s*nr\.?\s*(\d+)\s*af\s*(\d{1,2}\.?\s*\w+\s*\d{4})",
            
            # Bekendtgørelser
            r"bekendtgørelse\s*nr\.?\s*(\d+)\s*af\s*(\d{1,2}\.?\s*\w+\s*\d{4})"
        ]
    
    def detect_laws(self, text: str) -> List[LawReference]:
        """
        Main method: Detect all law references in text
        
        Args:
            text: Input text to analyze
            
        Returns:
            List of detected law references with confidence scores
        """
        detected_laws = []
        text_lower = text.lower()
        
        # 1. Search known laws in database
        detected_laws.extend(self._detect_known_laws(text, text_lower))
        
        # 2. Search for unknown laws using dynamic patterns
        detected_laws.extend(self._detect_unknown_laws(text, text_lower))
        
        # 3. Remove duplicates and sort by confidence
        detected_laws = self._deduplicate_and_rank(detected_laws)
        
        return detected_laws
    
    def _detect_known_laws(self, text: str, text_lower: str) -> List[LawReference]:
        """Detect laws from the known database"""
        detected = []
        
        for law_name, law_info in self.law_database.items():
            # Check full name
            if law_name in text_lower:
                pos = text_lower.find(law_name)
                context = self._extract_context(text, pos, law_name)
                
                detected.append(LawReference(
                    full_name=law_info["full_name"],
                    abbreviation=law_info["abbreviations"][0],
                    confidence=0.95,  # High confidence for exact match
                    position=pos,
                    context=context
                ))
            
            # Check abbreviations
            for abbrev in law_info["abbreviations"]:
                pattern = r"\b" + re.escape(abbrev) + r"\b"
                matches = re.finditer(pattern, text_lower)
                
                for match in matches:
                    pos = match.start()
                    context = self._extract_context(text, pos, abbrev)
                    
                    # Boost confidence if keywords are present
                    confidence = 0.85
                    for keyword in law_info["keywords"]:
                        if keyword in text_lower:
                            confidence += 0.05
                    
                    detected.append(LawReference(
                        full_name=law_info["full_name"],
                        abbreviation=abbrev,
                        confidence=min(confidence, 1.0),
                        position=pos,
                        context=context
                    ))
        
        return detected
    
    def _detect_unknown_laws(self, text: str, text_lower: str) -> List[LawReference]:
        """Detect unknown laws using dynamic patterns"""
        detected = []
        
        for pattern in self.dynamic_patterns:
            matches = re.finditer(pattern, text_lower)
            
            for match in matches:
                matched_text = match.group(1) if match.groups() else match.group(0)
                pos = match.start()
                context = self._extract_context(text, pos, matched_text)
                
                # Skip if it's already a known law
                if any(matched_text in law_info["abbreviations"] or 
                      matched_text == law_key 
                      for law_key, law_info in self.law_database.items()):
                    continue
                
                # Determine law type based on context
                law_type = self._classify_unknown_law(matched_text, context)
                
                # Calculate confidence based on patterns
                confidence = self._calculate_confidence(matched_text, context, pattern)
                
                detected.append(LawReference(
                    full_name=self._format_unknown_law_name(matched_text),
                    abbreviation=matched_text.upper(),
                    confidence=confidence,
                    position=pos,
                    context=context
                ))
        
        return detected
    
    def _extract_context(self, text: str, position: int, term: str) -> str:
        """Extract surrounding context for a law reference"""
        start = max(0, position - 50)
        end = min(len(text), position + len(term) + 50)
        return text[start:end].strip()
    
    def _classify_unknown_law(self, law_name: str, context: str) -> LawType:
        """Classify unknown law based on name and context"""
        law_name_lower = law_name.lower()
        context_lower = context.lower()
        
        # Tax law indicators
        if any(word in law_name_lower for word in ["skat", "moms", "afgift", "indkomst"]):
            return LawType.SKATTELOV
        if any(word in context_lower for word in ["beskatning", "fradrag", "skattepligt"]):
            return LawType.SKATTELOV
        
        # Criminal law indicators  
        if any(word in law_name_lower for word in ["straf", "kriminal"]):
            return LawType.STRAFFELOV
        
        # Business law indicators
        if any(word in law_name_lower for word in ["selskab", "erhverv", "konkurrence"]):
            return LawType.ERHVERVSLOV
        
        # Social law indicators
        if any(word in law_name_lower for word in ["social", "pension", "dagpenge"]):
            return LawType.SOCIALLOV
        
        # Environmental law indicators
        if any(word in law_name_lower for word in ["miljø", "natur", "forurening"]):
            return LawType.MILJØLOV
        
        # Building law indicators
        if any(word in law_name_lower for word in ["byg", "plan", "bolig"]):
            return LawType.BYGGELOV
        
        # Traffic law indicators
        if any(word in law_name_lower for word in ["færdsel", "trafik", "transport"]):
            return LawType.TRAFIKLOV
        
        # Labor law indicators
        if any(word in law_name_lower for word in ["arbejd", "ansæt", "løn"]):
            return LawType.ARBEJDSLOV
        
        return LawType.UNKNOWN
    
    def _calculate_confidence(self, law_name: str, context: str, pattern: str) -> float:
        """Calculate confidence score for detected law"""
        base_confidence = 0.5
        
        # Boost for Danish law endings
        if law_name.endswith(("loven", "lov")):
            base_confidence += 0.2
        
        # Boost for paragraph references in context
        if re.search(r"§\s*\d+", context):
            base_confidence += 0.15
        
        # Boost for legal context words
        legal_words = ["bestemmelse", "regel", "lovgivning", "jura", "juridisk"]
        for word in legal_words:
            if word in context.lower():
                base_confidence += 0.05
        
        # Penalty for very short abbreviations without context
        if len(law_name) <= 2 and not re.search(r"§|lov|regel", context.lower()):
            base_confidence -= 0.2
        
        return max(0.1, min(base_confidence, 0.9))
    
    def _format_unknown_law_name(self, law_name: str) -> str:
        """Format unknown law name properly"""
        if law_name.endswith("loven"):
            return law_name.capitalize()
        elif law_name.endswith("lov"):
            return law_name.capitalize()
        else:
            return f"{law_name.upper()} (Ukendt lov)"
    
    def _deduplicate_and_rank(self, detected_laws: List[LawReference]) -> List[LawReference]:
        """Remove duplicates and rank by confidence"""
        # Group by position and similar names
        unique_laws = {}
        
        for law in detected_laws:
            # Create key based on position and name similarity
            key = f"{law.position//10}_{law.abbreviation.lower()}"
            
            if key not in unique_laws or law.confidence > unique_laws[key].confidence:
                unique_laws[key] = law
        
        # Sort by confidence descending
        return sorted(unique_laws.values(), key=lambda x: x.confidence, reverse=True)
    
    def count_distinct_laws(self, text: str) -> int:
        """Count number of distinct laws referenced in text"""
        detected_laws = self.detect_laws(text)
        
        # Count unique laws (by abbreviation)
        unique_abbreviations = set()
        for law in detected_laws:
            if law.confidence >= 0.6:  # Only count high-confidence detections
                unique_abbreviations.add(law.abbreviation.lower())
        
        return len(unique_abbreviations)
    
    def has_multiple_laws(self, text: str) -> bool:
        """Check if text references multiple laws"""
        return self.count_distinct_laws(text) >= 2
    
    def get_law_combinations(self, text: str) -> List[Tuple[LawReference, LawReference]]:
        """Get all combinations of laws mentioned together"""
        detected_laws = self.detect_laws(text)
        high_confidence_laws = [law for law in detected_laws if law.confidence >= 0.6]
        
        combinations = []
        for i, law1 in enumerate(high_confidence_laws):
            for law2 in high_confidence_laws[i+1:]:
                # Check if they appear close together
                if abs(law1.position - law2.position) <= 100:  # Within 100 characters
                    combinations.append((law1, law2))
        
        return combinations
    
    def analyze_law_complexity(self, text: str) -> Dict[str, any]:
        """Comprehensive analysis of law references in text"""
        detected_laws = self.detect_laws(text)
        
        # Paragraph detection
        paragraphs = []
        for pattern in self.paragraph_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                paragraphs.append({
                    'paragraph': match.group(1),
                    'stk': match.group(2) if len(match.groups()) >= 2 else None,
                    'nr': match.group(3) if len(match.groups()) >= 3 else None,
                    'position': match.start()
                })
        
        return {
            'detected_laws': detected_laws,
            'law_count': len([law for law in detected_laws if law.confidence >= 0.6]),
            'has_multiple_laws': self.has_multiple_laws(text),
            'law_combinations': self.get_law_combinations(text),
            'paragraphs': paragraphs,
            'paragraph_count': len(paragraphs),
            'law_types': list(set([self._classify_unknown_law(law.abbreviation, law.context) 
                                 for law in detected_laws if law.confidence >= 0.6])),
            'complexity_score': self._calculate_complexity_score(detected_laws, paragraphs)
        }
    
    def _calculate_complexity_score(self, laws: List[LawReference], paragraphs: List[Dict]) -> float:
        """Calculate overall complexity score"""
        score = 0.0
        
        # Base score for number of laws
        high_conf_laws = [law for law in laws if law.confidence >= 0.6]
        score += len(high_conf_laws) * 0.3
        
        # Bonus for multiple law types
        law_types = set([self._classify_unknown_law(law.abbreviation, law.context) 
                        for law in high_conf_laws])
        if len(law_types) > 1:
            score += 0.4
        
        # Bonus for paragraphs
        score += len(paragraphs) * 0.1
        
        # Bonus for law combinations
        combinations = self.get_law_combinations(' '.join([law.context for law in laws]))
        score += len(combinations) * 0.2
        
        return min(score, 1.0)

def demo_intelligent_law_detection():
    """Demo the intelligent law detection system"""
    print("🧠 INTELLIGENT LAW DETECTION SYSTEM DEMO")
    print("=" * 60)
    
    detector = IntelligentLawDetector()
    
    test_cases = [
        # Original hardcoded test
        "Forskellen mellem KSL § 2 og LL § 16A i praksis",
        
        # Extended Danish laws
        "Selskabsskatteloven § 8 og årsregnskabsloven § 15 interagerer",
        
        # Mixed law types
        "Straffeloven § 289 og retsplejeloven § 745 om dokumentfalsk",
        
        # EU regulations
        "GDPR forordning EU 2016/679 og databeskyttelsesloven",
        
        # Unknown law patterns
        "Vurderingsloven § 12 og byggeloven § 45 om ejendomsvurdering",
        
        # Multiple paragraphs
        "KSL § 2, stk. 1, nr. 3 og § 4, stk. 2 om skattepligt",
        
        # Complex interaction
        "Miljøbeskyttelsesloven, serviceloven og funktionærloven interagerer i denne sag"
    ]
    
    for i, test_text in enumerate(test_cases, 1):
        print(f"\n🧪 TEST {i}: {test_text}")
        print("-" * 50)
        
        analysis = detector.analyze_law_complexity(test_text)
        
        print(f"📊 ANALYSIS RESULTS:")
        print(f"   Laws detected: {analysis['law_count']}")
        print(f"   Multiple laws: {analysis['has_multiple_laws']}")
        print(f"   Paragraphs: {analysis['paragraph_count']}")
        print(f"   Complexity score: {analysis['complexity_score']:.2f}")
        print(f"   Law types: {[t.value for t in analysis['law_types']]}")
        
        if analysis['detected_laws']:
            print(f"   🏛️ DETECTED LAWS:")
            for law in analysis['detected_laws'][:3]:  # Show top 3
                print(f"     • {law.full_name} ({law.abbreviation}) - {law.confidence:.0%}")
        
        if analysis['law_combinations']:
            print(f"   🔗 LAW COMBINATIONS:")
            for combo in analysis['law_combinations'][:2]:  # Show top 2
                print(f"     • {combo[0].abbreviation} + {combo[1].abbreviation}")

def main():
    """Main demo function"""
    demo_intelligent_law_detection()

if __name__ == "__main__":
    main() 