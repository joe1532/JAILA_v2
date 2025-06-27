#!/usr/bin/env python3
"""
Automatisk phrase extractor - NO hardcoding!
Virker for ETHVERT juridisk spørgsmål
"""

import re
from typing import List, Dict

class AutomaticPhraseExtractor:
    """Automatisk udtrækning af kritiske fraser til preservation"""
    
    def __init__(self):
        # Generiske mønstre der virker på alle juridiske spørgsmål
        self.patterns = {
            'complex_time_relations': [
                r'\w+\s+af\s+\w+\s+\w+\s+til\s+\w+\s+i\s+\d+\s+\w+',  # "udstationeres af sin arbejdsgiver til Tyskland i 7 måneder"
                r'i\s+samme\s+periode',
                r'i\s+perioden\s+\d+-\d+',
                r'fra\s+\d+\s+til\s+\d+',
                r'i\s+løbet\s+af\s+\d+\s+\w+'
            ],
            
            'legal_entity_combinations': [
                r'\w+loven\s+og\s+\w+loven',  # "Kildeskatteloven og Ligningsloven"
                r'efter\s+\w+loven\s+og\s+\w+loven',
                r'ifølge\s+\w+loven\s+og\s+\w+loven',
                r'i\s+henhold\s+til\s+\w+loven\s+og\s+\w+loven'
            ],
            
            'income_source_relations': [
                r'\w+\s+fra\s+(?:den\s+)?\w+\s+\w+giver',  # "løn fra den danske arbejdsgiver"
                r'\w+indtægt\s+fra\s+\w+',  # "lejeindtægt fra boligen"
                r'både\s+\w+\s+\w+\s+\w+\s+og\s+\w+\w+',  # "både løn fra arbejdsgiver og lejeindtægt"
                r'modtager\s+\w+\s+\w+\s+og\s+\w+'
            ],
            
            'property_method_combinations': [
                r'\w+\s+\w+bolig\s+via\s+en\s+\w+',  # "danske helårsbolig via en platform"
                r'\w+\s+via\s+\w+',
                r'gennem\s+\w+\s+\w+',
                r'ved\s+hjælp\s+af\s+\w+'
            ],
            
            'legal_possibility_phrases': [
                r'mulighed\s+for\s+\w+',  # "mulighed for bundfradrag"
                r'ret\s+til\s+\w+',
                r'adgang\s+til\s+\w+',
                r'kan\s+\w+\s+\w+',
                r'er\s+der\s+\w+\s+for'
            ],
            
            'geographic_employment_relations': [
                r'\w+\s+skatteborger\s+\w+\s+\w+\s+\w+',  # "dansk skatteborger udstationeres..."
                r'arbejder\s+i\s+\w+\s+i\s+\d+',
                r'udstationeret\s+til\s+\w+',
                r'opholder\s+sig\s+i\s+\w+'
            ],
            
            'temporal_action_sequences': [
                r'og\s+\w+\s+i\s+samme\s+periode',  # "og udlejer i samme periode"
                r'samtidig\s+med\s+at\s+\w+',
                r'mens\s+\w+\s+\w+',
                r'i\s+forbindelse\s+med\s+\w+'
            ]
        }
    
    def extract_critical_phrases(self, text: str) -> List[str]:
        """Udtræk kritiske fraser automatisk"""
        
        phrases = []
        
        for category, patterns in self.patterns.items():
            for pattern in patterns:
                matches = re.findall(pattern, text, re.IGNORECASE)
                phrases.extend(matches)
        
        # Find også simple but important phrases
        simple_important = [
            r'\d+\s+måneder?',
            r'\d+\s+år',
            r'bundfradrag',
            r'dobbeltbeskatning',
            r'skattepligt'
        ]
        
        for pattern in simple_important:
            matches = re.findall(pattern, text, re.IGNORECASE)
            phrases.extend(matches)
        
        # Clean and deduplicate
        cleaned_phrases = []
        for phrase in phrases:
            cleaned = phrase.strip()
            if cleaned and len(cleaned) > 3:  # Skip very short phrases
                cleaned_phrases.append(cleaned)
        
        # Remove duplicates while preserving order
        unique_phrases = []
        seen = set()
        for phrase in cleaned_phrases:
            phrase_lower = phrase.lower()
            if phrase_lower not in seen:
                seen.add(phrase_lower)
                unique_phrases.append(phrase)
        
        # Sort by importance (longer phrases first, as they contain more context)
        unique_phrases.sort(key=len, reverse=True)
        
        return unique_phrases[:8]  # Return top 8 most important phrases
    
    def build_ultra_copy_prompt(self, original_query: str) -> str:
        """Byg ultra-copy prompt med automatisk udtrukne fraser"""
        
        critical_phrases = self.extract_critical_phrases(original_query)
        
        if not critical_phrases:
            # Fallback til simpel approach
            return f"""Lav 3-4 juridiske delspørgsmål der bevarer alle faktuelle detaljer.
            
Original: {original_query}

JSON format:
[
  {{"topic": "emneområde", "sub_question": "detaljeret spørgsmål"}}
]"""
        
        phrase_list = '\n'.join([f'- "{phrase}"' for phrase in critical_phrases])
        
        prompt = f"""Du laver juridiske delspørgsmål med maksimal bevarelse af faktuelle detaljer.

KRITISKE FRASER fra originalspørgsmålet (KOPIER disse i relevante delspørgsmål):

{phrase_list}

Lav 3-4 delspørgsmål hvor du inkluderer de relevante kritiske fraser for at bevare faktuelle detaljer.

Eksempel god praksis:
"Hvordan beskattes [indkomsttype] når [situation med kritiske detaljer] ifølge [juridisk reference]?"

JSON format:
[
  {{
    "topic": "emneområde",
    "sub_question": "Detaljeret spørgsmål med kritiske fraser inkluderet"
  }}
]

Original spørgsmål: {original_query}"""
        
        return prompt

# Test function
def test_automatic_extractor():
    """Test den automatiske extractor"""
    
    extractor = AutomaticPhraseExtractor()
    
    # Test på vores spørgsmål
    query1 = "En dansk skatteborger udstationeres af sin arbejdsgiver til Tyskland i 7 måneder og udlejer i samme periode sin danske helårsbolig via en platform. Personen modtager både løn fra den danske arbejdsgiver og lejeindtægt fra boligen. Hvordan skal vedkommendes løn og lejeindtægt beskattes efter Kildeskatteloven og Ligningsloven, og er der mulighed for bundfradrag?"
    
    # Test på et helt andet spørgsmål
    query2 = "En pensionist køber aktier for 1 million kr i 2020 og sælger dem for 1.5 millioner kr i 2024. Skal gevinsten på 500.000 kr beskattes som kapitalindkomst efter aktieavancebeskatningsloven eller som almindelig indkomst, og er der mulighed for pensionistfradrag?"
    
    print("TEST AF AUTOMATISK PHRASE EXTRACTOR")
    print("=" * 50)
    
    for i, query in enumerate([query1, query2], 1):
        print(f"\nTEST {i}:")
        print(f"Query: {query[:100]}...")
        
        phrases = extractor.extract_critical_phrases(query)
        print(f"\nUdtrukne kritiske fraser:")
        for j, phrase in enumerate(phrases, 1):
            print(f"{j}. '{phrase}'")
        
        print(f"\nGenereret prompt:")
        prompt = extractor.build_ultra_copy_prompt(query)
        print(prompt[:300] + "...")

if __name__ == "__main__":
    test_automatic_extractor() 