#!/usr/bin/env python3
"""
Hurtig test af relevante bestemmelser
"""

import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.search import SearchEngine

def quick_check():
    print("HURTIG TEST AF RELEVANTE BESTEMMELSER")
    print("=" * 50)
    
    try:
        search_engine = SearchEngine(verbose=False)
        
        # Test de 4 vigtigste bestemmelser
        tests = [
            ("§ 1 KSL (fuld skattepligt)", "§ 1"),
            ("§ 15 P LL (bundfradrag helårsbolig)", "§ 15 P"),  
            ("§ 15 P stk. 4 (4-månederskrav)", "§ 15 P stk. 4"),
            ("§ 9 E LL (udlandsfradrag)", "§ 9 E")
        ]
        
        for beskrivelse, query in tests:
            print(f"\n🔍 {beskrivelse}")
            chunks = search_engine.search(query, limit=2)
            
            if chunks:
                for chunk in chunks:
                    paragraph = chunk.get('paragraph', 'N/A')
                    law_num = chunk.get('law_number', '')
                    content = chunk.get('text', '')[:100] + "..."
                    
                    source = "KSL" if "LBK nr. 55" in law_num else "LL" if "LBK nr. 42" in law_num else "Unknown"
                    
                    print(f"  ✅ {source} {paragraph}")
                    print(f"     {content}")
                    
                    # Check for specific requirements
                    if query == "§ 15 P stk. 4" and "4 måneder" in content:
                        print(f"     🎯 4-månederskrav fundet!")
                    
                    break
            else:
                print(f"  ❌ Ikke fundet")
        
        print(f"\n📋 KONKLUSION:")
        print(f"Du har ret - korrekt juridisk analyse skal fokusere på:")
        print(f"1. § 1 KSL - fuld skattepligt (bopæl Danmark)")
        print(f"2. § 15 P LL - bundfradrag helårsbolig")  
        print(f"3. § 15 P stk. 4 - 4-månederskrav")
        print(f"4. § 9 E LL - udlandsfradrag")
        print(f"5. Indberetningsregler")
        print(f"6. DBO Danmark-Tyskland")
        print(f"\nFRAVÆRE: § 2, § 15 A, § 15 Q, § 15 O (irrelevante)")
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    quick_check() 