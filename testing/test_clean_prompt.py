#!/usr/bin/env python3
"""
Test den nye, simple prompt vs vores hybrid prompt
"""

import os
import sys
import json
from typing import Dict, Any

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.llm.llm_manager import LLMManager, LLMConfig
from core.analysis.query_analyzer import QueryAnalyzer
from core.analysis.hybrid_prompt import build_hybrid_prompt
from core.analysis.generic_evaluator import evaluate_subquery_preservation

def test_clean_vs_hybrid():
    """Sammenlign ny clean prompt med hybrid prompt"""
    
    query = "En dansk skatteborger udstationeres af sin arbejdsgiver til Tyskland i 7 måneder og udlejer i samme periode sin danske helårsbolig via en platform. Personen modtager både løn fra den danske arbejdsgiver og lejeindtægt fra boligen. Hvordan skal vedkommendes løn og lejeindtægt beskattes efter Kildeskatteloven og Ligningsloven, og er der mulighed for bundfradrag?"
    
    print("SAMMENLIGNING: CLEAN PROMPT vs HYBRID PROMPT")
    print("=" * 80)
    print(f"Query: {query}")
    print("\n" + "=" * 80)
    
    try:
        llm_config = LLMConfig()
        llm_manager = LLMManager(llm_config)
        analyzer = QueryAnalyzer()
        
        # Test 1: NY CLEAN PROMPT
        print("\n🧪 TEST 1: NY CLEAN PROMPT")
        print("-" * 50)
        
        clean_prompt = f"""Du er en juridisk semantisk analytiker med speciale i at omskrive komplekse spørgsmål til præcise, søgbare delspørgsmål.

Du modtager et juridisk spørgsmål, der kan indeholde flere parallelle eller sammenhængende skatte- og lovgivningsmæssige problemstillinger.

Din opgave er at nedbryde spørgsmålet i 3–5 **selvstændige, fokuserede delspørgsmål**, som hver især kan undersøges med særskilt regelgrundlag og fortolkning.

For hvert delspørgsmål skal du:
1. Identificere det **relevante emneområde** (fx: skattepligt, international dobbeltbeskatning, bundfradrag)
2. Formulere et klart og præcist **juridisk underspørgsmål** (uden at give svar eller antydninger af svar)

Bemærk:
- Formulér spørgsmålene som **rene spørgsmål**, ikke sætninger med vurdering.
- Undgå konklusioner, forsigtige formuleringer eller vurderende ordvalg.
- Antag at hvert spørgsmål skal kunne føre til **en fokuseret dokumentretrieval** i en juridisk database.

Returnér som en JSON-liste i dette format:
[
  {{
    "topic": "international beskatning",
    "sub_question": "Hvornår opstår fuld skattepligt til Danmark ved ophold i udlandet?"
  }},
  ...
]

Spørgsmål: {query}"""
        
        clean_response = llm_manager.generate(
            prompt=clean_prompt,
            system_prompt=None
        )
        
        print(f"Cost: ${clean_response.cost:.4f}")
        
        # Parse clean response
        try:
            clean_json = clean_response.content.strip()
            if "```json" in clean_json:
                clean_json = clean_json.split("```json")[1].split("```")[0]
            elif "```" in clean_json:
                clean_json = clean_json.split("```")[1].split("```")[0]
            
            clean_data = json.loads(clean_json.strip())
            
            # Convert to our format for evaluation
            clean_subqueries = []
            for item in clean_data:
                clean_subqueries.append({
                    'query': item.get('sub_question', ''),
                    'emneområde': item.get('topic', '')
                })
            
            print(f"Generated {len(clean_subqueries)} subqueries:")
            for i, sq in enumerate(clean_subqueries, 1):
                print(f"{i}. {sq['emneområde']}: {sq['query']}")
                
        except Exception as e:
            print(f"Parsing failed: {e}")
            clean_subqueries = []
        
        # Test 2: VORES HYBRID PROMPT
        print(f"\n🧪 TEST 2: VORES HYBRID PROMPT")
        print("-" * 50)
        
        analysis = analyzer.analyze_query(query)
        hybrid_prompt = build_hybrid_prompt(query, analysis, "multi_concept")
        
        hybrid_response = llm_manager.generate(
            prompt=hybrid_prompt,
            system_prompt=None
        )
        
        print(f"Cost: ${hybrid_response.cost:.4f}")
        
        # Parse hybrid response
        try:
            hybrid_json = hybrid_response.content.strip()
            if "```json" in hybrid_json:
                hybrid_json = hybrid_json.split("```json")[1].split("```")[0]
            elif "```" in hybrid_json:
                hybrid_json = hybrid_json.split("```")[1].split("```")[0]
                
            hybrid_data = json.loads(hybrid_json.strip())
            hybrid_subqueries = hybrid_data.get('subqueries', [])
            
            print(f"Generated {len(hybrid_subqueries)} subqueries:")
            for i, sq in enumerate(hybrid_subqueries, 1):
                print(f"{i}. {sq.get('emneområde', 'N/A')}: {sq.get('query', 'N/A')}")
                
        except Exception as e:
            print(f"Parsing failed: {e}")
            hybrid_subqueries = []
        
        # SAMMENLIGNING
        print(f"\n📊 SAMMENLIGNING AF RESULTATER")
        print("=" * 50)
        
        if clean_subqueries:
            print(f"CLEAN PROMPT:")
            clean_eval = evaluate_subquery_preservation(query, clean_subqueries)
            print(f"  Factual preservation: {clean_eval['overall_preservation']:.1f}%")
            print(f"  Cost: ${clean_response.cost:.4f}")
            print(f"  Subqueries: {len(clean_subqueries)}")
            print(f"  Juridisk klarhed: {'Høj' if all('?' in sq['query'] for sq in clean_subqueries) else 'Medium'}")
        
        if hybrid_subqueries:
            print(f"\nHYBRID PROMPT:")
            hybrid_eval = evaluate_subquery_preservation(query, hybrid_subqueries)
            print(f"  Factual preservation: {hybrid_eval['overall_preservation']:.1f}%")
            print(f"  Cost: ${hybrid_response.cost:.4f}")
            print(f"  Subqueries: {len(hybrid_subqueries)}")
            print(f"  Juridisk klarhed: {'Høj' if all('?' in sq['query'] for sq in hybrid_subqueries) else 'Medium'}")
        
        # ANALYSE
        print(f"\n🎯 ANALYSE:")
        print("-" * 30)
        
        if clean_subqueries and hybrid_subqueries:
            clean_score = clean_eval['overall_preservation']
            hybrid_score = hybrid_eval['overall_preservation']
            
            if clean_score > hybrid_score:
                print(f"✅ CLEAN PROMPT vinder på factual preservation (+{clean_score - hybrid_score:.1f}%)")
            elif hybrid_score > clean_score:
                print(f"✅ HYBRID PROMPT vinder på factual preservation (+{hybrid_score - clean_score:.1f}%)")
            else:
                print(f"🤝 Lige på factual preservation")
            
            if clean_response.cost < hybrid_response.cost:
                print(f"💰 CLEAN PROMPT billigere (${hybrid_response.cost - clean_response.cost:.4f} sparet)")
            elif hybrid_response.cost < clean_response.cost:
                print(f"💰 HYBRID PROMPT billigere (${clean_response.cost - hybrid_response.cost:.4f} sparet)")
            else:
                print(f"💰 Samme pris")
        
        print(f"\n🏆 ANBEFALING:")
        print("-" * 20)
        
        if clean_subqueries and len(clean_subqueries) > 0:
            clean_simplicity = len(clean_prompt.split('\n'))
            hybrid_simplicity = len(hybrid_prompt.split('\n')) if 'hybrid_prompt' in locals() else 100
            
            if clean_simplicity < hybrid_simplicity / 2:
                print("Den nye CLEAN PROMPT er meget simplere og lettere at vedligeholde")
            
            print("Clean prompt fordele:")
            print("  - Meget lettere at læse og forstå")
            print("  - Fokuseret på kerneoppgaven")
            print("  - Mindre risiko for over-engineering")
            print("  - Ren juridisk tilgang")
        
    except Exception as e:
        print(f"Test failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_clean_vs_hybrid() 