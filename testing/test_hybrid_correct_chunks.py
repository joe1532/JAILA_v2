#!/usr/bin/env python3
"""
Test hybrid prompt med fokus på korrekte juridiske bestemmelser
"""

import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.rag_system import RAGSystem

def test_hybrid_correct_chunks():
    """Test hybrid systemet mod de faktisk relevante bestemmelser"""
    
    # Den originale query
    original_query = "En dansk skatteborger udstationeres af sin arbejdsgiver til Tyskland i 7 måneder og udlejer i samme periode sin danske helårsbolig via en platform. Personen modtager både løn fra den danske arbejdsgiver og lejeindtægt fra boligen. Hvordan skal vedkommendes løn og lejeindtægt beskattes efter Kildeskatteloven og Ligningsloven, og er der mulighed for bundfradrag?"
    
    print("TEST AF HYBRID PROMPT MOD KORREKTE CHUNKS")
    print("=" * 60)
    print(f"Query: {original_query}")
    print()
    
    # Korrekte juridiske fokusområder for denne sag
    correct_provisions = {
        '§ 1': 'Fuld skattepligt (bopæl Danmark)',
        '§ 15 P': 'Bundfradrag helårsbolig',
        '§ 15 P stk. 4': '4-månederskrav', 
        '§ 9 E': 'Udlandsfradrag Tyskland'
    }
    
    # Irrelevante bestemmelser
    irrelevant_provisions = {
        '§ 2': 'Begrænset skattepligt (ikke relevant)',
        '§ 15 A': 'Lejeværdi egen bolig (ikke udlejning)',
        '§ 15 Q': 'Bundfradrag værelser (ikke hele bolig)',
        '§ 15 O': 'Bundfradrag fritidsbolig (ikke helårsbolig)'
    }
    
    try:
        # Initialize RAG system
        rag_system = RAGSystem()
        
        print("🔄 Kører hybrid decomposition...")
        
        # Run with hybrid method 
        result = rag_system.query(
            original_query, 
            method="hybrid",
            return_chunks=True,
            verbose=True
        )
        
        if not result:
            print("❌ Ingen resultat fra hybrid system")
            return
            
        # Extract chunks from result
        chunks = []
        if hasattr(result, 'chunks') and result.chunks:
            chunks = result.chunks
        elif isinstance(result, dict) and 'chunks' in result:
            chunks = result['chunks']
        elif hasattr(result, 'subquery_results'):
            # Extract from subquery results
            for subresult in result.subquery_results:
                if hasattr(subresult, 'chunks'):
                    chunks.extend(subresult.chunks)
        
        print(f"\n📚 CHUNKS ANALYSIS")
        print("=" * 40)
        print(f"Total chunks retrieved: {len(chunks)}")
        
        if not chunks:
            print("❌ Ingen chunks fundet - kan ikke analysere")
            return
        
        # Analyze chunks
        found_correct = {}
        found_irrelevant = {}
        all_paragraphs = []
        
        print(f"\n🔍 CHUNK DETAILS:")
        print("-" * 30)
        
        for i, chunk in enumerate(chunks, 1):
            paragraph = chunk.get('paragraph', 'N/A')
            law_number = chunk.get('law_number', 'N/A')
            source_file = chunk.get('source_file', 'N/A')
            search_method = chunk.get('search_method', 'N/A')
            
            # Determine source law
            if 'LBK nr. 55' in law_number:
                source_law = "KSL"
            elif 'LBK nr. 42' in law_number:
                source_law = "LL"
            elif 'Kildeskatteloven' in source_file:
                source_law = "KSL"
            elif 'Ligningsloven' in source_file:
                source_law = "LL"
            else:
                source_law = "Unknown"
            
            content = chunk.get('text', '')[:150] + "..." if len(chunk.get('text', '')) > 150 else chunk.get('text', '')
            
            print(f"{i:2d}. {source_law} {paragraph} ({search_method})")
            print(f"    {content}")
            
            all_paragraphs.append(paragraph)
            
            # Check against correct provisions
            for provision, description in correct_provisions.items():
                if provision in paragraph:
                    found_correct[provision] = found_correct.get(provision, 0) + 1
                    print(f"    ✅ RELEVANT: {provision} - {description}")
            
            # Check against irrelevant provisions  
            for provision, description in irrelevant_provisions.items():
                if provision in paragraph:
                    found_irrelevant[provision] = found_irrelevant.get(provision, 0) + 1
                    print(f"    ❌ IRRELEVANT: {provision} - {description}")
            
            print()
        
        # Summary analysis
        print(f"📊 JURIDISK RELEVANS ANALYSE")
        print("=" * 40)
        
        print(f"\n✅ KORREKTE BESTEMMELSER FUNDET:")
        correct_score = 0
        for provision, description in correct_provisions.items():
            count = found_correct.get(provision, 0)
            if count > 0:
                print(f"  ✅ {provision} - {description} ({count} chunks)")
                correct_score += 1
            else:
                print(f"  ❌ {provision} - {description} (MANGLER)")
        
        print(f"\n❌ IRRELEVANTE BESTEMMELSER FUNDET:")
        irrelevant_score = 0
        for provision, description in irrelevant_provisions.items():
            count = found_irrelevant.get(provision, 0)
            if count > 0:
                print(f"  ⚠️ {provision} - {description} ({count} chunks)")
                irrelevant_score += 1
            else:
                print(f"  ✅ {provision} - IKKE fundet (godt)")
        
        # Calculate scores
        total_correct = len(correct_provisions)
        total_irrelevant = len(irrelevant_provisions)
        
        relevance_score = (correct_score / total_correct) * 100
        precision_score = ((total_irrelevant - irrelevant_score) / total_irrelevant) * 100
        
        print(f"\n🎯 PERFORMANCE SCORES:")
        print("-" * 25)
        print(f"Relevance (finder korrekte): {correct_score}/{total_correct} ({relevance_score:.0f}%)")
        print(f"Precision (undgår irrelevante): {total_irrelevant - irrelevant_score}/{total_irrelevant} ({precision_score:.0f}%)")
        
        overall_score = (relevance_score + precision_score) / 2
        print(f"Overall juridisk kvalitet: {overall_score:.0f}%")
        
        # Assessment
        if overall_score >= 80:
            print(f"\n🎉 EXCELLENT: Hybrid systemet finder korrekte bestemmelser!")
        elif overall_score >= 60:
            print(f"\n✅ GOOD: Hybrid systemet performer tilstrækkeligt")
        else:
            print(f"\n⚠️ NEEDS IMPROVEMENT: Hybrid systemet finder for mange irrelevante bestemmelser")
        
        # Key findings
        print(f"\n🔍 KEY FINDINGS:")
        print("-" * 20)
        
        if '§ 15 P' in found_correct:
            print("✅ Finder § 15 P (bundfradrag helårsbolig) - KORREKT")
        else:
            print("❌ Mangler § 15 P (bundfradrag helårsbolig) - KRITISK")
            
        if '§ 1' in found_correct:
            print("✅ Finder § 1 (fuld skattepligt) - KORREKT")
        else:
            print("❌ Mangler § 1 (fuld skattepligt) - KRITISK")
            
        if '§ 9 E' in found_correct:
            print("✅ Finder § 9 E (udlandsfradrag) - KORREKT")
        else:
            print("❌ Mangler § 9 E (udlandsfradrag) - KRITISK")
            
        if '§ 15 O' in found_irrelevant:
            print("⚠️ Finder § 15 O (fritidsbolig) - VILDLEDENDE for helårsbolig")
            
        if '§ 2' in found_irrelevant:
            print("⚠️ Finder § 2 (begrænset skattepligt) - IRRELEVANT ved bopæl")
            
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_hybrid_correct_chunks() 