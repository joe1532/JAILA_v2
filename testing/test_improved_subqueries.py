#!/usr/bin/env python3
"""
Test forbedrede delspørgsmål - sammenlign med hybrid metoden
"""

import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.search import SearchEngine

def test_improved_subqueries():
    """Test brugerens forbedrede delspørgsmål"""
    
    # Brugerens forbedrede delspørgsmål
    improved_subqueries = [
        {
            'topic': 'skattepligt udland',
            'query': 'Er en dansk skatteborger, der midlertidigt udstationeres til udlandet i 7 måneder, fortsat fuldt skattepligtig til Danmark ifølge Kildeskatteloven?'
        },
        {
            'topic': 'løn fra dansk arbejdsgiver',
            'query': 'Hvordan beskattes løn fra en dansk arbejdsgiver under midlertidig udstationering i udlandet ifølge Kildeskatteloven og Ligningsloven?'
        },
        {
            'topic': 'lejeindtægter platform',
            'query': 'Hvordan beskattes lejeindtægter ved udlejning af en helårsbolig via en platform i Danmark under ejerens udlandsophold, ifølge Ligningsloven?'
        },
        {
            'topic': 'bundfradrag regler',
            'query': 'Hvilke regler for bundfradrag gælder ved midlertidig udlejning af en helårsbolig, og hvordan påvirkes disse af udlejningsperioden og platformens indberetning?'
        }
    ]
    
    print("TEST AF FORBEDREDE DELSPØRGSMÅL")
    print("=" * 60)
    print("Sammenligning med hybrid metoden")
    print()
    
    try:
        search_engine = SearchEngine(verbose=True)
        
        if not search_engine.test_connection():
            print("❌ Weaviate connection failed")
            return
        
        all_chunks = []
        chunk_sources = {}
        
        for i, subquery in enumerate(improved_subqueries, 1):
            sq_text = subquery['query']
            sq_topic = subquery['topic']
            
            print(f"🔍 SUBQUERY {i}: {sq_topic}")
            print(f"Query: {sq_text}")
            print("-" * 50)
            
            # Retrieve chunks
            chunks = search_engine.search(sq_text, limit=4, search_type="auto")
            
            print(f"Found {len(chunks)} chunks:")
            
            for j, chunk in enumerate(chunks, 1):
                # Extract key info
                paragraph = chunk.get('paragraph', 'N/A')
                law_number = chunk.get('law_number', 'N/A')
                search_method = chunk.get('search_method', 'N/A')
                source_file = chunk.get('source_file', 'N/A')
                
                # Determine source law
                if 'Kildeskatteloven' in source_file or 'kildeskatteloven' in source_file.lower():
                    source_law = "Kildeskatteloven"
                elif 'Ligningsloven' in source_file or 'ligningsloven' in source_file.lower():
                    source_law = "Ligningsloven"
                elif 'LBK nr. 55' in law_number:
                    source_law = "Kildeskatteloven"
                elif 'LBK nr. 42' in law_number:
                    source_law = "Ligningsloven"
                else:
                    source_law = source_file
                
                content = chunk.get('text', '')[:200] + "..." if len(chunk.get('text', '')) > 200 else chunk.get('text', '')
                distance = chunk.get('distance', 0)
                certainty = chunk.get('certainty', 0)
                
                print(f"  {j}. {source_law} {paragraph} (method: {search_method})")
                print(f"     Content: {content}")
                print(f"     Relevance: distance={distance:.3f}, certainty={certainty:.3f}")
                print()
                
                # Track chunk info
                chunk_info = {
                    'subquery_topic': sq_topic,
                    'source_law': source_law,
                    'paragraph': paragraph,
                    'content': chunk.get('text', ''),
                    'search_method': search_method,
                    'distance': distance,
                    'from_subquery': i
                }
                all_chunks.append(chunk_info)
                
                # Track sources
                if source_law not in chunk_sources:
                    chunk_sources[source_law] = 0
                chunk_sources[source_law] += 1
        
        # Analysis
        print(f"\n📊 ANALYSIS AF FORBEDREDE DELSPØRGSMÅL")
        print("=" * 60)
        
        print(f"Total chunks retrieved: {len(all_chunks)}")
        print(f"Unique law sources: {list(chunk_sources.keys())}")
        
        print(f"\nSource distribution:")
        for source, count in chunk_sources.items():
            print(f"  {source}: {count} chunks")
        
        # Search method distribution
        method_counts = {}
        for chunk in all_chunks:
            method = chunk['search_method']
            method_counts[method] = method_counts.get(method, 0) + 1
        
        print(f"\nSearch method distribution:")
        for method, count in method_counts.items():
            print(f"  {method}: {count} chunks")
        
        # Check for critical paragraphs
        print(f"\n🎯 KRITISKE PARAGRAFFER:")
        print("-" * 30)
        
        critical_paragraphs = {
            '§ 1': 'Grundlæggende skattepligt',
            '§ 2': 'Begrænset skattepligt',  
            '§ 15 A': 'Lejeværdi/lejeindtægt',
            '§ 15 P': 'Bundfradrag helårsbolig',
            '§ 15 Q': 'Bundfradrag værelser',
            '§ 9 E': 'Udlandsfradrag'
        }
        
        found_critical = {}
        for chunk in all_chunks:
            paragraph = chunk['paragraph']
            for critical, description in critical_paragraphs.items():
                if critical in paragraph:
                    if critical not in found_critical:
                        found_critical[critical] = []
                    found_critical[critical].append(chunk)
        
        print(f"Critical paragraphs found:")
        for critical, description in critical_paragraphs.items():
            if critical in found_critical:
                chunks = found_critical[critical]
                print(f"✅ {critical} ({description}) - {len(chunks)} chunks")
                for chunk in chunks:
                    print(f"   - {chunk['source_law']} via '{chunk['subquery_topic']}'")
            else:
                print(f"❌ {critical} ({description}) - MISSING!")
        
        # Sammenligning med hybrid resultater
        print(f"\n🔄 SAMMENLIGNING MED HYBRID METODEN:")
        print("-" * 40)
        
        # Key improvements
        improvements = []
        
        if '§ 2' in found_critical:
            improvements.append("Finder § 2 (Begrænset skattepligt)")
        if '§ 15 A' in found_critical:
            improvements.append("Finder § 15 A (Lejeværdi/lejeindtægt)")
        if '§ 15 P' in found_critical:
            improvements.append("Finder § 15 P (Bundfradrag helårsbolig)")
        if '§ 9 E' in found_critical:
            improvements.append("Finder § 9 E (Udlandsfradrag)")
        
        if improvements:
            print("✅ FORBEDRINGER:")
            for improvement in improvements:
                print(f"  + {improvement}")
        else:
            print("⚠️ Ingen væsentlige forbedringer i kritiske paragraffer")
        
        # Overall assessment
        critical_found = len(found_critical)
        critical_total = len(critical_paragraphs)
        coverage_score = (critical_found / critical_total) * 100
        
        print(f"\nKritisk paragraf coverage: {critical_found}/{critical_total} ({coverage_score:.0f}%)")
        
        if coverage_score >= 75:
            print("🎉 EXCELLENT coverage af kritiske bestemmelser!")
        elif coverage_score >= 50:
            print("✅ GOOD coverage - væsentlige forbedringer")
        else:
            print("⚠️ MODERATE coverage - flere kritiske bestemmelser mangler")
            
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_improved_subqueries() 