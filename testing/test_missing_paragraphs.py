#!/usr/bin/env python3
"""
Test specifik søgning efter manglende kritiske paragraffer
"""

import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.search import SearchEngine

def test_missing_paragraphs():
    """Test specifik søgning efter § 15 A og § 15 P"""
    
    # Specifikke søgninger efter manglende paragraffer
    searches = [
        {
            'target': '§ 15 A (Lejeværdi/lejeindtægt)',
            'query': 'lejeværdi egen ejendom § 15 A Ligningsloven'
        },
        {
            'target': '§ 15 P (Bundfradrag helårsbolig)',
            'query': 'bundfradrag helårsbolig udlejning § 15 P Ligningsloven'
        },
        {
            'target': '§ 15 A alternativ',
            'query': 'lejeindtægt bolig egen ejendom beskatning'
        },
        {
            'target': '§ 15 P alternativ',
            'query': 'bundfradrag udlejning hele helårsbolig platform'
        }
    ]
    
    print("SPECIFIK SØGNING EFTER MANGLENDE PARAGRAFFER")
    print("=" * 60)
    print()
    
    try:
        search_engine = SearchEngine(verbose=True)
        
        if not search_engine.test_connection():
            print("❌ Weaviate connection failed")
            return
        
        for search in searches:
            target = search['target']
            query = search['query']
            
            print(f"🔍 SØGER EFTER: {target}")
            print(f"Query: {query}")
            print("-" * 50)
            
            # Try different search methods
            for search_type in ['auto', 'semantic', 'paragraph_first']:
                print(f"\n🎯 Search type: {search_type}")
                
                chunks = search_engine.search(query, limit=3, search_type=search_type)
                
                if chunks:
                    for i, chunk in enumerate(chunks, 1):
                        paragraph = chunk.get('paragraph', 'N/A')
                        law_number = chunk.get('law_number', 'N/A')
                        search_method = chunk.get('search_method', 'N/A')
                        source_file = chunk.get('source_file', 'N/A')
                        
                        # Determine source law
                        if 'LBK nr. 55' in law_number:
                            source_law = "Kildeskatteloven"
                        elif 'LBK nr. 42' in law_number:
                            source_law = "Ligningsloven"
                        elif 'Ligningsloven' in source_file:
                            source_law = "Ligningsloven"
                        else:
                            source_law = source_file
                        
                        content = chunk.get('text', '')[:150] + "..." if len(chunk.get('text', '')) > 150 else chunk.get('text', '')
                        distance = chunk.get('distance', 0)
                        
                        print(f"  {i}. {source_law} {paragraph} (distance: {distance:.3f})")
                        print(f"     {content}")
                        
                        # Check if this is the target paragraph
                        if '§ 15 A' in paragraph and '15 A' in target:
                            print(f"     🎉 FOUND TARGET: § 15 A!")
                        elif '§ 15 P' in paragraph and '15 P' in target:
                            print(f"     🎉 FOUND TARGET: § 15 P!")
                else:
                    print(f"  Ingen resultater med {search_type}")
            
            print("\n" + "="*60 + "\n")
        
        # Direct paragraph search
        print("DIREKTE PARAGRAF SØGNING")
        print("=" * 40)
        
        for paragraph in ['§ 15 A', '§ 15 P']:
            print(f"\n🔍 Direkte søgning efter: {paragraph}")
            
            chunks = search_engine.search(paragraph, limit=5, search_type='auto')
            
            if chunks:
                print(f"Found {len(chunks)} chunks:")
                for i, chunk in enumerate(chunks, 1):
                    chunk_paragraph = chunk.get('paragraph', 'N/A')
                    source_file = chunk.get('source_file', 'N/A')
                    law_number = chunk.get('law_number', 'N/A')
                    
                    if 'LBK nr. 42' in law_number:
                        source_law = "Ligningsloven"
                    else:
                        source_law = source_file
                    
                    content = chunk.get('text', '')[:100] + "..." if len(chunk.get('text', '')) > 100 else chunk.get('text', '')
                    
                    print(f"  {i}. {source_law} {chunk_paragraph}")
                    print(f"     {content}")
                    
                    if paragraph in chunk_paragraph:
                        print(f"     🎯 EXACT MATCH for {paragraph}!")
            else:
                print(f"❌ Ingen chunks fundet for {paragraph}")
            
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_missing_paragraphs() 