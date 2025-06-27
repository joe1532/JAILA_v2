#!/usr/bin/env python3
"""
Find Specific Note (10) in DBO
===============================
Søger specifikt efter note (10) og måler dens faktiske længde
"""

from docx import Document
import re

def find_note_10():
    """Find specifikt note (10) i DBO dokumentet"""
    
    print("🔍 SEARCHING FOR NOTE (10) SPECIFICALLY")
    print("=" * 50)
    
    try:
        doc = Document("Den nordiske dobbeltbeskatningsoverenskomst.docx")
        
        # Hent alle paragraffer
        all_text = []
        for i, paragraph in enumerate(doc.paragraphs):
            text = paragraph.text.strip()
            if text:
                all_text.append({
                    'index': i,
                    'text': text,
                    'length': len(text),
                    'word_count': len(text.split()),
                    'token_estimate': len(text.split()) * 1.3
                })
        
        print(f"📄 Total paragraphs: {len(all_text)}")
        
        # Find artikel 10 reference
        artikel_10_found = False
        artikel_10_index = None
        
        for para in all_text:
            if re.search(r'artikel\s+10.*\(10\)', para['text'], re.IGNORECASE):
                print(f"📋 Found Artikel 10 reference at index {para['index']}:")
                print(f"    {para['text']}")
                artikel_10_found = True
                artikel_10_index = para['index']
                break
        
        if not artikel_10_found:
            print("❌ Artikel 10 reference with (10) not found")
            # Søg bare efter artikel 10
            for para in all_text:
                if re.search(r'artikel\s+10', para['text'], re.IGNORECASE):
                    print(f"📋 Found Artikel 10 (without note ref) at index {para['index']}:")
                    print(f"    {para['text']}")
                    artikel_10_index = para['index']
                    break
        
        # Nu søg efter note (10) indhold
        note_10_candidates = []
        
        # Metode 1: Søg efter (10) i begyndelsen af paragraffer
        for para in all_text:
            if re.match(r'^\(10\)', para['text']):
                note_10_candidates.append({
                    'method': 'DIRECT_PAREN',
                    'index': para['index'],
                    'text': para['text'],
                    'length': para['length'],
                    'word_count': para['word_count'],
                    'token_estimate': para['token_estimate']
                })
        
        # Metode 2: Søg efter lange paragraffer der refererer til artikel 10
        for para in all_text:
            if ('artikel 10' in para['text'].lower() and 
                para['word_count'] > 50 and
                para['index'] not in [c['index'] for c in note_10_candidates]):
                
                note_10_candidates.append({
                    'method': 'ARTIKEL_10_REF',
                    'index': para['index'],
                    'text': para['text'],
                    'length': para['length'],
                    'word_count': para['word_count'],
                    'token_estimate': para['token_estimate']
                })
        
        # Metode 3: Søg efter store paragraffer i nærheden af artikel 10
        if artikel_10_index:
            search_start = artikel_10_index + 1
            search_end = min(len(all_text), artikel_10_index + 100)
            
            for i in range(search_start, search_end):
                para = all_text[i]
                if (para['word_count'] > 100 and  # Store paragraffer
                    para['index'] not in [c['index'] for c in note_10_candidates]):
                    
                    note_10_candidates.append({
                        'method': 'LARGE_NEAR_ARTIKEL10',
                        'index': para['index'],
                        'text': para['text'],
                        'length': para['length'],
                        'word_count': para['word_count'],
                        'token_estimate': para['token_estimate'],
                        'distance_from_artikel': i - artikel_10_index
                    })
        
        print(f"\n📝 NOTE (10) CANDIDATES FOUND: {len(note_10_candidates)}")
        
        for i, candidate in enumerate(note_10_candidates):
            print(f"\n   Candidate {i+1} ({candidate['method']}):")
            print(f"     Index: {candidate['index']}")
            print(f"     Length: {candidate['word_count']} words (~{candidate['token_estimate']:.0f} tokens)")
            print(f"     Text preview: {candidate['text'][:200]}...")
            
            if candidate['method'] == 'LARGE_NEAR_ARTIKEL10':
                print(f"     Distance from Artikel 10: {candidate.get('distance_from_artikel', 'N/A')} paragraphs")
        
        # Find den mest sandsynlige note (10)
        if note_10_candidates:
            # Prioriter direct paren matches først
            direct_matches = [c for c in note_10_candidates if c['method'] == 'DIRECT_PAREN']
            
            if direct_matches:
                best_candidate = direct_matches[0]
                print(f"\n🎯 MOST LIKELY NOTE (10) - Direct (10) match:")
            else:
                # Sortér efter størrelse og find den største
                best_candidate = max(note_10_candidates, key=lambda x: x['word_count'])
                print(f"\n🎯 MOST LIKELY NOTE (10) - Largest candidate:")
            
            print(f"     Method: {best_candidate['method']}")
            print(f"     Index: {best_candidate['index']}")
            print(f"     Word count: {best_candidate['word_count']}")
            print(f"     Token estimate: {best_candidate['token_estimate']:.0f}")
            print(f"     Character length: {best_candidate['length']}")
            
            print(f"\n📄 FULL TEXT OF NOTE (10):")
            print("=" * 60)
            print(best_candidate['text'])
            print("=" * 60)
            
            # RAG analysis
            print(f"\n💡 RAG ANALYSIS FOR NOTE (10):")
            if best_candidate['token_estimate'] > 1000:
                print(f"   ⚠️  VERY LONG: {best_candidate['token_estimate']:.0f} tokens - likely to cause RAG issues")
                print(f"   📋 RECOMMENDATION: Split into multiple chunks or summarize")
            elif best_candidate['token_estimate'] > 500:
                print(f"   ⚡ LONG: {best_candidate['token_estimate']:.0f} tokens - monitor RAG performance")
                print(f"   📋 RECOMMENDATION: Consider chunking strategy")
            else:
                print(f"   ✅ MANAGEABLE: {best_candidate['token_estimate']:.0f} tokens - acceptable for RAG")
        else:
            print("❌ No note (10) candidates found")
        
        return note_10_candidates
        
    except Exception as e:
        print(f"❌ Error finding note (10): {e}")
        import traceback
        traceback.print_exc()
        return []

if __name__ == "__main__":
    find_note_10() 