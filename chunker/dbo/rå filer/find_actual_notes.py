#!/usr/bin/env python3
"""
Find Actual DBO Notes
=====================
Forbedret søgning efter faktiske noter i DBO dokumentet
"""

from docx import Document
import re

def find_actual_notes():
    """Find og analyser de faktiske noter i DBO dokumentet"""
    
    print("🔍 FINDING ACTUAL DBO NOTES")
    print("=" * 50)
    
    try:
        doc = Document("Den nordiske dobbeltbeskatningsoverenskomst.docx")
        
        # Hent alle paragraffer
        all_paragraphs = []
        for i, paragraph in enumerate(doc.paragraphs):
            text = paragraph.text.strip()
            if text:
                all_paragraphs.append({
                    'index': i,
                    'text': text,
                    'length': len(text),
                    'word_count': len(text.split())
                })
        
        print(f"📄 Total paragraphs: {len(all_paragraphs)}")
        
        # Find note references i artikler
        note_refs_in_articles = []
        for para in all_paragraphs:
            # Søg efter (nummer) references i artikel headers
            matches = re.findall(r'\((\d+)\)', para['text'])
            if matches and 'artikel' in para['text'].lower():
                for match in matches:
                    note_refs_in_articles.append({
                        'article_index': para['index'],
                        'article_text': para['text'][:100] + "...",
                        'note_number': match
                    })
        
        print(f"📋 Note references found in articles: {len(note_refs_in_articles)}")
        for ref in note_refs_in_articles[:5]:
            print(f"   Note ({ref['note_number']}) in: {ref['article_text']}")
        
        # Søg efter faktiske noter - prøv forskellige patterns
        potential_notes = []
        
        # Pattern 1: (nummer) i begyndelsen af en paragraf
        for para in all_paragraphs:
            match = re.match(r'^\((\d+)\)\s*(.+)', para['text'], re.DOTALL)
            if match:
                note_num = match.group(1)
                note_text = match.group(2).strip()
                potential_notes.append({
                    'type': 'PAREN_NOTE',
                    'note_number': note_num,
                    'text': para['text'],
                    'length': para['length'],
                    'word_count': para['word_count'],
                    'index': para['index']
                })
        
        # Pattern 2: "Ad artikel" references (protocol notes)
        for para in all_paragraphs:
            if re.match(r'^Ad artikel\s+\d+', para['text'], re.IGNORECASE):
                potential_notes.append({
                    'type': 'PROTOCOL_NOTE',
                    'note_number': 'N/A',
                    'text': para['text'],
                    'length': para['length'],
                    'word_count': para['word_count'],
                    'index': para['index']
                })
        
        # Pattern 3: Lange paragraffer der følger efter artikel-reference med note nummer
        for i, ref in enumerate(note_refs_in_articles):
            article_index = ref['article_index']
            note_number = ref['note_number']
            
            # Søg i de næste 50 paragraffer efter denne artikel
            search_start = article_index + 1
            search_end = min(len(all_paragraphs), article_index + 50)
            
            for j in range(search_start, search_end):
                para = all_paragraphs[j]
                # Hvis paragraffen indeholder note-nummeret og er lang nok
                if (f"({note_number})" in para['text'] or 
                    re.search(rf'\b{note_number}\b', para['text'])) and para['word_count'] > 30:
                    
                    potential_notes.append({
                        'type': 'REFERENCED_NOTE',
                        'note_number': note_number,
                        'text': para['text'],
                        'length': para['length'],
                        'word_count': para['word_count'],
                        'index': para['index'],
                        'related_article_index': article_index
                    })
                    break
        
        # Pattern 4: Søg efter lange tekster der indeholder "til artikel" eller lignende
        for para in all_paragraphs:
            if (('til artikel' in para['text'].lower() or 
                 'artikel' in para['text'].lower()) and 
                para['word_count'] > 50 and
                para['index'] not in [n['index'] for n in potential_notes]):
                
                potential_notes.append({
                    'type': 'COMMENTARY_NOTE',
                    'note_number': 'N/A',
                    'text': para['text'],
                    'length': para['length'],
                    'word_count': para['word_count'],
                    'index': para['index']
                })
        
        print(f"\n📝 POTENTIAL NOTES FOUND: {len(potential_notes)}")
        
        # Kategoriser efter type
        by_type = {}
        for note in potential_notes:
            note_type = note['type']
            if note_type not in by_type:
                by_type[note_type] = []
            by_type[note_type].append(note)
        
        for note_type, notes in by_type.items():
            print(f"   {note_type}: {len(notes)} notes")
        
        if potential_notes:
            # Beregn statistikker
            lengths = [note['length'] for note in potential_notes]
            word_counts = [note['word_count'] for note in potential_notes]
            token_estimates = [wc * 1.3 for wc in word_counts]
            
            print(f"\n📊 NOTE STATISTICS:")
            print(f"   Character lengths: {min(lengths)} - {max(lengths)} (avg: {sum(lengths)/len(lengths):.0f})")
            print(f"   Word counts: {min(word_counts)} - {max(word_counts)} (avg: {sum(word_counts)/len(word_counts):.0f})")
            print(f"   Token estimates: {min(token_estimates):.0f} - {max(token_estimates):.0f} (avg: {sum(token_estimates)/len(token_estimates):.0f})")
            
            # Vis eksempler
            print(f"\n📄 NOTE EXAMPLES:")
            for i, note in enumerate(potential_notes[:3]):
                print(f"\n   Note {i+1} ({note['type']}, {note['word_count']} words):")
                print(f"     {note['text'][:200]}...")
            
            # RAG implications baseret på længder
            long_notes = [n for n in potential_notes if n['word_count'] * 1.3 > 500]
            very_long_notes = [n for n in potential_notes if n['word_count'] * 1.3 > 1000]
            
            print(f"\n💡 RAG IMPLICATIONS:")
            print(f"   Total notes: {len(potential_notes)}")
            print(f"   Long notes (>500 tokens): {len(long_notes)}")
            print(f"   Very long notes (>1000 tokens): {len(very_long_notes)}")
            
            if very_long_notes:
                print(f"   ⚠️  CONCERN: {len(very_long_notes)} very long notes may impact RAG performance")
                print(f"   💡 RECOMMENDATION: Consider chunking strategy for long notes")
            elif long_notes:
                print(f"   ⚡ MODERATE: {len(long_notes)} long notes should be monitored")
                print(f"   💡 RECOMMENDATION: Test retrieval quality with current approach")
            else:
                print(f"   ✅ GOOD: Most notes are reasonable length for RAG")
        else:
            print("❌ No notes found - may need to adjust search patterns")
            
            # Manual inspection af store paragraffer
            print("\n🔍 MANUAL INSPECTION - LARGEST PARAGRAPHS:")
            large_paras = sorted(all_paragraphs, key=lambda x: x['word_count'], reverse=True)[:10]
            for i, para in enumerate(large_paras):
                print(f"   {i+1}. Index {para['index']}: {para['word_count']} words")
                print(f"      {para['text'][:150]}...")
                print()
        
        return potential_notes
        
    except Exception as e:
        print(f"❌ Error finding notes: {e}")
        import traceback
        traceback.print_exc()
        return []

if __name__ == "__main__":
    find_actual_notes() 