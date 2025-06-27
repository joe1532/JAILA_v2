#!/usr/bin/env python3
"""
DBO Note Structure Analysis
===========================
Analyser note-strukturen i den nordiske DBO for at forstå hvordan noter skal chunkes
"""

from docx import Document
import re

def analyze_dbo_notes():
    """Analyser note-strukturen i DBO dokumentet"""
    
    print("📝 DBO NOTE STRUCTURE ANALYSIS")
    print("=" * 50)
    
    try:
        doc = Document("Den nordiske dobbeltbeskatningsoverenskomst.docx")
        
        # Find noter - de har typisk (1), (2) osv i begyndelsen
        note_pattern = re.compile(r'^\((\d+)\)\s*(.+)', re.MULTILINE | re.DOTALL)
        article_pattern = re.compile(r'Artikel\s+(\d+)', re.IGNORECASE)
        
        # Samlet tekst for at finde noter
        full_text = '\n'.join([p.text for p in doc.paragraphs if p.text.strip()])
        
        # Find alle noter
        notes = []
        current_article = None
        
        for i, paragraph in enumerate(doc.paragraphs):
            text = paragraph.text.strip()
            if not text:
                continue
                
            # Spor hvilken artikel vi er i
            article_match = article_pattern.match(text)
            if article_match:
                current_article = article_match.group(1)
                continue
                
            # Check for note pattern
            note_match = note_pattern.match(text)
            if note_match:
                note_number = note_match.group(1)
                note_text = note_match.group(2).strip()
                
                notes.append({
                    'number': note_number,
                    'text': note_text,
                    'full_text': text,
                    'related_article': current_article,
                    'paragraph_index': i,
                    'length': len(text)
                })
        
        print(f"📊 NOTE STATISTICS:")
        print(f"   Total notes found: {len(notes)}")
        
        if notes:
            note_lengths = [note['length'] for note in notes]
            print(f"   Average note length: {sum(note_lengths)/len(note_lengths):.0f} characters")
            print(f"   Shortest note: {min(note_lengths)} characters")
            print(f"   Longest note: {max(note_lengths)} characters")
        
        print(f"\n📄 FIRST 10 NOTES:")
        for i, note in enumerate(notes[:10]):
            print(f"   Note ({note['number']}) [Artikel {note['related_article']}]:")
            print(f"     {note['text'][:100]}...")
            print()
        
        # Analyser note-indhold for patterns
        note_texts = [note['text'] for note in notes]
        combined_note_text = ' '.join(note_texts).lower()
        
        # Find hyppige ord/fraser i noter
        common_note_terms = [
            'stk', 'artikel', 'overenskomst', 'bestemmelse', 'person', 
            'indkomst', 'skat', 'omfatter', 'gælder', 'anvendelse',
            'selskab', 'stat', 'udbytte', 'renter'
        ]
        
        print(f"🎯 NOTE CONTENT ANALYSIS:")
        for term in common_note_terms:
            count = combined_note_text.count(term)
            print(f"   {term}: {count}")
        
        # Find henvisnings-mønstre i noter
        reference_patterns = [
            r'stk\.\s*\d+', r'artikel\s+\d+', r'litra\s+[a-z]',
            r'punkt\s+\d+', r'nr\.\s*\d+'
        ]
        
        all_references = []
        for pattern in reference_patterns:
            refs = re.findall(pattern, combined_note_text, re.IGNORECASE)
            all_references.extend(refs)
        
        print(f"\n🔗 REFERENCES IN NOTES:")
        print(f"   Total references: {len(all_references)}")
        
        from collections import Counter
        ref_counts = Counter(all_references)
        for ref, count in ref_counts.most_common(10):
            print(f"   {ref}: {count}")
        
        # Analyser note-længder og struktur
        print(f"\n📏 NOTE STRUCTURE PATTERNS:")
        
        # Kategoriser noter efter længde
        short_notes = [n for n in notes if n['length'] < 200]
        medium_notes = [n for n in notes if 200 <= n['length'] < 500]
        long_notes = [n for n in notes if n['length'] >= 500]
        
        print(f"   Short notes (<200 chars): {len(short_notes)}")
        print(f"   Medium notes (200-500 chars): {len(medium_notes)}")
        print(f"   Long notes (>500 chars): {len(long_notes)}")
        
        # Analyser om noter har intern struktur
        structured_notes = 0
        for note in notes:
            if re.search(r'(stk\.\s*\d+|litra\s+[a-z]|\d+\))', note['text'], re.IGNORECASE):
                structured_notes += 1
        
        print(f"   Notes with internal structure: {structured_notes}/{len(notes)}")
        
        print(f"\n💡 NOTE CHUNKING RECOMMENDATIONS:")
        print(f"   1. Each note should be a separate chunk")
        print(f"   2. Notes should reference their parent article")
        print(f"   3. Note chunks should preserve internal structure (stk, litra)")
        print(f"   4. Cross-references within notes should be tagged")
        print(f"   5. Notes are self-contained explanatory content")
        
        return notes
        
    except Exception as e:
        print(f"❌ Error analyzing notes: {e}")
        import traceback
        traceback.print_exc()
        return []

if __name__ == "__main__":
    analyze_dbo_notes() 