#!/usr/bin/env python3
"""
DBO Note Length Analysis
========================
Mål faktiske note-længder for at vurdere chunking implications
"""

from docx import Document
import re
import statistics

def measure_note_lengths():
    """Mål faktiske note-længder i DBO dokumentet"""
    
    print("📏 DBO NOTE LENGTH ANALYSIS")
    print("=" * 50)
    
    try:
        doc = Document("Den nordiske dobbeltbeskatningsoverenskomst.docx")
        
        # Find potentielle noter ved at søge efter (X) pattern og lange tekststykker
        all_paragraphs = []
        for i, paragraph in enumerate(doc.paragraphs):
            text = paragraph.text.strip()
            if text:
                all_paragraphs.append({
                    'index': i,
                    'text': text,
                    'length': len(text),
                    'word_count': len(text.split()),
                    'token_estimate': len(text.split()) * 1.3  # Rough token estimate
                })
        
        # Find noter - søg efter (nummer) i teksten og saml relateret tekst
        note_references = []
        note_contents = []
        
        # Find note-references i hovedtekst (artikel headers med (X))
        artikel_pattern = re.compile(r'Artikel\s+(\d+).*?\((\d+)\)', re.IGNORECASE)
        
        for para in all_paragraphs:
            match = artikel_pattern.search(para['text'])
            if match:
                artikel_num = match.group(1)
                note_num = match.group(2)
                note_references.append({
                    'artikel': artikel_num,
                    'note_num': note_num,
                    'paragraph_index': para['index']
                })
        
        print(f"📋 FOUND NOTE REFERENCES:")
        print(f"   Articles with note references: {len(note_references)}")
        for ref in note_references[:10]:
            print(f"   Artikel {ref['artikel']} -> Note ({ref['note_num']})")
        
        # Nu søg efter faktiske noter i slutningen af dokumentet
        # Noter starter typisk efter hovedindholdet
        
        # Find hvor hovedartiklerne slutter (typisk omkring artikel 30+)
        main_content_end = 0
        for i, para in enumerate(all_paragraphs):
            if re.match(r'Artikel\s+3[0-9]', para['text'], re.IGNORECASE):
                main_content_end = i + 10  # Give some buffer
        
        print(f"\n🔍 SEARCHING FOR NOTES AFTER PARAGRAPH {main_content_end}")
        
        # Søg efter note-mønstre i den sidste del af dokumentet
        potential_notes = []
        note_patterns = [
            (r'^\((\d+)\)\s*(.{50,})', 'PAREN_NOTE'),  # (1) Lange noter
            (r'^Ad artikel\s+(\d+)', 'PROTOCOL_NOTE'),  # Protocol noter
            (r'^(\d+)\)\s*(.{50,})', 'NUM_NOTE'),  # 1) Lange noter - men kun hvis de er lange
        ]
        
        for para in all_paragraphs[main_content_end:]:
            for pattern, note_type in note_patterns:
                match = re.match(pattern, para['text'], re.MULTILINE | re.DOTALL)
                if match:
                    potential_notes.append({
                        'type': note_type,
                        'text': para['text'],
                        'length': para['length'],
                        'word_count': para['word_count'],
                        'token_estimate': para['token_estimate'],
                        'note_number': match.group(1) if match.group(1).isdigit() else 'N/A'
                    })
                    break
        
        print(f"\n📝 POTENTIAL NOTES FOUND: {len(potential_notes)}")
        
        if potential_notes:
            lengths = [note['length'] for note in potential_notes]
            word_counts = [note['word_count'] for note in potential_notes]
            token_estimates = [note['token_estimate'] for note in potential_notes]
            
            print(f"\n📊 NOTE LENGTH STATISTICS:")
            print(f"   Total notes analyzed: {len(potential_notes)}")
            print(f"   Character lengths:")
            print(f"     Min: {min(lengths)} chars")
            print(f"     Max: {max(lengths)} chars") 
            print(f"     Average: {statistics.mean(lengths):.0f} chars")
            print(f"     Median: {statistics.median(lengths):.0f} chars")
            
            print(f"   Word counts:")
            print(f"     Min: {min(word_counts)} words")
            print(f"     Max: {max(word_counts)} words")
            print(f"     Average: {statistics.mean(word_counts):.0f} words")
            print(f"     Median: {statistics.median(word_counts):.0f} words")
            
            print(f"   Estimated tokens:")
            print(f"     Min: {min(token_estimates):.0f} tokens")
            print(f"     Max: {max(token_estimates):.0f} tokens")
            print(f"     Average: {statistics.mean(token_estimates):.0f} tokens")
            print(f"     Median: {statistics.median(token_estimates):.0f} tokens")
            
            # Kategoriser noter efter størrelse
            short_notes = [n for n in potential_notes if n['token_estimate'] < 200]
            medium_notes = [n for n in potential_notes if 200 <= n['token_estimate'] < 500]
            long_notes = [n for n in potential_notes if 500 <= n['token_estimate'] < 1000]
            very_long_notes = [n for n in potential_notes if n['token_estimate'] >= 1000]
            
            print(f"\n📏 NOTE SIZE CATEGORIES:")
            print(f"   Short notes (<200 tokens): {len(short_notes)}")
            print(f"   Medium notes (200-500 tokens): {len(medium_notes)}")
            print(f"   Long notes (500-1000 tokens): {len(long_notes)}")
            print(f"   Very long notes (>1000 tokens): {len(very_long_notes)}")
            
            # Vis eksempler på de længste noter
            print(f"\n📄 LONGEST NOTES EXAMPLES:")
            sorted_notes = sorted(potential_notes, key=lambda x: x['length'], reverse=True)
            for i, note in enumerate(sorted_notes[:3]):
                print(f"   Note {i+1} ({note['token_estimate']:.0f} tokens):")
                print(f"     {note['text'][:200]}...")
                print()
            
            # RAG implications
            print(f"💡 RAG SYSTEM IMPLICATIONS:")
            
            very_long_count = len(very_long_notes)
            total_count = len(potential_notes)
            
            if very_long_count > total_count * 0.2:  # More than 20% are very long
                print(f"   ⚠️  HIGH RISK: {very_long_count}/{total_count} notes are >1000 tokens")
                print(f"   📋 RECOMMENDATION: Consider note splitting or summarization")
            elif long_notes or very_long_notes:
                print(f"   ⚡ MEDIUM RISK: {len(long_notes + very_long_notes)} notes are >500 tokens") 
                print(f"   📋 RECOMMENDATION: Monitor retrieval quality, consider hybrid approach")
            else:
                print(f"   ✅ LOW RISK: Most notes are reasonable length for RAG")
                
            print(f"\n🎯 CHUNKING RECOMMENDATIONS:")
            if very_long_notes:
                print(f"   1. HYBRID APPROACH: Keep full notes + create focused excerpts")
                print(f"   2. LLM SUMMARIZATION: Generate summaries for very long notes")
                print(f"   3. INTELLIGENT SPLITTING: Use LLM to identify logical break points")
            else:
                print(f"   1. SINGLE CHUNK: Most notes are manageable as single chunks")
                print(f"   2. PRESERVE CONTEXT: Keep juridical coherence intact")
        
        return potential_notes
        
    except Exception as e:
        print(f"❌ Error measuring note lengths: {e}")
        import traceback
        traceback.print_exc()
        return []

if __name__ == "__main__":
    measure_note_lengths() 