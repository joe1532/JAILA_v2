#!/usr/bin/env python3
"""
Find Actual DBO Notes - Advanced Search
=======================================
Finder de faktiske noter i DBO dokumentet, ikke bare referencer
"""

import re
from pathlib import Path
from docx import Document

def analyze_dbo_content():
    """Grundig analyse af DBO indhold for at finde noter"""
    
    doc_path = "rå filer/Den nordiske dobbeltbeskatningsoverenskomst.docx"
    
    if not Path(doc_path).exists():
        print(f"❌ Dokument ikke fundet: {doc_path}")
        return
    
    print(f"🔍 DETALJERET DBO ANALYSE")
    print("=" * 50)
    
    try:
        doc = Document(doc_path)
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        
        print(f"📄 Total paragraffer: {len(paragraphs)}")
        
        # Find artikler
        artikel_pattern = re.compile(r'^Artikel\s+(\d+)', re.IGNORECASE)
        articles_found = []
        
        for i, para in enumerate(paragraphs):
            artikel_match = artikel_pattern.match(para)
            if artikel_match:
                articles_found.append({
                    'number': int(artikel_match.group(1)),
                    'text': para,
                    'index': i
                })
        
        print(f"📋 Artikler fundet: {len(articles_found)}")
        if articles_found:
            first_article = min(articles_found, key=lambda x: x['number'])
            last_article = max(articles_found, key=lambda x: x['number'])
            print(f"   Første artikel: {first_article['number']} (linje {first_article['index']})")
            print(f"   Sidste artikel: {last_article['number']} (linje {last_article['index']})")
        
        # Find potentielle note-sektioner efter artikler
        if articles_found:
            last_article_index = max(art['index'] for art in articles_found)
            note_section_start = last_article_index + 1
            
            print(f"\n📝 SØGER EFTER NOTER FRA LINJE {note_section_start}:")
            
            # Analyser paragraffer efter sidste artikel
            potential_notes = []
            
            for i in range(note_section_start, min(len(paragraphs), note_section_start + 100)):
                para = paragraphs[i]
                
                # Søg efter forskellige note-patterns
                patterns = [
                    r'^\((\d+)\)\s*(.{10,})',  # (10) fulgt af mindst 10 tegn
                    r'^(\d+)\)\s*(.{10,})',    # 10) fulgt af mindst 10 tegn  
                    r'^Note\s*\((\d+)\)',      # Note (10)
                    r'^Kommentar.*(\d+)',      # Kommentar 10
                    r'^Til artikel\s*(\d+)',   # Til artikel 10
                ]
                
                for pattern in patterns:
                    match = re.match(pattern, para, re.IGNORECASE | re.DOTALL)
                    if match:
                        note_num = match.group(1)
                        note_text = match.group(2) if len(match.groups()) > 1 else para
                        
                        word_count = len(para.split())
                        token_estimate = word_count * 1.3
                        
                        potential_notes.append({
                            'number': note_num,
                            'pattern': pattern,
                            'word_count': word_count,
                            'token_estimate': token_estimate,
                            'text_preview': para[:300] + "..." if len(para) > 300 else para,
                            'line_index': i,
                            'is_long': token_estimate > 300
                        })
                        break
            
            print(f"   🎯 Potentielle noter fundet: {len(potential_notes)}")
            
            for note in potential_notes:
                status = "⚠️ LONG" if note['is_long'] else "✅ SHORT"
                print(f"   Note ({note['number']}): {note['word_count']} ord, ~{note['token_estimate']:.0f} tokens [{status}]")
                print(f"     Pattern: {note['pattern']}")
                print(f"     Preview: {note['text_preview'][:150]}...")
                print()
            
            # Søg specifikt efter note (10)
            print(f"\n🎯 SØGER SPECIFIKT EFTER NOTE (10):")
            
            note_10_candidates = []
            for i, para in enumerate(paragraphs):
                if "10" in para and len(para) > 100:  # Mindst 100 tegn
                    # Check om det kunne være note 10
                    if any(pattern in para.lower() for pattern in ["artikel 10", "udbytte", "dividend", "procent"]):
                        word_count = len(para.split())
                        token_estimate = word_count * 1.3
                        
                        note_10_candidates.append({
                            'word_count': word_count,
                            'token_estimate': token_estimate,
                            'line_index': i,
                            'text_preview': para[:500] + "..." if len(para) > 500 else para
                        })
            
            if note_10_candidates:
                print(f"   🔍 Potentielle note (10) kandidater: {len(note_10_candidates)}")
                for i, candidate in enumerate(note_10_candidates):
                    status = "🚨 VERY LONG" if candidate['token_estimate'] > 800 else "⚠️ LONG" if candidate['token_estimate'] > 300 else "✅ SHORT"
                    print(f"   Kandidat {i+1}: {candidate['word_count']} ord (~{candidate['token_estimate']:.0f} tokens) [{status}]")
                    print(f"     Linje: {candidate['line_index']}")
                    print(f"     Preview: {candidate['text_preview'][:200]}...")
                    print()
            else:
                print("   ❌ Ingen note (10) kandidater fundet")
        
        # Søg i hele dokumentet efter lange paragraffer
        print(f"\n📏 LANGE PARAGRAFFER I HELE DOKUMENTET:")
        long_paragraphs = []
        
        for i, para in enumerate(paragraphs):
            word_count = len(para.split())
            token_estimate = word_count * 1.3
            
            if token_estimate > 300:  # Lange paragraffer
                long_paragraphs.append({
                    'line_index': i,
                    'word_count': word_count,
                    'token_estimate': token_estimate,
                    'text_preview': para[:200] + "..." if len(para) > 200 else para
                })
        
        print(f"   📊 Lange paragraffer (>300 tokens): {len(long_paragraphs)}")
        
        for i, para in enumerate(long_paragraphs[:10]):  # Top 10
            status = "🚨 VERY LONG" if para['token_estimate'] > 800 else "⚠️ LONG"
            print(f"   #{i+1}: Linje {para['line_index']}, {para['word_count']} ord (~{para['token_estimate']:.0f} tokens) [{status}]")
            print(f"        Preview: {para['text_preview'][:150]}...")
            print()
        
        return {
            'articles': len(articles_found),
            'potential_notes': len(potential_notes) if 'potential_notes' in locals() else 0,
            'long_paragraphs': len(long_paragraphs),
            'note_10_candidates': len(note_10_candidates) if 'note_10_candidates' in locals() else 0
        }
        
    except Exception as e:
        print(f"❌ Fejl: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    analyze_dbo_content() 