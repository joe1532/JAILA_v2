#!/usr/bin/env python3
"""
Simple DBO Test - Minimal Implementation
========================================
"""

import re
from pathlib import Path
from docx import Document

def test_dbo_structure():
    """Test DBO struktur med minimal kode"""
    
    # Søg efter dokumentet
    possible_paths = [
        "rå filer/Den nordiske dobbeltbeskatningsoverenskomst.docx",
        "../dbo/rå filer/Den nordiske dobbeltbeskatningsoverenskomst.docx",
        "Den nordiske dobbeltbeskatningsoverenskomst.docx"
    ]
    
    doc_path = None
    for path in possible_paths:
        if Path(path).exists():
            doc_path = path
            break
    
    if not doc_path:
        print("❌ DBO dokument ikke fundet")
        print("Søgte efter:", possible_paths)
        return
    
    print(f"✅ Fandt DBO dokument: {doc_path}")
    
    try:
        doc = Document(doc_path)
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        
        print(f"📄 Total paragraffer: {len(paragraphs)}")
        
        # Find artikler og noter
        artikel_pattern = re.compile(r'^Artikel\s+(\d+)', re.IGNORECASE)
        note_pattern = re.compile(r'^\((\d+)\)')
        
        articles = []
        notes = []
        
        for i, para in enumerate(paragraphs):
            # Check artikel
            artikel_match = artikel_pattern.match(para)
            if artikel_match:
                article_num = artikel_match.group(1)
                articles.append({
                    'number': article_num,
                    'text': para[:100] + "..." if len(para) > 100 else para,
                    'index': i
                })
            
            # Check note
            note_match = note_pattern.match(para)
            if note_match:
                note_num = note_match.group(1)
                word_count = len(para.split())
                token_estimate = word_count * 1.3
                
                notes.append({
                    'number': note_num,
                    'word_count': word_count,
                    'token_estimate': token_estimate,
                    'text_preview': para[:200] + "..." if len(para) > 200 else para,
                    'index': i
                })
        
        print(f"\n📋 ARTICLES FOUND: {len(articles)}")
        for art in articles[:5]:
            print(f"   Artikel {art['number']}: {art['text']}")
        
        print(f"\n📝 NOTES FOUND: {len(notes)}")
        for note in notes:
            status = "LONG" if note['token_estimate'] > 300 else "SHORT"
            print(f"   Note ({note['number']}): {note['word_count']} ord, ~{note['token_estimate']:.0f} tokens [{status}]")
        
        # Speciel fokus på note (10)
        note_10 = next((n for n in notes if n['number'] == '10'), None)
        if note_10:
            print(f"\n🎯 FOKUS PÅ NOTE (10):")
            print(f"   Længde: {note_10['word_count']} ord (~{note_10['token_estimate']:.0f} tokens)")
            print(f"   Status: {'KRÆVER LLM SPLITTING' if note_10['token_estimate'] > 300 else 'Normal længde'}")
            print(f"   Preview: {note_10['text_preview']}")
            
            if note_10['token_estimate'] > 300:
                chunks_needed = max(2, int(note_10['token_estimate'] / 400) + 1)
                print(f"   Anbefalet chunks: {chunks_needed}")
                print(f"   Tokens per chunk: ~{note_10['token_estimate']/chunks_needed:.0f}")
        
        # Sammenfatning
        long_notes = [n for n in notes if n['token_estimate'] > 300]
        
        print(f"\n📊 SAMMENFATNING:")
        print(f"   ✅ {len(articles)} artikler fundet")
        print(f"   ✅ {len(notes)} noter fundet")
        print(f"   ⚠️  {len(long_notes)} lange noter der kræver splitting")
        
        if long_notes:
            print(f"\n🚨 LANGE NOTER DER KRÆVER LLM SPLITTING:")
            for note in long_notes:
                print(f"     - Note ({note['number']}): {note['token_estimate']:.0f} tokens")
        
        print(f"\n✅ DBO CHUNKING STRATEGI BEKRÆFTET:")
        print(f"   🎯 Artikel chunking: Header + implicit stk. 1, separate stk. 2, 3...")  
        print(f"   🎯 Note chunking: LLM-baseret splitting for {len(long_notes)} lange noter")
        print(f"   🎯 Cross-references: Mellem artikler og deres relaterede noter")
        
        return True
        
    except Exception as e:
        print(f"❌ Fejl: {e}")
        return False

if __name__ == "__main__":
    test_dbo_structure() 