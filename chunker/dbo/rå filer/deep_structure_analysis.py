#!/usr/bin/env python3
"""
Deep DBO Structure Analysis
===========================
Detaljeret analyse af artikel- og note-struktur for chunking strategi
"""

from docx import Document
import re

def deep_structure_analysis():
    """Detaljeret analyse af DBO struktur"""
    
    print("🔍 DEEP DBO STRUCTURE ANALYSIS")
    print("=" * 50)
    
    try:
        doc = Document("Den nordiske dobbeltbeskatningsoverenskomst.docx")
        
        # Analyser alle paragraffer i detaljer
        all_paragraphs = []
        for i, paragraph in enumerate(doc.paragraphs):
            text = paragraph.text.strip()
            if text:
                all_paragraphs.append({
                    'index': i,
                    'text': text,
                    'length': len(text)
                })
        
        print(f"📊 BASIC STATS:")
        print(f"   Total paragraphs with text: {len(all_paragraphs)}")
        
        # Vis første 50 paragraffer med deres struktur
        print(f"\n📄 FIRST 50 PARAGRAPHS WITH STRUCTURE:")
        for i, para in enumerate(all_paragraphs[:50]):
            text = para['text']
            
            # Identify structure type
            structure_type = "UNKNOWN"
            if re.match(r'Artikel\s+\d+', text, re.IGNORECASE):
                structure_type = "ARTIKEL_HEADER"
            elif re.match(r'Stk\.\s*\d+', text, re.IGNORECASE):
                structure_type = "STYKKE"
            elif re.match(r'^\((\d+)\)', text):
                structure_type = "NOTE"
            elif re.match(r'^[a-z]\)', text, re.IGNORECASE):
                structure_type = "LITRA"
            elif re.match(r'^\d+\)', text):
                structure_type = "NUMBER"
            elif text.isupper() and len(text) < 100:
                structure_type = "SECTION_HEADER"
            elif text.startswith("PROTOKOL"):
                structure_type = "PROTOKOL"
            else:
                structure_type = "CONTENT"
            
            print(f"   {i+1:3d}. [{structure_type:15s}] {text[:80]}...")
        
        # Vis sidste 30 paragraffer (ofte indeholder noter)
        print(f"\n📄 LAST 30 PARAGRAPHS (Often contain notes):")
        for i, para in enumerate(all_paragraphs[-30:]):
            text = para['text']
            
            # Identify structure type
            structure_type = "UNKNOWN"
            if re.match(r'^\((\d+)\)', text):
                structure_type = "NOTE"
            elif re.match(r'Artikel\s+\d+', text, re.IGNORECASE):
                structure_type = "ARTIKEL_HEADER"
            elif re.match(r'Stk\.\s*\d+', text, re.IGNORECASE):
                structure_type = "STYKKE"
            elif text.startswith("Ad artikel"):
                structure_type = "PROTOKOL_NOTE"
            else:
                structure_type = "CONTENT"
            
            idx = len(all_paragraphs) - 30 + i + 1
            print(f"   {idx:3d}. [{structure_type:15s}] {text[:80]}...")
        
        # Find potentielle noter med forskellige mønstre
        potential_notes = []
        note_patterns = [
            r'^\((\d+)\)',  # (1), (2) osv.
            r'^Ad artikel\s+(\d+)',  # Protocol notes
            r'^\d+\)\s+',  # 1), 2) osv.
            r'^Note:',  # Explicit notes
            r'^\*\)',  # Special notes
        ]
        
        for para in all_paragraphs:
            text = para['text']
            for pattern in note_patterns:
                if re.match(pattern, text, re.IGNORECASE):
                    potential_notes.append({
                        'text': text,
                        'pattern': pattern,
                        'index': para['index']
                    })
                    break
        
        print(f"\n📝 POTENTIAL NOTES FOUND:")
        print(f"   Total potential notes: {len(potential_notes)}")
        
        for note in potential_notes[:10]:
            print(f"   Pattern: {note['pattern']}")
            print(f"   Text: {note['text'][:100]}...")
            print()
        
        # Søg efter specifikke artikel eksempler for chunking strategi
        print(f"\n🎯 ARTIKEL CHUNKING EXAMPLES:")
        
        # Find Artikel 1 og dens stykker
        artikel_1_found = False
        current_artikel = None
        artikel_content = []
        
        for para in all_paragraphs:
            text = para['text']
            
            # Check for artikel header
            artikel_match = re.match(r'Artikel\s+(\d+)', text, re.IGNORECASE)
            if artikel_match:
                if current_artikel and artikel_content:
                    # Print previous artikel
                    if current_artikel == "1":
                        print(f"\n   ARTIKEL {current_artikel} STRUCTURE:")
                        for i, content in enumerate(artikel_content):
                            print(f"     {i+1}. {content[:80]}...")
                        
                        # Demonstrate chunking strategy
                        print(f"\n   CHUNKING STRATEGY FOR ARTIKEL {current_artikel}:")
                        
                        # First chunk: Header + content until stk. 2
                        first_chunk_content = []
                        for content in artikel_content:
                            first_chunk_content.append(content)
                            if re.match(r'Stk\.\s*2', content, re.IGNORECASE):
                                break
                        
                        print(f"   CHUNK 1 (Artikel {current_artikel}, stk. 1):")
                        for content in first_chunk_content:
                            print(f"     {content[:60]}...")
                        
                        # Additional chunks for each subsequent stk.
                        remaining_content = artikel_content[len(first_chunk_content):]
                        chunk_num = 2
                        current_stk = None
                        
                        for content in remaining_content:
                            stk_match = re.match(r'Stk\.\s*(\d+)', content, re.IGNORECASE)
                            if stk_match:
                                current_stk = stk_match.group(1)
                                print(f"   CHUNK {chunk_num} (Artikel {current_artikel}, stk. {current_stk}):")
                                print(f"     {content[:60]}...")
                                chunk_num += 1
                        
                        break
                
                current_artikel = artikel_match.group(1)
                artikel_content = [text]
            elif current_artikel:
                artikel_content.append(text)
        
        return {
            'total_paragraphs': len(all_paragraphs),
            'potential_notes': potential_notes,
            'paragraphs': all_paragraphs
        }
        
    except Exception as e:
        print(f"❌ Error in deep analysis: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    deep_structure_analysis() 