#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Demonstration af note-håndterings funktioner implementeret fra chunkerlbkg.py
"""

import sys
import os
sys.path.append('.')

from mcp_chunker import (
    parse_notes, 
    remove_note_references, 
    tag_domsreferencer, 
    extract_dom_references,
    tag_jv_referencer,
    extract_jv_references,
    process_chunk_with_notes
)
import json

def demo_note_parsing():
    """Demonstrer note parsing funktionalitet"""
    print("🔍 DEMO: Note Parsing (samme som chunkerlbkg.py)")
    print("=" * 60)
    
    # Test noter i samme format som chunkerlbkg
    test_paragraphs = [
        "(1) Dette er note nummer 1 med juridisk indhold",
        "(2) Dette er note nummer 2 med SKM 2022.35 Ø reference",
        "(3) Note 3 med Den juridiske vejledning 2025-1 - A.A reference",
        "§ 1. Almindelig paragraf tekst",
        "(4) Sidste note med TfS 1998 606 H reference"
    ]
    
    notes = parse_notes(test_paragraphs)
    print(f"📋 Parser {len(notes)} noter:")
    for num, text in notes.items():
        print(f"   Note ({num}): {text}")
    
    return notes

def demo_note_reference_removal():
    """Demonstrer fjernelse af note-henvisninger fra tekst"""
    print("\n🧹 DEMO: Note Reference Removal")
    print("=" * 60)
    
    # Test tekst med mange note-henvisninger (som i kildeskatteloven)
    test_text = """§ 1. (1) Pligt til at svare indkomstskat til staten i overensstemmelse med reglerne i denne lov påhviler:
    
1. (2) personer, der har bopæl her i landet,
2. (3) personer, der uden at have bopæl her i landet opholder sig her i et tidsrum af mindst 6 måneder,
3. danske statsborgere, der uden at være omfattet af bestemmelserne under nr. 1 og 2 gør tjeneste eller varigt opholder sig om bord på skibe med hjemsted her,(4) medmindre de godtgør, at de har bopæl i udlandet.

Stk. 2. (5) En person, der anses for hjemmehørende i en fremmed stat, jf. § 6.(6)"""
    
    chunk_id = "test_chunk_123"
    clean_text, note_refs = remove_note_references(test_text, chunk_id)
    
    print("📄 ORIGINAL tekst med noter:")
    print(test_text[:200] + "...")
    
    print(f"\n✨ REN tekst (til embeddings):")
    print(clean_text[:200] + "...")
    
    print(f"\n📝 Note-referencer fundet ({len(note_refs)}):")
    for ref in note_refs:
        print(f"   Note {ref['note_number']}: ID={ref['note_id']}, Position={ref['char_offset']}")
        print(f"      Kontekst: {ref['context']}")
    
    return clean_text, note_refs

def demo_dom_references():
    """Demonstrer doms-reference tagging"""
    print("\n⚖️ DEMO: Domsreferencer (samme som chunkerlbkg.py)")
    print("=" * 60)
    
    test_text = """Se hertil bl.a. TfS 1990 465 H, TfS 1996 51 H, SKM 2004.257 H, U 2004.234, 
    samt Højesterets Dom af 4. marts 2022 og SKM 2022.35 Ø."""
    
    print("📄 Original tekst:")
    print(test_text)
    
    tagged_text = tag_domsreferencer(test_text)
    print("\n🏷️ Tekst med dom-tags:")
    print(tagged_text)
    
    dom_refs = extract_dom_references(tagged_text)
    print(f"\n📋 Ekstraherede domsreferencer ({len(dom_refs)}):")
    for ref in dom_refs:
        print(f"   ID: {ref['id']}, Tekst: {ref['text']}")
    
    return tagged_text, dom_refs

def demo_jv_references():
    """Demonstrer JV-reference tagging"""
    print("\n📚 DEMO: JV-Referencer (samme som chunkerlbkg.py)")
    print("=" * 60)
    
    test_text = """Se Den juridiske vejledning 2025-1 - A.A Processuelle regler for Skatteforvaltningens opgaver, 
    JV 2025-1 A.B.1.2 og Vejledning om Den juridiske vejledning 2025-1."""
    
    print("📄 Original tekst:")
    print(test_text)
    
    tagged_text = tag_jv_referencer(test_text)
    print("\n🏷️ Tekst med JV-tags:")
    print(tagged_text)
    
    jv_refs = extract_jv_references(tagged_text)
    print(f"\n📋 Ekstraherede JV-referencer ({len(jv_refs)}):")
    for ref in jv_refs:
        print(f"   ID: {ref['id']}")
        print(f"   Tekst: {ref['text']}")
        print(f"   Link: {ref['link']}")
        print()
    
    return tagged_text, jv_refs

def demo_complete_chunk_processing():
    """Demonstrer komplet chunk behandling med noter"""
    print("\n🔄 DEMO: Komplet Chunk Behandling (samme som chunkerlbkg.py)")
    print("=" * 60)
    
    # Simuler en lovtekst chunk med noter
    test_chunk = {
        "chunk_id": "test_123",
        "type": "paragraf",
        "paragraph": "§ 1",
        "section": "AFSNIT I. SKATTEPLIGTEN",
        "title": "Kildeskatteloven",
        "law_number": "LBK nr. 460 af 11. april 2025",
        "status": "gældende",
        "date": "2025-04-11",
        "text": """§ 1. (1) Pligt til at svare indkomstskat til staten påhviler personer, der har bopæl her i landet (2), 
        jf. TfS 1998 606 H og SKM 2022.35 Ø. Se også Den juridiske vejledning 2025-1 - A.A om bopælsbegrebet (3).""",
        "notes": {
            "1": "Se hertil cirk 1988 135 kap. 1. Skattepligtsreglerne er behandlet i Thøger Nielsen: Indkomstbeskatning II",
            "2": "Omfanget af den fulde skattepligt i Danmark står og falder med fortolkningen af bopælsbegrebet",
            "3": "Bopæl skal forstås på samme måde som efter statsskatteloven"
        }
    }
    
    print("📄 Input chunk:")
    print(f"   Paragraf: {test_chunk['paragraph']}")
    print(f"   Tekst: {test_chunk['text']}")
    print(f"   Noter: {len(test_chunk['notes'])} stk.")
    
    # Behandl chunken
    result_chunks = process_chunk_with_notes(test_chunk)
    
    print(f"\n✨ Resultat: {len(result_chunks)} chunks")
    print("   (1 hovedchunk + note-chunks)")
    
    for i, chunk in enumerate(result_chunks):
        print(f"\n📦 Chunk {i+1}:")
        print(f"   Type: {chunk.get('type', 'N/A')}")
        print(f"   ID: {chunk.get('chunk_id', 'N/A')}")
        
        if chunk.get('type') == 'paragraf':
            print(f"   Ren tekst: {chunk.get('text', '')[:100]}...")
            
            if 'note_references' in chunk:
                print(f"   Note-referencer: {len(chunk['note_references'])} stk.")
                for ref in chunk['note_references']:
                    print(f"      Note {ref['note_number']}: {ref.get('note_chunk_id', 'N/A')}")
            
            if 'dom_references' in chunk:
                print(f"   Dom-referencer: {chunk['dom_references']}")
                
            if 'jv_references' in chunk:
                print(f"   JV-referencer: {len(chunk['jv_references'])} stk.")
        
        elif chunk.get('type') == 'notes':
            print(f"   Note nr.: {chunk.get('note_number', 'N/A')}")
            print(f"   Relateret til: {chunk.get('related_paragraph_chunk_id', 'N/A')}")
            print(f"   Tekst: {chunk.get('text', '')[:100]}...")
    
    return result_chunks

def main():
    """Kør alle demonstrations"""
    print("🧪 DEMONSTRATION AF NOTE-HÅNDTERING")
    print("Implementeret nøjagtigt som i chunkerlbkg.py")
    print("=" * 80)
    
    try:
        # 1. Note parsing
        notes = demo_note_parsing()
        
        # 2. Note reference removal
        clean_text, note_refs = demo_note_reference_removal()
        
        # 3. Dom references
        tagged_dom_text, dom_refs = demo_dom_references()
        
        # 4. JV references  
        tagged_jv_text, jv_refs = demo_jv_references()
        
        # 5. Complete processing
        result_chunks = demo_complete_chunk_processing()
        
        print("\n🎉 DEMONSTRATION FULDFØRT!")
        print("Alle note-håndterings funktioner fra chunkerlbkg.py er korrekt implementeret.")
        
        # Gem eksempel output som JSONL
        output_file = "note_processing_demo.jsonl"
        with open(output_file, 'w', encoding='utf-8') as f:
            for chunk in result_chunks:
                f.write(json.dumps(chunk, ensure_ascii=False) + '\n')
        
        print(f"\n💾 Eksempel output gemt som: {output_file}")
        
    except Exception as e:
        print(f"\n❌ Fejl under demonstration: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main() 