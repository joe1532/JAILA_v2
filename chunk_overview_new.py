#!/usr/bin/env python3
"""
Chunk Overview Script - Viser chunk_id'er korrekt
"""

import json
import sys
from pathlib import Path

def main():
    # Find output fil
    output_dir = Path("output")
    jsonl_files = list(output_dir.glob("*.jsonl"))
    file_path = jsonl_files[0]
    
    print(f"📂 Læser chunks fra: {file_path}")
    
    # Load chunks
    chunks = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    
    # Tjek om der er et chunk nummer argument
    if len(sys.argv) > 1:
        try:
            chunk_number = int(sys.argv[1])
            show_chunk_details(chunk_number, chunks)
        except ValueError:
            print("❌ Ugyldigt chunk nummer")
    else:
        show_overview(chunks)

def show_chunk_details(chunk_number, chunks):
    """Vis detaljerede oplysninger om et specifikt chunk"""
    if chunk_number < 1 or chunk_number > len(chunks):
        print(f"❌ Ugyldigt chunk nummer. Vælg mellem 1 og {len(chunks)}")
        return
    
    chunk = chunks[chunk_number - 1]
    
    print(f"\n🔍 CHUNK #{chunk_number} DETALJER")
    print("=" * 60)
    print(f"Chunk ID:     {chunk.get('chunk_id', 'N/A')}")
    print(f"Type:         {chunk.get('type', 'normal')}")
    print(f"Law:          {chunk.get('law', 'N/A')}")
    print(f"Section:      {chunk.get('section', 'N/A')}")
    print(f"Quality:      {chunk.get('quality_score', 0):.2f}")
    
    # Vis note-specifikke detaljer
    if chunk.get('type') == 'notes':
        print(f"Note Number:  {chunk.get('note_number', 'N/A')}")
        
        # Vis chunk_id'er som noten refererer til
        referenced_chunks = chunk.get('referenced_by_chunks', [])
        if referenced_chunks:
            print(f"Referenced by: {len(referenced_chunks)} chunks")
            for i, ref in enumerate(referenced_chunks, 1):
                chunk_id = ref.get('chunk_id', 'N/A')
                section = ref.get('section', 'N/A')
                print(f"  {i}. Chunk ID: {chunk_id}")
                print(f"     Section:  {section}")
        else:
            print("Referenced by: 0 chunks")
    
    # Vis note-referencer for normale chunks
    if chunk.get('note_references'):
        note_refs = chunk.get('note_references', [])
        print(f"Note refs:    {len(note_refs)} notes")
        for i, note_ref in enumerate(note_refs, 1):
            note_id = note_ref.get('note_id', 'N/A')
            print(f"  {i}. Note ID: {note_id}")
    
    # Vis indhold (første 200 tegn)
    content = chunk.get('embedding_text', chunk.get('text', ''))
    if content:
        content_preview = content[:200] + "..." if len(content) > 200 else content
        print(f"Content:      {content_preview}")
    
    print()

def show_overview(chunks):
    """Vis oversigt over alle chunks"""
    print(f"\n📋 CHUNK OVERSIGT")
    print("=" * 80)
    print(f"{'IDX':<4} {'CHUNK ID':<12} {'TYPE':<8} {'SECTION/NOTE':<25} {'LAW':<20} {'QUAL':<5}")
    print("-" * 80)
    
    normal_count = 0
    note_count = 0
    
    for i, chunk in enumerate(chunks, 1):
        chunk_id = chunk.get('chunk_id', 'N/A')
        chunk_id_short = chunk_id[:8] + '...' if len(chunk_id) > 8 else chunk_id
        
        chunk_type = chunk.get('type', 'normal')
        if chunk_type == 'notes':
            type_icon = "📝notes"
            note_count += 1
        else:
            type_icon = "📄normal"
            normal_count += 1
        
        # Format section info
        section = chunk.get('section', '')
        if chunk_type == 'notes':
            note_num = chunk.get('note_number', 'N/A')
            referenced_chunks = chunk.get('referenced_by_chunks', [])
            if referenced_chunks:
                section_info = f"Note {note_num} (ref: {len(referenced_chunks)})"
            else:
                section_info = f"Note {note_num}"
        else:
            note_refs = chunk.get('note_references', [])
            if note_refs:
                note_count_for_section = len(note_refs)
                section_info = f"{section} (noter: {note_count_for_section})"
            else:
                section_info = section
        
        law = chunk.get('law', 'N/A')
        quality = chunk.get('quality_score', 0)
        
        # Quality emoji
        if quality >= 0.8:
            quality_emoji = "✅"
        elif quality >= 0.6:
            quality_emoji = "⚠️"
        else:
            quality_emoji = "❌"
        
        print(f"{i:<4} {chunk_id_short:<12} {type_icon:<8} {section_info:<25} {law:<20} {quality:.1f}{quality_emoji}")
    
    print("-" * 80)
    print(f"📊 TOTAL: {len(chunks)} chunks ({normal_count} hovedchunks + {note_count} note-chunks)")
    print(f"\n💡 TIP: Brug 'python chunk_overview_new.py [nummer]' for at se detaljer om et specifikt chunk")

if __name__ == "__main__":
    main() 