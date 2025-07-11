#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Chunk Overview Tool - Viser en pæn oversigt over alle chunks med ID'er
"""

import json
import sys
from pathlib import Path

def load_chunks(jsonl_file):
    """Load chunks from JSONL file"""
    chunks = []
    try:
        with open(jsonl_file, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                try:
                    chunk = json.loads(line.strip())
                    chunks.append(chunk)
                except json.JSONDecodeError as e:
                    print(f"⚠️  Fejl i linje {line_num}: {e}")
    except FileNotFoundError:
        print(f"❌ Fil ikke fundet: {jsonl_file}")
        return []
    except Exception as e:
        print(f"❌ Fejl ved læsning af fil: {e}")
        return []
    
    return chunks

def format_chunk_info(chunk, index):
    """Format chunk information for display"""
    chunk_id = chunk.get('chunk_id', 'MANGLER')
    section = chunk.get('section', 'Ingen sektion')
    law = chunk.get('law', 'Ingen lov')
    chunk_type = chunk.get('type', 'normal')
    
    # Kort chunk ID (første 8 tegn)
    short_id = chunk_id[:8] + "..." if len(chunk_id) > 8 else chunk_id
    
    # Note information
    if chunk_type == 'notes':
        note_num = chunk.get('note_number', '?')
        title = f"Note {note_num}"
        # Tjek om note har referencer tilbage
        ref_count = len(chunk.get('referenced_by_chunks', []))
        if ref_count > 0:
            title += f" (ref: {ref_count})"
    else:
        title = section
        # Tjek om chunk har note-henvisninger
        note_refs = chunk.get('note_references', [])
        if note_refs:
            title += f" (noter: {len(note_refs)})"
    
    return {
        'index': index,
        'chunk_id': chunk_id,
        'short_id': short_id,
        'title': title,
        'law': law,
        'type': chunk_type,
        'quality': chunk.get('quality_score', 0.0)
    }

def print_chunk_overview(chunks):
    """Print a nice overview of all chunks"""
    if not chunks:
        print("❌ Ingen chunks fundet!")
        return
    
    print("📋 CHUNK OVERSIGT")
    print("=" * 80)
    print(f"{'IDX':<4} {'CHUNK ID':<12} {'TYPE':<8} {'SECTION/NOTE':<25} {'LAW':<20} {'QUAL':<5}")
    print("-" * 80)
    
    main_chunks = 0
    note_chunks = 0
    
    for i, chunk in enumerate(chunks, 1):
        info = format_chunk_info(chunk, i)
        
        # Count types
        if info['type'] == 'notes':
            note_chunks += 1
            type_icon = "📝"
        else:
            main_chunks += 1
            type_icon = "📄"
        
        # Quality color coding (simplified)
        quality = info['quality']
        if quality >= 0.8:
            qual_str = f"{quality:.1f}✅"
        elif quality >= 0.6:
            qual_str = f"{quality:.1f}⚠️"
        else:
            qual_str = f"{quality:.1f}❌"
        
        print(f"{info['index']:<4} {info['short_id']:<12} {type_icon}{info['type']:<7} {info['title']:<25} {info['law']:<20} {qual_str:<5}")
    
    print("-" * 80)
    print(f"📊 TOTAL: {len(chunks)} chunks ({main_chunks} hovedchunks + {note_chunks} note-chunks)")
    print()

def print_detailed_chunk(chunk, index):
    """Print detailed information for a specific chunk"""
    info = format_chunk_info(chunk, index)
    
    print(f"🔍 CHUNK #{info['index']} DETALJER")
    print("=" * 60)
    print(f"Chunk ID:     {info['chunk_id']}")
    print(f"Type:         {info['type']}")
    print(f"Law:          {info['law']}")
    print(f"Section:      {chunk.get('section', 'N/A')}")
    print(f"Quality:      {info['quality']:.2f}")
    
    if info['type'] == 'notes':
        print(f"Note Number:  {chunk.get('note_number', 'N/A')}")
        ref_chunks = chunk.get('referenced_by_chunks', [])
        if ref_chunks:
            print(f"Referenced by: {len(ref_chunks)} chunks")
            for ref in ref_chunks[:3]:  # Vis første 3
                ref_section = ref.get('section', 'Unknown')
                print(f"  - {ref_section}")
    else:
        note_refs = chunk.get('note_references', [])
        if note_refs:
            print(f"Note refs:    {len(note_refs)} noter")
            for ref in note_refs[:3]:  # Vis første 3
                note_num = ref.get('note_number', '?')
                char_pos = ref.get('char_offset', '?')
                print(f"  - Note {note_num} at pos {char_pos}")
    
    # Vis embedding text preview
    embedding_text = chunk.get('embedding_text', '')
    if embedding_text:
        preview = embedding_text[:100] + "..." if len(embedding_text) > 100 else embedding_text
        print(f"Content:      {preview}")
    
    print()

def main():
    """Main function"""
    # Find JSONL file
    output_dir = Path("output")
    jsonl_files = list(output_dir.glob("*_chunks.jsonl"))
    
    if not jsonl_files:
        print("❌ Ingen chunk filer fundet i output/ mappen!")
        return
    
    # Use the most recent file
    jsonl_file = max(jsonl_files, key=lambda f: f.stat().st_mtime)
    print(f"📂 Læser chunks fra: {jsonl_file}")
    print()
    
    # Load chunks
    chunks = load_chunks(jsonl_file)
    if not chunks:
        return
    
    # Check command line arguments
    if len(sys.argv) > 1:
        try:
            chunk_index = int(sys.argv[1]) - 1  # Convert to 0-based index
            if 0 <= chunk_index < len(chunks):
                print_detailed_chunk(chunks[chunk_index], chunk_index + 1)
            else:
                print(f"❌ Chunk #{sys.argv[1]} findes ikke. Gyldigt interval: 1-{len(chunks)}")
        except ValueError:
            print("❌ Ugyldigt chunk nummer. Brug: python chunk_overview.py [chunk_nummer]")
    else:
        # Print overview
        print_chunk_overview(chunks)
        print("💡 TIP: Brug 'python chunk_overview.py [nummer]' for at se detaljer om et specifikt chunk")

if __name__ == "__main__":
    main() 