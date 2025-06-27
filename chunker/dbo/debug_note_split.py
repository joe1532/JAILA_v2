#!/usr/bin/env python3
"""
Debug stk. splitting for DBO note 10
"""

import json
import re
from typing import List, Tuple, Dict

def load_note_10():
    """Indlæs note 10 fra output"""
    with open('output/Den nordiske dobbeltbeskatningsoverenskomst_dbo_chunks.jsonl', 'r', encoding='utf-8') as f:
        for line in f:
            chunk = json.loads(line)
            if chunk.get('type') == 'note' and chunk.get('note_number') == '10' and chunk.get('chunk_number') == 1:
                return chunk['text']
    return None

def analyze_note_text(text: str):
    """Analysér note text for stk. patterns"""
    print(f"Note text length: {len(text)} chars")
    
    # Split på linjer
    lines = text.split('\n')
    print(f"Number of lines: {len(lines)}")
    
    # Find alle inline stk patterns
    stk_pattern = re.compile(r'\b(stk\.\s*\d+)', re.IGNORECASE)
    matches = list(stk_pattern.finditer(text))
    
    print(f"Found {len(matches)} stk. patterns:")
    for i, match in enumerate(matches):
        start = max(0, match.start() - 30)
        end = min(len(text), match.end() + 50)
        context = text[start:end]
        print(f"  {i+1}. '{match.group()}' at pos {match.start()}: ...{context}...")
    
    # Test splitting function
    print("\n=== TESTING NEW SPLIT FUNCTION ===")
    chunks = split_note_by_stk_structure_new(text, "10")
    print(f"Found {len(chunks)} chunks")
    
    for i, (meta, content) in enumerate(chunks):
        print(f"\nChunk {i+1}:")
        print(f"Meta: {meta}")
        print(f"Content length: {len(content)} chars")
        print(f"Content preview: {content[:200]}...")

def split_note_by_stk_structure_new(note_text: str, note_number: str) -> List[Tuple[Dict, str]]:
    """
    Den nye approach fra dbo_chunker.py - single-line splitting
    """
    # Single-line approach - split på inline "Stk. X" patterns
    stk_inline_pattern = re.compile(r'\b(stk\.\s*\d+)', re.IGNORECASE)
    matches = list(stk_inline_pattern.finditer(note_text))
    
    print(f"DEBUG: Found {len(matches)} inline stk patterns")
    
    if len(matches) < 2:
        print(f"DEBUG: Not enough stk references ({len(matches)}) to split")
        return []  # Ikke nok stk. references til at splitte
    
    chunks = []
    
    # Første chunk: Fra start til første stk.
    first_match = matches[0]
    pre_stk_text = note_text[:first_match.start()].strip()
    
    if pre_stk_text:
        chunks.append(({
            'stk': 'Pre-stk content',
            'line': 'Pre-stk content'
        }, pre_stk_text))
    
    # Chunks for hver stk.
    for i, match in enumerate(matches):
        if i < len(matches) - 1:
            # Fra denne stk. til næste stk.
            next_match = matches[i + 1]
            chunk_text = note_text[match.start():next_match.start()].strip()
        else:
            # Sidste stk. - til slutning
            chunk_text = note_text[match.start():].strip()
        
        if chunk_text:
            stk_text = match.group(1)
            chunks.append(({
                'stk': stk_text,
                'line': chunk_text[:50] + "..." if len(chunk_text) > 50 else chunk_text
            }, chunk_text))
    
    return chunks if len(chunks) > 1 else []

if __name__ == "__main__":
    note_text = load_note_10()
    if note_text:
        analyze_note_text(note_text)
    else:
        print("Could not find note 10!") 