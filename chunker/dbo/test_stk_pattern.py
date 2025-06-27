#!/usr/bin/env python3
"""
Test stk. pattern matching på DBO note 10
"""

import re
from typing import List, Tuple, Dict

def split_note_by_stk_structure(note_text: str, note_number: str) -> List[Tuple[Dict, str]]:
    """
    Deler en DBO note baseret på "stk. X" strukturen.
    """
    print(f"\n=== TESTING NOTE {note_number} ===")
    print(f"Note text length: {len(note_text)} characters")
    print(f"First 200 chars: {note_text[:200]}...")
    
    # Pattern til at matche stk. starters
    stk_pattern = re.compile(r'^(stk\.\s*\d+)\b', re.IGNORECASE | re.MULTILINE)
    
    # Split text på linjer for lettere håndtering
    lines = note_text.split('\n')
    print(f"Note has {len(lines)} lines")
    
    # Test pattern på hele teksten
    matches = stk_pattern.findall(note_text)
    print(f"Found stk patterns in full text: {matches}")
    
    # Test på hver linje
    print("\nTesting each line:")
    for i, line in enumerate(lines[:10]):  # Test første 10 linjer
        line = line.strip()
        if not line:
            continue
        stk_match = stk_pattern.match(line)
        if stk_match:
            print(f"  Line {i}: MATCH '{stk_match.group(1)}' in '{line[:50]}'")
        else:
            print(f"  Line {i}: no match in '{line[:50]}'")
    
    chunks = []
    current_chunk_lines = []
    current_stk_info = None
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
        
        # Tjek om linjen starter med "stk. X"
        stk_match = stk_pattern.match(line)
        if stk_match:
            # Gem forrige chunk hvis der er en
            if current_chunk_lines and current_stk_info:
                chunk_text = '\n'.join(current_chunk_lines).strip()
                if chunk_text:  # Kun tilføj non-empty chunks
                    chunks.append((current_stk_info, chunk_text))
            
            # Start ny chunk
            stk_text = stk_match.group(1)
            current_stk_info = {
                'stk': stk_text,
                'line': line
            }
            current_chunk_lines = [line]
        else:
            # Tilføj linje til current chunk
            current_chunk_lines.append(line)
    
    # Tilføj sidste chunk
    if current_chunk_lines:
        if current_stk_info:
            chunk_text = '\n'.join(current_chunk_lines).strip()
            if chunk_text:
                chunks.append((current_stk_info, chunk_text))
        else:
            # Hvis der ikke var nogen stk. patterns, returner hele teksten som én chunk
            full_text = '\n'.join(current_chunk_lines).strip()
            if full_text:
                chunks.append((None, full_text))
    
    print(f"\nResult: {len(chunks)} chunks found")
    for i, (stk_info, text) in enumerate(chunks):
        stk_ref = stk_info['stk'] if stk_info else 'None'
        print(f"  Chunk {i+1}: {stk_ref} - {len(text)} chars")
    
    # Hvis der kun er én chunk og den ikke har stk. info, betyder det ingen opdeling
    if len(chunks) == 1 and chunks[0][0] is None:
        print("FAILED: Strukturel opdeling fejlede - ingen stk. patterns fundet")
        return []  # Indikerer at strukturel opdeling fejlede
    
    return chunks

# Test med note 10 eksempel
note_10_text = """Artikel 10 De af overenskomsten omfattede personer
Art. 10, stk. 1, fastslår, at udbytte kan beskattes
Stk. 2 svarer til OECD-modeloverenskomsten art. 10, stk. 4. Ifølge
Stk. 5 indeholder en præcisering af, at bestemmelserne om beskatning af
udbytte ikke berører
Stk. 6 svarer indholdsmæssigt stort set til OECD-modeloverenskomstens stk.
3 og definerer udbyttebegrebet
Stk. 7 giver mulighed for
I stk. 8 findes en bestemmelse, hvorefter"""

if __name__ == "__main__":
    result = split_note_by_stk_structure(note_10_text, "10")
    
    print("\n" + "="*50)
    print("TESTING WITH DIFFERENT PATTERN...")
    
    # Test med mere fleksibelt pattern
    flexible_pattern = re.compile(r'^\s*(stk\.\s*\d+)\b', re.IGNORECASE | re.MULTILINE)
    matches = flexible_pattern.findall(note_10_text)
    print(f"Flexible pattern matches: {matches}")
    
    # Test med case variation pattern
    case_pattern = re.compile(r'^\s*([Ss]tk\.\s*\d+)\b', re.MULTILINE)
    matches = case_pattern.findall(note_10_text)
    print(f"Case variation pattern matches: {matches}")
    
    # Test manual search for "Stk."
    lines = note_10_text.split('\n')
    manual_matches = []
    for i, line in enumerate(lines):
        if 'stk.' in line.lower() or 'Stk.' in line:
            manual_matches.append(f"Line {i}: {line.strip()}")
    
    print(f"\nManual search for 'stk.' patterns:")
    for match in manual_matches:
        print(f"  {match}") 