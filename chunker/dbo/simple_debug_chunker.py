#!/usr/bin/env python3
"""
Simple debug version of DBO chunker to fix note collection issue
"""

import sys
import re
import json
from pathlib import Path
from docx import Document

def extract_dbo_structure_simple(paragraphs):
    """Simple extraction focusing on notes"""
    
    print(f"Processing {len(paragraphs)} paragraphs...")
    
    # DBO note detection
    note_start_pattern = re.compile(r'^\((\d+)\)\s*$')
    artikel_pattern = re.compile(r'^Artikel\s+(\d+)(?:[A-Z])?(?:\s*-\s*.*)?')
    
    notes = []
    
    for i, para in enumerate(paragraphs):
        # Check for note start - DBO format: (X) on its own line
        note_match = note_start_pattern.match(para)
        if note_match:
            note_num = note_match.group(1)
            
            print(f"FOUND NOTE {note_num} at paragraph {i}: '{para}'")
            
            # Collect note text starting from NEXT paragraph
            # DBO SPECIAL: First paragraph after (X) is often "Artikel Y..." which IS PART OF THE NOTE!
            note_text_parts = []
            
            for j in range(i + 1, len(paragraphs)):
                text_para = paragraphs[j].strip()
                if not text_para:
                    continue
                    
                # Stop if we hit ANOTHER note (but NOT on artikel line immediately after)
                if note_start_pattern.match(text_para):
                    print(f"  Stopping at paragraph {j}: Found next note '{text_para}'")
                    break
                
                # Special DBO logic: Don't stop on first "Artikel..." line after note number
                # Only stop on "Artikel..." if we've already collected some text
                if (artikel_pattern.match(text_para) and 
                    len(note_text_parts) > 1 and  # Already have artikel header + some content
                    j > i + 2):  # And we're not in the immediate aftermath of note start
                    print(f"  Stopping at paragraph {j}: Found new article '{text_para[:50]}...'")
                    break
                    
                note_text_parts.append(text_para)
                print(f"  Added text: '{text_para[:50]}...'")
                
                # Stop after collecting significant text to avoid infinite loop
                if len(' '.join(note_text_parts)) > 3000:  # Increased limit for DBO
                    print(f"  Stopping due to length limit")
                    break
            
            note_text = ' '.join(note_text_parts)
            
            print(f"NOTE {note_num}: Collected {len(note_text_parts)} paragraphs, {len(note_text)} chars")
            
            notes.append({
                'note_number': note_num,
                'text': note_text,
                'word_count': len(note_text.split()),
                'start_index': i
            })
    
    print(f"Found {len(notes)} notes total")
    return notes

def test_note_collection():
    """Test note collection from actual DBO file"""
    
    input_file = Path("input") / "Den nordiske dobbeltbeskatningsoverenskomst.docx"
    
    if not input_file.exists():
        print(f"Input file not found: {input_file}")
        return
    
    print(f"Reading DBO file: {input_file}")
    
    try:
        doc = Document(input_file)
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        
        print(f"Found {len(paragraphs)} paragraphs")
        
        # Extract notes
        notes = extract_dbo_structure_simple(paragraphs)
        
        # Show results
        print("\n" + "="*60)
        print("NOTE COLLECTION RESULTS:")
        print("="*60)
        
        for note in notes[:5]:  # Show first 5 notes
            print("\nNote " + note['note_number'] + ":")
            print("  Word count: " + str(note['word_count']))
            print("  Text length: " + str(len(note['text'])) + " chars")
            print("  Text preview: '" + note['text'][:100] + "...'")
            
            if not note['text'].strip():
                print("  ERROR: NOTE TEXT IS EMPTY!")
            else:
                print("  SUCCESS: Note has text content")
        
        # Show summary
        empty_notes = [n for n in notes if not n['text'].strip()]
        print("\n" + "="*60)
        print("SUMMARY:")
        print("  Total notes found: " + str(len(notes)))
        print("  Empty notes: " + str(len(empty_notes)))
        print("  Notes with text: " + str(len(notes) - len(empty_notes)))
        
        if empty_notes:
            print("  PROBLEM: " + str(len(empty_notes)) + " notes are empty!")
            for note in empty_notes[:5]:
                print("    - Note " + note['note_number'] + " is empty")
        else:
            print("  SUCCESS: All notes have text content")
            
    except Exception as e:
        print("Error: " + str(e))
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    print("SIMPLE DBO NOTE COLLECTION DEBUG")
    print("="*60)
    test_note_collection() 