#!/usr/bin/env python3
"""
Examine the actual note 10 text to see why stk patterns aren't found
"""

import json

def examine_note_10():
    """Undersøg note 10 tekst i detaljer"""
    with open('output/Den nordiske dobbeltbeskatningsoverenskomst_dbo_chunks.jsonl', 'r', encoding='utf-8') as f:
        for line in f:
            chunk = json.loads(line)
            if chunk.get('type') == 'note' and chunk.get('note_number') == '10' and chunk.get('chunk_number') == 1:
                text = chunk['text']
                print("=== ACTUAL NOTE 10 TEXT ===")
                print(f"Length: {len(text)} chars")
                print(f"Raw text (first 500 chars):")
                print(repr(text[:500]))
                print(f"\nFormatted text:")
                print(text)
                
                # Look for any stk patterns manually
                print(f"\n=== MANUAL SEARCH FOR 'stk' ===")
                lower_text = text.lower()
                stk_positions = []
                pos = 0
                while True:
                    pos = lower_text.find('stk', pos)
                    if pos == -1:
                        break
                    stk_positions.append(pos)
                    pos += 1
                
                print(f"Found 'stk' at positions: {stk_positions}")
                for pos in stk_positions:
                    start = max(0, pos - 20)
                    end = min(len(text), pos + 30)
                    context = text[start:end]
                    print(f"  Position {pos}: ...{context}...")
                
                return
    print("Could not find note 10!")

if __name__ == "__main__":
    examine_note_10() 