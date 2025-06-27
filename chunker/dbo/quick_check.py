#!/usr/bin/env python3

import json

# Quick check af artikel chunks
artikel_chunks = []

with open('output/Den nordiske dobbeltbeskatningsoverenskomst_dbo_chunks.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        chunk = json.loads(line)
        if chunk.get('type') == 'artikel':
            artikel_chunks.append(chunk)

print(f"Total artikel chunks: {len(artikel_chunks)}")

# Check artikel 5 specifically
artikel_5_chunks = [c for c in artikel_chunks if c.get('article_number') == '5']
print(f"\nArtikel 5 chunks: {len(artikel_5_chunks)}")

for i, chunk in enumerate(artikel_5_chunks):
    print(f"  {i+1}. Artikel 5, stk. {chunk.get('stk', 'unknown')}")
    print(f"     Text preview: {chunk.get('text', '')[:80]}...")

# Check if this is legitimate stk. splitting
unique_stk_in_artikel_5 = set(c.get('stk', 'unknown') for c in artikel_5_chunks)
print(f"\nUnique stk. numbers in Artikel 5: {sorted(unique_stk_in_artikel_5)}")

# This should show that artikel 5 legitimately has many stykker, not duplicates
if len(unique_stk_in_artikel_5) == len(artikel_5_chunks):
    print("✅ SUCCESS: No dubletter - Artikel 5 correctly split by stk.")
else:
    print("❌ PROBLEM: Real dubletter found in Artikel 5") 