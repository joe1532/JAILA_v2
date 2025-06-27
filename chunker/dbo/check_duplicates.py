#!/usr/bin/env python3
"""
Check for duplicates in DBO chunks
"""

import json
from collections import Counter

def check_duplicates():
    """Check for duplicate article chunks"""
    article_chunks = []
    
    with open('output/Den nordiske dobbeltbeskatningsoverenskomst_dbo_chunks.jsonl', 'r', encoding='utf-8') as f:
        for line in f:
            chunk = json.loads(line)
            if chunk.get('type') == 'artikel':
                article_chunks.append(chunk)
    
    print(f'Total artikel chunks: {len(article_chunks)}')
    
    # Check for duplicates by chunk_id
    chunk_ids = [c['chunk_id'] for c in article_chunks]
    unique_ids = set(chunk_ids)
    print(f'Unique chunk IDs: {len(unique_ids)}')
    print(f'Dubletter by ID: {len(chunk_ids) - len(unique_ids)}')
    
    # Check for duplicates by article number
    article_numbers = [c.get('article_number') for c in article_chunks]
    duplicates = Counter(article_numbers)
    
    print(f'\\nArtikel nummer dubletter:')
    duplicate_count = 0
    for article_num, count in duplicates.items():
        if count > 1:
            print(f'  Artikel {article_num}: {count} gange')
            duplicate_count += count - 1  # Count extra occurrences
    
    print(f'\\nTotal duplicate articles: {duplicate_count}')
    
    if len(article_chunks) > 0:
        print(f'\\nFørste artikel: {article_chunks[0].get("article_number", "unknown")} - {article_chunks[0].get("heading", "unknown")}')
        print(f'Sidste artikel: {article_chunks[-1].get("article_number", "unknown")} - {article_chunks[-1].get("heading", "unknown")}')
        
        # Show first few article numbers
        print(f'\\nFørste 10 artikel numre:')
        for i, chunk in enumerate(article_chunks[:10]):
            print(f'  {i+1}: Artikel {chunk.get("article_number")} - {chunk.get("heading", "no heading")[:50]}...')
    
    # Show chunk types distribution
    print(f'\\n=== ALL CHUNK TYPES ===')
    all_chunks = []
    with open('output/Den nordiske dobbeltbeskatningsoverenskomst_dbo_chunks.jsonl', 'r', encoding='utf-8') as f:
        for line in f:
            chunk = json.loads(line)
            all_chunks.append(chunk)
    
    chunk_types = Counter([c.get('type', 'unknown') for c in all_chunks])
    for chunk_type, count in chunk_types.items():
        print(f'{chunk_type}: {count} chunks')
    
    print(f'\\nTotal chunks: {len(all_chunks)}')

if __name__ == "__main__":
    check_duplicates() 