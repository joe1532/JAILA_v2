#!/usr/bin/env python3
"""
Analyze article chunk duplicates in detail
"""

import json
from collections import defaultdict

def analyze_article_duplicates():
    """Analyser artikel chunk dubletterne i detaljer"""
    
    # Count article chunks per article
    article_counts = defaultdict(int)
    chunk_details = defaultdict(list)
    
    with open('output/Den nordiske dobbeltbeskatningsoverenskomst_dbo_chunks.jsonl', 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            chunk = json.loads(line)
            if chunk.get('type') == 'artikel':
                art_num = chunk.get('article_number', 'unknown')
                stk = chunk.get('stk', 'unknown')
                article_counts[art_num] += 1
                chunk_details[art_num].append({
                    'stk': stk, 
                    'heading': chunk.get('heading', ''), 
                    'chunk_id': chunk.get('chunk_id', '')[:8],
                    'text_preview': chunk.get('text', '')[:100] + '...'
                })
    
    print('=== DETAILED ARTICLE ANALYSIS ===')
    
    # Show top problematic articles
    problematic = [(art, count) for art, count in article_counts.items() if count > 3]
    problematic.sort(key=lambda x: x[1], reverse=True)
    
    for art_num, count in problematic[:5]:  # Top 5 most problematic
        print(f'\nArtikel {art_num}: {count} chunks')
        print('-' * 50)
        
        for i, detail in enumerate(chunk_details[art_num]):
            print(f"  {i+1}. stk.{detail['stk']}: {detail['heading']}")
            print(f"     ID: {detail['chunk_id']} | Text: {detail['text_preview']}")
        
        print()

if __name__ == "__main__":
    analyze_article_duplicates() 