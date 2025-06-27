#!/usr/bin/env python3
"""
Test DBO Chunker
================
Test version af DBO chunker funktionalitet
"""

import os
import re
import json
import uuid
from pathlib import Path
from docx import Document
from typing import List, Dict

class TestDBOChunker:
    """
    Test version af DBO chunker
    """
    
    def __init__(self):
        self.artikel_pattern = re.compile(r'^Artikel\s+(\d+)\.?\s*-?\s*(.+?)(?:\((\d+)\))?$', re.IGNORECASE)
        self.stk_pattern = re.compile(r'^Stk\.?\s*(\d+)\.?\s*(.+)', re.IGNORECASE)
        self.note_start_pattern = re.compile(r'^\((\d+)\)\s*(.+)', re.DOTALL)
        
        self.LONG_NOTE_THRESHOLD = 300  # tokens
        
    def test_structure_analysis(self, doc_path: str):
        """
        Test DBO struktur analyse
        """
        print("🧪 TESTING DBO STRUCTURE ANALYSIS")
        print("=" * 50)
        
        if not Path(doc_path).exists():
            print(f"❌ File not found: {doc_path}")
            return
        
        try:
            doc = Document(doc_path)
            paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
            
            print(f"📄 Total paragraphs: {len(paragraphs)}")
            
            # Find artikler
            articles_found = []
            notes_found = []
            
            for i, para in enumerate(paragraphs[:100]):  # Test første 100 paragraffer
                # Test artikel pattern
                artikel_match = self.artikel_pattern.match(para)
                if artikel_match:
                    article_num = artikel_match.group(1)
                    article_title = artikel_match.group(2).strip()
                    note_ref = artikel_match.group(3)
                    
                    articles_found.append({
                        'number': article_num,
                        'title': article_title,
                        'note_ref': note_ref,
                        'text': para[:100] + "..." if len(para) > 100 else para
                    })
                
                # Test note pattern
                note_match = self.note_start_pattern.match(para)
                if note_match:
                    note_num = note_match.group(1)
                    note_text = note_match.group(2)
                    
                    # Estimate note length
                    word_count = len(para.split())
                    token_estimate = word_count * 1.3
                    
                    notes_found.append({
                        'number': note_num,
                        'word_count': word_count,
                        'token_estimate': token_estimate,
                        'is_long': token_estimate > self.LONG_NOTE_THRESHOLD,
                        'preview': para[:200] + "..." if len(para) > 200 else para
                    })
            
            print(f"\n📋 ARTICLES FOUND: {len(articles_found)}")
            for article in articles_found[:5]:
                note_info = f" -> Note ({article['note_ref']})" if article['note_ref'] else ""
                print(f"   Artikel {article['number']}: {article['title']}{note_info}")
            
            print(f"\n📝 NOTES FOUND: {len(notes_found)}")
            long_notes = [n for n in notes_found if n['is_long']]
            
            for note in notes_found[:5]:
                status = "LONG" if note['is_long'] else "SHORT"
                print(f"   Note ({note['number']}): {note['word_count']} words, ~{note['token_estimate']:.0f} tokens [{status}]")
            
            if long_notes:
                print(f"\n⚠️  LONG NOTES DETECTED: {len(long_notes)} notes over {self.LONG_NOTE_THRESHOLD} tokens")
                print("   These will need LLM-based splitting:")
                for note in long_notes:
                    print(f"     - Note ({note['number']}): {note['token_estimate']:.0f} tokens")
            else:
                print(f"\n✅ NO LONG NOTES: All notes under {self.LONG_NOTE_THRESHOLD} tokens")
            
            # Test chunking strategy for first article
            if articles_found:
                print(f"\n🧪 TESTING CHUNKING STRATEGY FOR ARTIKEL {articles_found[0]['number']}")
                
                # Find stykker for this article
                article_start_idx = None
                for i, para in enumerate(paragraphs):
                    if f"Artikel {articles_found[0]['number']}" in para:
                        article_start_idx = i
                        break
                
                if article_start_idx:
                    # Look for stykker in next 20 paragraphs
                    stykker_found = []
                    for i in range(article_start_idx + 1, min(len(paragraphs), article_start_idx + 20)):
                        para = paragraphs[i]
                        stk_match = self.stk_pattern.match(para)
                        if stk_match:
                            stk_num = stk_match.group(1)
                            stykker_found.append({
                                'number': stk_num,
                                'text': para[:100] + "..."
                            })
                        elif self.artikel_pattern.match(para):
                            break  # Stop at next article
                    
                    print(f"     Found {len(stykker_found)} explicit stykker:")
                    for stk in stykker_found:
                        print(f"       - Stk. {stk['number']}")
                    
                    # Chunking strategy
                    print(f"     Chunking strategy:")
                    print(f"       1. Chunk 1: 'Artikel {articles_found[0]['number']}, stk. 1' (header + text til stk. 2)")
                    for stk in stykker_found:
                        if stk['number'] != '1':
                            print(f"       {int(stk['number'])}. Chunk {stk['number']}: 'Artikel {articles_found[0]['number']}, stk. {stk['number']}'")
            
            return {
                'articles': articles_found,
                'notes': notes_found,
                'long_notes': long_notes
            }
            
        except Exception as e:
            print(f"❌ Error analyzing structure: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def test_note_splitting_strategy(self, notes: List[Dict]):
        """
        Test note splitting strategy
        """
        print(f"\n🤖 TESTING NOTE SPLITTING STRATEGY")
        print("=" * 50)
        
        long_notes = [n for n in notes if n['is_long']]
        
        if not long_notes:
            print("✅ No long notes to test splitting on")
            return
        
        for note in long_notes:
            token_count = note['token_estimate']
            chunks_needed = max(2, int(token_count / 400) + 1)
            
            print(f"\n📄 Note ({note['number']}):")
            print(f"   Current size: {note['word_count']} words (~{token_count:.0f} tokens)")
            print(f"   Splitting strategy: {chunks_needed} chunks")
            print(f"   Target per chunk: ~{token_count/chunks_needed:.0f} tokens")
            
            # Simulate chunk titles
            for i in range(chunks_needed):
                print(f"     Chunk {i+1}: 'Note ({note['number']}) - Del {i+1} af {chunks_needed}'")
        
        print(f"\n💡 LLM SPLITTING BENEFITS:")
        print(f"   - Intelligent topic-based splitting")
        print(f"   - Preserves legal coherence")
        print(f"   - Creates searchable chunk titles")
        print(f"   - Maintains cross-references")

def main():
    chunker = TestDBOChunker()
    
    # Test på DBO dokumentet
    doc_path = "rå filer/Den nordiske dobbeltbeskatningsoverenskomst.docx"
    
    print(f"🧪 DBO CHUNKER TEST")
    print(f"Testing with: {doc_path}")
    
    result = chunker.test_structure_analysis(doc_path)
    
    if result and result['notes']:
        chunker.test_note_splitting_strategy(result['notes'])
    
    print(f"\n🎯 CONCLUSION:")
    if result:
        total_articles = len(result['articles'])
        total_notes = len(result['notes'])
        long_notes = len(result['long_notes'])
        
        print(f"   ✅ DBO structure successfully analyzed")
        print(f"   📊 {total_articles} articles, {total_notes} notes")
        
        if long_notes > 0:
            print(f"   ⚠️  {long_notes} notes need LLM splitting")
            print(f"   💡 Intelligent chunking strategy REQUIRED")
        else:
            print(f"   ✅ All notes are reasonable length")
        
        print(f"   🚀 Ready to implement full DBO chunker!")
    else:
        print(f"   ❌ Test failed - check document path and format")

if __name__ == "__main__":
    main() 