#!/usr/bin/env python3
"""
Quick Nordic DBO Document Analysis
"""

from docx import Document
import re

def analyze_dbo():
    """Analyze the Nordic DBO document"""
    
    print("📄 NORDIC DBO DOCUMENT ANALYSIS")
    print("=" * 50)
    
    try:
        doc = Document("Den nordiske dobbeltbeskatningsoverenskomst.docx")
        
        # Basic statistics
        total_paragraphs = len(doc.paragraphs)
        non_empty = [p for p in doc.paragraphs if p.text.strip()]
        
        print(f"📊 BASIC STATISTICS:")
        print(f"   Total paragraphs: {total_paragraphs}")
        print(f"   Non-empty paragraphs: {len(non_empty)}")
        
        # Sample structure
        print(f"\n📋 DOCUMENT STRUCTURE (First 30 paragraphs):")
        print("-" * 60)
        
        articles = []
        for i, p in enumerate(non_empty[:30]):
            text = p.text.strip()
            print(f"{i+1:2d}. {text[:80]}{'...' if len(text) > 80 else ''}")
            
            # Check for articles
            if re.match(r'Artikel\s+\d+', text, re.IGNORECASE):
                articles.append(text)
        
        print(f"\n📖 ARTICLES FOUND:")
        for article in articles:
            print(f"   {article}")
            
        # Check for common patterns
        full_text = ' '.join([p.text for p in doc.paragraphs]).lower()
        
        key_terms = [
            'artikel', 'stk.', 'dobbeltbeskatning', 'skattemæssigt hjemsted',
            'fast driftssted', 'indkomst', 'udbytte', 'renter', 'lempelse'
        ]
        
        print(f"\n🎯 KEY TERMS:")
        for term in key_terms:
            count = full_text.count(term)
            print(f"   {term}: {count}")
            
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    analyze_dbo() 