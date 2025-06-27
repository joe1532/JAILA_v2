#!/usr/bin/env python3
"""
Detailed Nordic DBO Document Analysis
====================================
Comprehensive analysis for chunking strategy development
"""

from docx import Document
import re
from collections import defaultdict

def detailed_dbo_analysis():
    """Perform detailed analysis of the Nordic DBO document"""
    
    print("📄 DETAILED NORDIC DBO ANALYSIS")
    print("=" * 60)
    
    try:
        doc = Document("Den nordiske dobbeltbeskatningsoverenskomst.docx")
        
        # Initialize collections
        articles = []
        sections = []
        paragraphs_with_refs = []
        structure_elements = []
        
        # Patterns
        article_pattern = re.compile(r'Artikel\s+(\d+)', re.IGNORECASE)
        section_pattern = re.compile(r'Stk\.\s*(\d+)', re.IGNORECASE)
        letter_pattern = re.compile(r'^([a-z])\)\s+', re.IGNORECASE)
        number_pattern = re.compile(r'^(\d+)\)\s+')
        
        # Process all paragraphs
        for i, paragraph in enumerate(doc.paragraphs):
            text = paragraph.text.strip()
            if not text:
                continue
                
            # Check for articles
            article_match = article_pattern.match(text)
            if article_match:
                articles.append({
                    'number': article_match.group(1),
                    'text': text,
                    'paragraph_index': i,
                    'length': len(text)
                })
                structure_elements.append(f"ARTIKEL_{article_match.group(1)}")
                
            # Check for sections (stk.)
            section_match = section_pattern.match(text)
            if section_match:
                sections.append({
                    'number': section_match.group(1),
                    'text': text,
                    'paragraph_index': i,
                    'length': len(text)
                })
                structure_elements.append(f"STK_{section_match.group(1)}")
                
            # Check for letter enumeration
            letter_match = letter_pattern.match(text)
            if letter_match:
                structure_elements.append(f"LETTER_{letter_match.group(1)}")
                
            # Check for number enumeration
            number_match = number_pattern.match(text)
            if number_match:
                structure_elements.append(f"NUMBER_{number_match.group(1)}")
        
        # Report findings
        print(f"📊 STRUCTURAL ELEMENTS:")
        print(f"   Total paragraphs: {len(doc.paragraphs)}")
        print(f"   Articles found: {len(articles)}")
        print(f"   Sections (stk.) found: {len(sections)}")
        
        print(f"\n📖 ARTICLES (First 15):")
        for article in articles[:15]:
            print(f"   Artikel {article['number']}: {article['text'][:60]}...")
        if len(articles) > 15:
            print(f"   ... and {len(articles) - 15} more articles")
        
        print(f"\n📝 SECTIONS/STK (First 10):")
        for section in sections[:10]:
            print(f"   Stk. {section['number']}: {section['text'][:50]}...")
        if len(sections) > 10:
            print(f"   ... and {len(sections) - 10} more sections")
        
        # Analyze article lengths
        if articles:
            article_lengths = [art['length'] for art in articles]
            avg_length = sum(article_lengths) / len(article_lengths)
            print(f"\n📏 ARTICLE LENGTH ANALYSIS:")
            print(f"   Average article length: {avg_length:.0f} characters")
            print(f"   Shortest article: {min(article_lengths)} characters")
            print(f"   Longest article: {max(article_lengths)} characters")
        
        # Check for specific DBO patterns
        full_text = ' '.join([p.text for p in doc.paragraphs]).lower()
        
        dbo_specific_terms = {
            'structural': ['artikel', 'stk.', 'litra', 'nr.'],
            'tax_concepts': ['dobbeltbeskatning', 'skattemæssigt hjemsted', 'fast driftssted'],
            'income_types': ['indkomst', 'udbytte', 'renter', 'royalty', 'gevinst'],
            'procedures': ['lempelse', 'fremgangsmåde', 'gensidig aftale', 'kompetent myndighed'],
            'subjects': ['person', 'selskab', 'pensioner', 'studerende', 'offentlige tjenester']
        }
        
        print(f"\n🎯 DBO TERM ANALYSIS:")
        for category, terms in dbo_specific_terms.items():
            print(f"   {category.upper()}:")
            for term in terms:
                count = full_text.count(term)
                print(f"     {term}: {count}")
        
        # Look for cross-references
        cross_ref_patterns = [
            r'artikel\s+\d+', r'stk\.\s*\d+', r'litra\s+[a-z]',
            r'denne artikel', r'foregående stykke', r'følgende artikel'
        ]
        
        cross_refs = []
        for pattern in cross_ref_patterns:
            matches = re.findall(pattern, full_text, re.IGNORECASE)
            cross_refs.extend(matches)
        
        print(f"\n🔗 CROSS-REFERENCES:")
        print(f"   Total cross-references found: {len(cross_refs)}")
        ref_counts = defaultdict(int)
        for ref in cross_refs:
            ref_counts[ref.lower()] += 1
        
        for ref, count in sorted(ref_counts.items(), key=lambda x: x[1], reverse=True)[:10]:
            print(f"     {ref}: {count}")
        
        # Chunking recommendations
        print(f"\n💡 CHUNKING STRATEGY RECOMMENDATIONS:")
        print(f"   1. ARTICLE-BASED CHUNKS: Each artikel as separate chunk")
        print(f"   2. SECTION-BASED SUB-CHUNKS: Stk. as sub-elements within articles")
        print(f"   3. HIERARCHICAL STRUCTURE: Maintain artikel -> stk. -> litra hierarchy")
        print(f"   4. CROSS-REFERENCE SUPPORT: Include reference resolution")
        print(f"   5. SEMANTIC SEARCH: DBO-specific terms for enhanced findability")
        
        return {
            'articles': articles,
            'sections': sections,
            'structure_elements': structure_elements,
            'cross_references': cross_refs,
            'dbo_terms': dbo_specific_terms
        }
        
    except Exception as e:
        print(f"❌ Error in detailed analysis: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    detailed_dbo_analysis() 