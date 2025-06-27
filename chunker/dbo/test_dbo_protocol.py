#!/usr/bin/env python3
"""
Test script for DBO Protocol Analysis functionality
Tester LLM-baseret artikel-reference detection i protokoller
"""

import sys
import os
from pathlib import Path
from docx import Document
import json

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent))

try:
    from dbo_chunker import EnhancedDBOChunker, ProtocolAnalyzer
    print("✅ Successfully imported EnhancedDBOChunker and ProtocolAnalyzer")
except ImportError as e:
    print(f"❌ Import error: {e}")
    print("Make sure dbo_chunker.py is in the same directory")
    sys.exit(1)

def test_protocol_analyzer():
    """Test the protocol analyzer with sample protocol text"""
    print("\n" + "="*60)
    print("🧪 TESTING PROTOCOL ANALYZER")
    print("="*60)
    
    analyzer = ProtocolAnalyzer()
    
    # Sample protocol text with various reference types
    sample_protocol_text = """
    Til artikel 10 (Udbytte)
    
    Det er aftalt, at bestemmelserne i artikel 10, stykke 2, finder anvendelse på udbytte, 
    der udbetales af selskaber, som er hjemmehørende i en kontraherende stat.
    
    For så vidt angår den foregående bestemmelse om kildebeskatning, skal dette forstås 
    således, at satsen ikke må overstige 15 procent af bruttobeløbet.
    
    Denne artikel finder ikke anvendelse på udlodninger fra investeringsforeninger.
    """
    
    # Mock article list
    article_list = [
        {'number': '10', 'title': 'Udbytte'},
        {'number': '11', 'title': 'Renter'},
        {'number': '12', 'title': 'Royalty'},
        {'number': '13', 'title': 'Kapitalgevinster'}
    ]
    
    print("📄 Sample protocol text:")
    print(sample_protocol_text)
    print("\n🔍 Analyzing with LLM...")
    
    try:
        analysis = analyzer.analyze_protocol_section(sample_protocol_text, article_list)
        
        print("\n📊 ANALYSIS RESULTS:")
        print(f"Summary: {analysis.get('summary', 'N/A')}")
        print(f"Key topics: {analysis.get('key_topics', [])}")
        
        print(f"\n🔗 ARTICLE REFERENCES ({len(analysis.get('article_references', []))}):")
        for i, ref in enumerate(analysis.get('article_references', []), 1):
            print(f"  {i}. Article {ref['article_number']}")
            print(f"     Confidence: {ref['confidence']}%")
            print(f"     Type: {ref['reference_type']}")
            print(f"     Evidence: {ref.get('evidence', 'N/A')}")
            print(f"     Keywords: {ref.get('relevant_keywords', [])}")
            print()
        
        print(f"📈 CONFIDENCE SUMMARY:")
        summary = analysis.get('confidence_summary', {})
        print(f"  High confidence (90-100%): {summary.get('high_confidence', 0)}")
        print(f"  Medium confidence (70-89%): {summary.get('medium_confidence', 0)}")
        print(f"  Low confidence (<70%): {summary.get('low_confidence', 0)}")
        print(f"  Total references: {summary.get('total_references', 0)}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error in protocol analysis: {e}")
        return False

def test_protocol_detection():
    """Test protocol section detection"""
    print("\n" + "="*60)
    print("🔍 TESTING PROTOCOL SECTION DETECTION")
    print("="*60)
    
    chunker = EnhancedDBOChunker()
    
    # Sample paragraphs with protocol section
    sample_paragraphs = [
        "Den nordiske dobbeltbeskatningsoverenskomst",
        "",
        "Artikel 1. - Omfattede personer",
        "Denne overenskomst finder anvendelse på personer...",
        "",
        "Artikel 2. - Omfattede skatter", 
        "Denne overenskomst finder anvendelse på skatter...",
        "",
        "PROTOKOL",
        "",
        "1. Til artikel 1",
        "Det er aftalt, at bestemmelsen i artikel 1...",
        "",
        "2. Til artikel 2 og 3",
        "For så vidt angår de foregående bestemmelser...",
        "",
        "3. Generelle bestemmelser",
        "Parterne er enige om følgende fortolkning..."
    ]
    
    print("📄 Sample document structure:")
    for i, para in enumerate(sample_paragraphs):
        if para.strip():
            print(f"  {i}: {para}")
    
    # Test protocol detection
    protocol_start = chunker.find_protocol_section(sample_paragraphs)
    
    if protocol_start is not None:
        print(f"\n✅ Protocol section found at paragraph {protocol_start}")
        print(f"Protocol starts with: '{sample_paragraphs[protocol_start]}'")
        
        # Test protocol section extraction
        protocol_paragraphs = sample_paragraphs[protocol_start:]
        protocol_sections = chunker.extract_protocol_sections(protocol_paragraphs)
        
        print(f"\n📝 Extracted {len(protocol_sections)} protocol sections:")
        for i, section in enumerate(protocol_sections, 1):
            print(f"  Section {i}:")
            print(f"    Header: {section['header']}")
            print(f"    Text length: {len(section['text'])} chars")
            print(f"    Paragraphs: {len(section['paragraphs'])}")
            print()
        
        return True
    else:
        print("❌ No protocol section found")
        return False

def test_complete_dbo_processing():
    """Test complete DBO processing with protocol"""
    print("\n" + "="*60)
    print("🏗️ TESTING COMPLETE DBO PROCESSING")
    print("="*60)
    
    # Check if DBO file exists
    dbo_file = Path("rå filer/Den nordiske dobbeltbeskatningsoverenskomst.docx")
    
    if not dbo_file.exists():
        print(f"❌ DBO file not found: {dbo_file}")
        print("Skipping complete processing test")
        return False
    
    print(f"📄 Processing file: {dbo_file}")
    
    try:
        # Read document
        doc = Document(dbo_file)
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        
        print(f"📖 Document loaded: {len(paragraphs)} paragraphs")
        
        # Process with enhanced chunker
        chunker = EnhancedDBOChunker()
        chunks = chunker.process_complete_dbo(paragraphs)
        
        # Analyze results
        article_chunks = [c for c in chunks if c.get('type') == 'artikel']
        note_chunks = [c for c in chunks if c.get('type') == 'note']
        protocol_chunks = [c for c in chunks if c.get('type') == 'protokol']
        
        print(f"\n📊 PROCESSING RESULTS:")
        print(f"  Total chunks: {len(chunks)}")
        print(f"  Article chunks: {len(article_chunks)}")
        print(f"  Note chunks: {len(note_chunks)}")
        print(f"  Protocol chunks: {len(protocol_chunks)}")
        
        # Analyze protocol chunks specifically
        if protocol_chunks:
            print(f"\n📜 PROTOCOL ANALYSIS:")
            for i, protocol in enumerate(protocol_chunks, 1):
                print(f"  Protocol {i}:")
                print(f"    Section: {protocol.get('protokol_section', 'N/A')}")
                print(f"    Heading: {protocol.get('heading', 'N/A')}")
                print(f"    Word count: {protocol.get('word_count', 0)}")
                print(f"    Token estimate: {protocol.get('token_estimate', 0)}")
                
                # Article references
                refs = protocol.get('article_references', [])
                if refs:
                    print(f"    Article references ({len(refs)}):")
                    for ref in refs:
                        conf = ref.get('confidence', 0)
                        ref_type = ref.get('reference_type', 'unknown')
                        print(f"      Article {ref['article_number']}: {conf}% ({ref_type})")
                else:
                    print(f"    No article references found")
                
                # Cross-references
                cross_refs = protocol.get('related_article_chunks', [])
                if cross_refs:
                    print(f"    Linked to {len(cross_refs)} article chunks")
                
                print()
        else:
            print("\n❌ No protocol chunks found")
        
        # Analyze relationships
        print(f"\n🔗 RELATIONSHIP ANALYSIS:")
        articles_with_protocol = [a for a in article_chunks if a.get('related_protocol_chunks')]
        protocols_with_articles = [p for p in protocol_chunks if p.get('related_article_chunks')]
        
        print(f"  Articles linked to protocols: {len(articles_with_protocol)}")
        print(f"  Protocols linked to articles: {len(protocols_with_articles)}")
        
        # Show some examples
        if articles_with_protocol:
            print(f"\n  Example article-protocol links:")
            for article in articles_with_protocol[:3]:
                article_id = article.get('article_number', 'N/A')
                protocol_count = len(article.get('related_protocol_chunks', []))
                print(f"    Article {article_id} → {protocol_count} protocol chunks")
        
        # Save sample output
        output_file = Path("output/dbo_protocol_test_output.json")
        output_file.parent.mkdir(exist_ok=True)
        
        # Save first protocol chunk as sample
        if protocol_chunks:
            sample_data = {
                'protocol_chunk_sample': protocol_chunks[0],
                'statistics': {
                    'total_chunks': len(chunks),
                    'article_chunks': len(article_chunks),
                    'note_chunks': len(note_chunks),
                    'protocol_chunks': len(protocol_chunks),
                    'articles_with_protocol': len(articles_with_protocol),
                    'protocols_with_articles': len(protocols_with_articles)
                }
            }
            
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(sample_data, f, ensure_ascii=False, indent=2)
            
            print(f"\n💾 Sample output saved to: {output_file}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error in complete processing: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run all protocol tests"""
    print("🧪 DBO PROTOCOL FUNCTIONALITY TESTS")
    print("Testing LLM-based artikel-reference detection")
    
    tests = [
        ("Protocol Analyzer", test_protocol_analyzer),
        ("Protocol Detection", test_protocol_detection),
        ("Complete DBO Processing", test_complete_dbo_processing)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        try:
            success = test_func()
            results.append((test_name, success))
        except Exception as e:
            print(f"❌ Test '{test_name}' failed with exception: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "="*60)
    print("📋 TEST SUMMARY")
    print("="*60)
    
    passed = sum(1 for _, success in results if success)
    total = len(results)
    
    for test_name, success in results:
        status = "✅ PASSED" if success else "❌ FAILED"
        print(f"{test_name}: {status}")
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! Protocol functionality is working correctly.")
    else:
        print("⚠️ Some tests failed. Check the output above for details.")

if __name__ == "__main__":
    main() 