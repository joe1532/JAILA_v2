#!/usr/bin/env python3
"""
Test Enhanced Multi-part Query Detection and Handling
Tests the improved multi-part query system with various question types.
"""

import sys
import os

# Add project root to path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

from core.simple_rag import SimpleRAG, RAGConfig
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_multipart_queries():
    """Test enhanced multi-part query detection and handling"""
    
    # Initialize SimpleRAG with verbose mode
    config = RAGConfig(
        max_documents=8,  # More documents for multi-part queries
        verbose=True,
        search_type="auto"
    )
    
    rag = SimpleRAG(config)
    
    # Test cases for different types of multi-part queries
    test_queries = [
        # 1. Multiple question words
        "Hvad er kildeskattelovens § 7? Og hvad betyder ligningslovens § 15?",
        
        # 2. Semicolon separation
        "Hvad er forskellen på § 1 og § 7; Hvornår indtræder skattepligt?",
        
        # 3. Enumerated questions
        "1. Hvad er aktieavancebeskatning? 2. Hvordan beregnes skattepligtig indkomst?",
        
        # 4. Complex conjunctions
        "Hvad er kildeskattelovens § 1, samtidig hvad betyder dette for skattepligt?",
        
        # 5. Multiple laws (should be detected as separate contexts)
        "Kildeskattelovens § 7 og ligningslovens § 15 P",
        
        # 6. Comparison (should NOT be split - single query)
        "Hvad er forskellen på kildeskattelovens § 1 og § 7?",
        
        # 7. Complex multi-part with different question types
        "Hvad er skattepligt? Desuden, hvordan beregnes indkomstskat? Også, hvornår skal man betale?",
        
        # 8. Single complex question (should NOT be split)
        "Hvad er de juridiske implikationer af kildeskattelovens § 7, stk. 1 for fysiske personer?"
    ]
    
    print("🧪 TESTING ENHANCED MULTI-PART QUERY DETECTION")
    print("=" * 80)
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n📋 TEST {i}: '{query}'")
        print("-" * 60)
        
        try:
            # Process query
            response = rag.ask(query)
            
            # Display results
            print(f"✅ SUCCESS")
            print(f"📊 Confidence: {response.confidence:.2f}")
            print(f"🏷️  Template: {response.metadata.get('template_used', 'unknown')}")
            print(f"📚 Documents: {response.metadata.get('document_count', 0)}")
            
            # Multi-part specific metadata
            if response.metadata.get('template_used') == 'multipart':
                print(f"🔄 Sub-queries: {response.metadata.get('sub_queries', 0)}")
                print(f"✅ Successful: {response.metadata.get('successful_sub_queries', 0)}")
                print(f"📖 Total docs found: {response.metadata.get('total_documents_found', 0)}")
                print(f"⭐ Avg doc quality: {response.metadata.get('avg_doc_quality', 0):.2f}")
            
            # Show answer preview
            answer_preview = response.answer[:200] + "..." if len(response.answer) > 200 else response.answer
            print(f"💬 Answer preview: {answer_preview}")
            
        except Exception as e:
            print(f"❌ FAILED: {e}")
        
        print()
    
    print("🏁 MULTI-PART QUERY TESTING COMPLETED")

def test_detection_patterns():
    """Test specific detection patterns"""
    
    config = RAGConfig(verbose=True)
    rag = SimpleRAG(config)
    
    print("\n🔍 TESTING DETECTION PATTERNS")
    print("=" * 50)
    
    # Test detection without full processing
    detection_tests = [
        ("Hvad er § 1? Og hvad er § 2?", True, "Multiple questions"),
        ("Hvad er forskellen på § 1 og § 2?", False, "Comparison query"),
        ("1. Hvad er skattepligt? 2. Hvordan beregnes skat?", True, "Enumerated"),
        ("Hvad er kildeskattelovens § 1 samtidig hvad betyder ligningslovens § 2?", True, "Complex conjunction"),
        ("Kildeskattelovens § 1 og ligningslovens § 2", False, "Multiple laws without clear separation"),
        ("Hvad er skattepligt for fysiske personer?", False, "Single complex question")
    ]
    
    for query, expected, description in detection_tests:
        is_multipart, sub_queries = rag._detect_multipart_query(query)
        
        status = "✅" if is_multipart == expected else "❌"
        print(f"{status} {description}")
        print(f"   Query: '{query}'")
        print(f"   Expected: {expected}, Got: {is_multipart}")
        if is_multipart:
            print(f"   Sub-queries ({len(sub_queries)}):")
            for i, sub in enumerate(sub_queries, 1):
                print(f"     {i}. '{sub}'")
        print()

if __name__ == "__main__":
    print("🚀 STARTING ENHANCED MULTI-PART RAG TESTING")
    print("="*80)
    
    try:
        # Test detection patterns first
        test_detection_patterns()
        
        # Test full multi-part query processing
        test_multipart_queries()
        
    except KeyboardInterrupt:
        print("\n⏹️  Testing interrupted by user")
    except Exception as e:
        print(f"\n💥 Testing failed with error: {e}")
        import traceback
        traceback.print_exc() 