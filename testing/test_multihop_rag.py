#!/usr/bin/env python3
"""
Test Multi-hop RAG System
Tests sequential query decomposition and answer aggregation for complex legal queries.
"""

import sys
import os

# Add project root to path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

from core.multihop_rag import MultihopRAG, RAGConfig
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_multihop_queries():
    """Test multi-hop reasoning with complex legal queries"""
    
    # Initialize MultihopRAG
    config = RAGConfig(
        max_documents=6,
        verbose=True,
        search_type="auto"
    )
    
    multihop_rag = MultihopRAG(config)
    
    # Test cases for multi-hop reasoning
    test_queries = [
        # 1. Simple query (should use single-hop)
        "Kildeskattelovens § 7",
        
        # 2. Causal relationship (should trigger multi-hop)
        "Hvordan påvirker bopæl skattepligten i Danmark?",
        
        # 3. Complex comparison (should trigger multi-hop)
        "Hvad er forskellen mellem kildeskattelovens § 1 og § 7 og hvilke praktiske konsekvenser har det?",
        
        # 4. Multi-aspect query (should trigger multi-hop)
        "Hvilke regler gælder for personalegoder, hvordan beregnes værdien og hvad er de skattemæssige konsekvenser?",
        
        # 5. Sequential reasoning (should trigger multi-hop)
        "Hvilke betingelser skal være opfyldt for skattepligt og hvordan påvirker det beregningen af skat?",
        
        # 6. Very complex query (should trigger multi-hop)
        "Sammenhængen mellem kildeskattelovens bestemmelser om skattepligt og ligningslovens regler for fradrag for hjemmekontor"
    ]
    
    print("🧪 TESTING MULTI-HOP RAG SYSTEM")
    print("=" * 80)
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n📋 TEST {i}: '{query}'")
        print("-" * 60)
        
        try:
            # Process query with multi-hop
            response = multihop_rag.ask(query)
            
            # Display results
            print(f"✅ SUCCESS")
            print(f"📊 Total Confidence: {response.total_confidence:.2f}")
            print(f"🏷️  Multi-hop Type: {response.metadata.get('multihop_type', 'unknown')}")
            print(f"🔄 Complexity: {response.metadata.get('complexity', 'unknown')}")
            print(f"🔗 Total Hops: {response.metadata.get('total_hops', 0)}")
            print(f"📚 Total Documents: {response.metadata.get('total_documents', 0)}")
            
            if response.metadata.get('multihop_type') == 'sequential':
                print(f"⭐ Avg Hop Confidence: {response.metadata.get('avg_hop_confidence', 0):.2f}")
                
                # Show hop details
                print(f"🔗 Reasoning Chain:")
                for j, hop in enumerate(response.hops, 1):
                    print(f"   Hop {j}: '{hop.query[:50]}...' (conf: {hop.confidence:.2f}, docs: {len(hop.documents)})")
            
            # Show final answer preview
            answer_preview = response.final_answer[:300] + "..." if len(response.final_answer) > 300 else response.final_answer
            print(f"💬 Final Answer preview: {answer_preview}")
            
        except Exception as e:
            print(f"❌ FAILED: {e}")
        
        print()
    
    print("🏁 MULTI-HOP RAG TESTING COMPLETED")

def test_complexity_detection():
    """Test query complexity detection logic"""
    
    config = RAGConfig(verbose=True)
    multihop_rag = MultihopRAG(config)
    
    print("\n🔍 TESTING COMPLEXITY DETECTION")
    print("=" * 50)
    
    # Test cases for complexity detection
    complexity_tests = [
        ("Kildeskattelovens § 7", "LAV", False, "Simple paragraph lookup"),
        ("Hvad er skattepligt?", "LAV", False, "Simple definition"),
        ("Hvordan påvirker bopæl skattepligten?", "HIGH", True, "Causal relationship"),
        ("Forskellen mellem § 1 og § 7 og konsekvenserne", "HIGH", True, "Comparison + consequences"),
        ("Hvilke regler gælder for personalegoder og hvordan beregnes det?", "MEDIUM", True, "Multiple aspects"),
        ("Sammenhængen mellem kildeskatteloven og ligningsloven", "HIGH", True, "Relationship query"),
        ("§ 1, § 7 og § 15 - alle bestemmelser", "MEDIUM", True, "Multiple paragraphs"),
        ("Hvad betyder kildeskattelovens § 7 for fysiske personer?", "MEDIUM", True, "Implications"),
    ]
    
    for query, expected_complexity, expected_multihop, description in complexity_tests:
        complexity, should_use_multihop = multihop_rag._analyze_query_complexity(query)
        
        complexity_match = complexity == expected_complexity
        multihop_match = should_use_multihop == expected_multihop
        
        status = "✅" if (complexity_match and multihop_match) else "❌"
        print(f"{status} {description}")
        print(f"   Query: '{query}'")
        print(f"   Expected: {expected_complexity}, {expected_multihop}")
        print(f"   Got: {complexity}, {should_use_multihop}")
        if not (complexity_match and multihop_match):
            print(f"   ⚠️  Mismatch detected!")
        print()

def test_single_vs_multihop():
    """Test the difference between single-hop and multi-hop responses"""
    
    config = RAGConfig(verbose=True)
    multihop_rag = MultihopRAG(config)
    
    print("\n🔄 TESTING SINGLE-HOP VS MULTI-HOP")
    print("=" * 50)
    
    test_query = "Hvordan påvirker bopæl skattepligten og hvilke undtagelser findes der?"
    
    print(f"Query: '{test_query}'")
    print()
    
    try:
        response = multihop_rag.ask(test_query)
        
        if response.metadata.get('multihop_type') == 'sequential':
            print("🔗 MULTI-HOP PROCESSING TRIGGERED")
            print(f"   Hops: {len(response.hops)}")
            print(f"   Total Confidence: {response.total_confidence:.2f}")
            
            for i, hop in enumerate(response.hops, 1):
                print(f"   Hop {i}: {hop.query}")
                print(f"     - Documents: {len(hop.documents)}")
                print(f"     - Confidence: {hop.confidence:.2f}")
                print(f"     - Complete: {hop.is_complete}")
                print()
        else:
            print("📋 SINGLE-HOP PROCESSING USED")
            print(f"   Type: {response.metadata.get('multihop_type')}")
            print(f"   Reason: {response.metadata.get('conversion_reason', 'N/A')}")
    
    except Exception as e:
        print(f"❌ Test failed: {e}")

if __name__ == "__main__":
    print("🚀 STARTING MULTI-HOP RAG TESTING")
    print("="*80)
    
    try:
        # Test complexity detection first
        test_complexity_detection()
        
        # Test single vs multi-hop decision making
        test_single_vs_multihop()
        
        # Test full multi-hop processing
        test_multihop_queries()
        
    except KeyboardInterrupt:
        print("\n⏹️  Testing interrupted by user")
    except Exception as e:
        print(f"\n💥 Testing failed with error: {e}")
        import traceback
        traceback.print_exc() 