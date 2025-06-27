#!/usr/bin/env python3
"""
Test Multi-hop RAG with Comprehensive Logging
Demonstrates the complete logging system that documents every step of the multi-hop process
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.multihop_rag import MultihopRAG
from core.simple_rag import RAGConfig
from core.multihop_logger import multihop_logger
import time

def test_logged_multihop():
    """Test multi-hop RAG with comprehensive logging"""
    
    print("🔬 TESTING MULTI-HOP RAG WITH COMPREHENSIVE LOGGING")
    print("=" * 80)
    
    # Initialize MultihopRAG with logging enabled
    config = RAGConfig(verbose=True, max_documents=4)
    multihop = MultihopRAG(config, enable_logging=True)
    
    # Test query
    test_query = "Hvad er forskellen mellem kildeskattelovens § 1 og § 7?"
    
    print(f"🔍 Test Query: '{test_query}'")
    print()
    
    # Execute multi-hop query
    start_time = time.time()
    result = multihop.ask(test_query)
    execution_time = time.time() - start_time
    
    print(f"\n✅ Query completed in {execution_time:.1f}s")
    print()
    
    # Show result summary
    print("📊 RESULT SUMMARY:")
    print(f"   Complexity: {result.complexity.value}")
    print(f"   Sub-questions: {len(result.sub_questions)}")
    print(f"   Hops executed: {len(result.hop_results)}")
    print(f"   Total documents: {result.total_documents}")
    print(f"   Average confidence: {result.total_confidence:.2f}")
    print()
    
    print("🔍 SUB-QUESTIONS GENERATED:")
    for i, question in enumerate(result.sub_questions, 1):
        print(f"   {i}. {question}")
    print()
    
    print("🔗 HOP RESULTS:")
    for hop in result.hop_results:
        print(f"   Hop {hop.hop_number}: {hop.question}")
        print(f"      Confidence: {hop.confidence:.2f}")
        print(f"      Documents: {len(hop.documents)}")
        print(f"      Answer: {hop.answer[:100]}...")
        print()
    
    print("🎯 FINAL ANSWER:")
    print(f"   {result.final_answer[:200]}...")
    print()
    
    # Get the latest session logs
    print("📝 LOGGING INFORMATION:")
    sessions = multihop_logger.list_recent_sessions(1)
    if sessions:
        latest_session = sessions[0]
        print(f"   Session ID: {latest_session['session_id']}")
        print(f"   Log files created for detailed analysis")
        print(f"   Use 'python log_viewer.py show {latest_session['session_id']}' to view details")
        print(f"   Use 'python log_viewer.py show {latest_session['session_id']} --full' for complete log")
        print()
        
        # Show chunk file locations
        print("📚 CHUNK FILES CREATED:")
        for i in range(1, len(result.hop_results) + 1):
            print(f"   logs/chunks/{latest_session['session_id']}_hop_{i}.json")
        print()
        
        return latest_session['session_id']
    
    return None

def demonstrate_log_analysis(session_id: str):
    """Demonstrate log analysis capabilities"""
    
    print("🔍 DEMONSTRATING LOG ANALYSIS")
    print("=" * 60)
    
    # Show session summary
    print("1. SESSION SUMMARY:")
    os.system(f'python log_viewer.py show {session_id}')
    
    print("\n" + "=" * 60)
    print("2. DETAILED CHUNKS FOR HOP 1:")
    os.system(f'python log_viewer.py chunks {session_id} 1')
    
    print("\n" + "=" * 60)
    print("3. RECENT SESSIONS LIST:")
    os.system('python log_viewer.py list --limit 5')

if __name__ == "__main__":
    print("🚀 STARTING LOGGED MULTI-HOP RAG TEST")
    print()
    
    # Run the test
    session_id = test_logged_multihop()
    
    if session_id:
        print("\n" + "🔍 LOG ANALYSIS DEMONSTRATION")
        print("=" * 80)
        demonstrate_log_analysis(session_id)
        
        print(f"\n📋 AVAILABLE LOG VIEWER COMMANDS:")
        print(f"   python log_viewer.py list                    # List recent sessions")
        print(f"   python log_viewer.py show {session_id}       # Show session summary")
        print(f"   python log_viewer.py show {session_id} --full # Show complete details")
        print(f"   python log_viewer.py chunks {session_id} 1   # Show chunks for hop 1")
        print(f"   python log_viewer.py performance             # Analyze performance")
        print(f"   python log_viewer.py search 'kildeskat'      # Search sessions")
    
    print(f"\n🎯 COMPREHENSIVE LOGGING DEMONSTRATION COMPLETED!")
    print(f"   All multi-hop processes are now fully documented")
    print(f"   Every query decomposition, search, and chunk is logged")
    print(f"   Use log_viewer.py to analyze and debug the process") 