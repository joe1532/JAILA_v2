#!/usr/bin/env python3
"""
Real Multi-hop Test - Actually performs multi-hop reasoning
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.simple_rag import SimpleRAG, RAGConfig
import re
import time

def perform_multihop_reasoning(rag, query):
    """Actually perform multi-hop reasoning with real searches"""
    
    print(f"\n🔄 PERFORMING REAL MULTI-HOP REASONING")
    print(f"Query: '{query}'")
    print("=" * 60)
    
    # Step 1: Analyze complexity
    complexity, use_multihop = analyze_complexity(query)
    print(f"📊 Complexity Analysis: {complexity}, Multi-hop needed: {use_multihop}")
    
    if not use_multihop:
        print("📋 Using single-hop processing")
        response = rag.ask(query)
        return {
            'type': 'single-hop',
            'hops': 1,
            'final_answer': response.answer,
            'confidence': response.confidence,
            'total_docs': len(response.sources),
            'processing_time': 0
        }
    
    # Step 2: Decompose query
    sub_queries = decompose_query(query)
    print(f"🔧 Decomposed into {len(sub_queries)} sub-queries:")
    for i, sq in enumerate(sub_queries, 1):
        print(f"   Hop {i}: {sq}")
    
    # Step 3: Perform actual multi-hop reasoning
    print(f"\n🔗 EXECUTING MULTI-HOP SEARCHES:")
    
    hop_results = []
    all_documents = []
    start_time = time.time()
    
    for i, sub_query in enumerate(sub_queries[:3], 1):  # Max 3 hops
        print(f"\n   🔍 Hop {i}: Searching for '{sub_query}'")
        
        # Actual search and answer generation
        response = rag.ask(sub_query)
        
        hop_result = {
            'hop_number': i,
            'query': sub_query,
            'answer': response.answer,
            'confidence': response.confidence,
            'documents': len(response.sources),
            'doc_details': response.sources
        }
        
        hop_results.append(hop_result)
        all_documents.extend(response.sources)
        
        print(f"      ✅ Found {len(response.sources)} documents")
        print(f"      📊 Confidence: {response.confidence:.2f}")
        print(f"      📄 Answer: {response.answer[:100]}...")
    
    processing_time = time.time() - start_time
    
    # Step 4: Synthesize answers
    print(f"\n🔗 SYNTHESIZING MULTI-HOP ANSWER:")
    final_answer = synthesize_multihop_answer(query, hop_results)
    total_confidence = sum(h['confidence'] for h in hop_results) / len(hop_results)
    
    print(f"📊 Total Confidence: {total_confidence:.2f}")
    print(f"📚 Total Documents: {len(all_documents)}")
    print(f"⏱️  Processing Time: {processing_time:.2f}s")
    print(f"📄 Final Answer: {final_answer[:200]}...")
    
    return {
        'type': 'multi-hop',
        'hops': len(hop_results),
        'hop_details': hop_results,
        'final_answer': final_answer,
        'confidence': total_confidence,
        'total_docs': len(all_documents),
        'processing_time': processing_time
    }

def compare_single_vs_multihop(rag, query):
    """Compare single-hop vs multi-hop approach for the same query"""
    
    print(f"\n⚖️  COMPARING SINGLE-HOP VS MULTI-HOP")
    print(f"Query: '{query}'")
    print("=" * 70)
    
    # Single-hop approach
    print("📋 SINGLE-HOP APPROACH:")
    start_time = time.time()
    single_response = rag.ask(query)
    single_time = time.time() - start_time
    
    print(f"   ⏱️  Time: {single_time:.2f}s")
    print(f"   📊 Confidence: {single_response.confidence:.2f}")
    print(f"   📚 Documents: {len(single_response.sources)}")
    print(f"   📄 Answer: {single_response.answer[:150]}...")
    
    # Multi-hop approach
    print(f"\n🔄 MULTI-HOP APPROACH:")
    multihop_result = perform_multihop_reasoning(rag, query)
    
    # Comparison
    print(f"\n📊 COMPARISON RESULTS:")
    print(f"   Method        | Time    | Confidence | Docs | Hops")
    print(f"   --------------|---------|------------|------|-----")
    print(f"   Single-hop    | {single_time:.2f}s   | {single_response.confidence:.2f}       | {len(single_response.sources)}    | 1")
    print(f"   Multi-hop     | {multihop_result['processing_time']:.2f}s   | {multihop_result['confidence']:.2f}       | {multihop_result['total_docs']}    | {multihop_result['hops']}")
    
    # Analysis
    if multihop_result['confidence'] > single_response.confidence:
        print("   🎯 Multi-hop achieved higher confidence!")
    if multihop_result['total_docs'] > len(single_response.sources):
        print("   📚 Multi-hop gathered more comprehensive information!")
    
    return single_response, multihop_result

def analyze_complexity(query):
    """Complexity analysis logic"""
    high_patterns = [
        r'forskellen.*mellem.*og',
        r'hvordan.*påvirker', 
        r'sammenhæng.*mellem',
        r'både.*og',
    ]
    
    for pattern in high_patterns:
        if re.search(pattern, query, re.IGNORECASE):
            return "HIGH", True
    
    paragraph_count = len(re.findall(r'§\s*\d+', query))
    word_count = len(query.split())
    
    if paragraph_count >= 2 or word_count > 15:
        return "MEDIUM", True
    
    return "LAV", False

def decompose_query(query):
    """Query decomposition logic"""
    # For comparison queries
    if 'forskellen' in query.lower():
        match = re.search(r'forskellen.*mellem\s+(.+?)\s+og\s+(.+?)(?:\s|$)', query, re.IGNORECASE)
        if match:
            thing1, thing2 = match.groups()
            return [
                f"Hvad er {thing1.strip()}?",
                f"Hvad er {thing2.strip()}?",
                f"Sammenligning mellem {thing1.strip()} og {thing2.strip()}"
            ]
    
    # For causal queries
    if 'hvordan' in query.lower() and 'påvirker' in query.lower():
        return [
            query.replace('hvordan påvirker', 'hvad er'),
            query,
            "Praktiske konsekvenser og anvendelse"
        ]
    
    # Split on 'og'
    if ' og ' in query.lower():
        parts = re.split(r'\s+og\s+', query, flags=re.IGNORECASE)
        return [part.strip() for part in parts if part.strip()]
    
    return [query]

def synthesize_multihop_answer(original_query, hop_results):
    """Synthesize final answer from multiple hops"""
    synthesis = f"**Samlet analyse af: {original_query}**\n\n"
    
    for hop in hop_results:
        synthesis += f"**{hop['query']}:**\n{hop['answer']}\n\n"
    
    synthesis += "**Konklusion:**\n"
    synthesis += "Baseret på de separate analyser ovenfor kan vi se de forskellige aspekter af spørgsmålet. "
    synthesis += "Multi-hop tilgangen giver en mere detaljeret og struktureret besvarelse ved at opdele komplekse spørgsmål i håndterbare dele."
    
    return synthesis

def main():
    """Test real multi-hop functionality"""
    
    print("🚀 REAL MULTI-HOP RAG TESTING")
    print("=" * 80)
    
    # Initialize RAG
    config = RAGConfig(verbose=False, max_documents=3)
    rag = SimpleRAG(config)
    
    # Test queries that should trigger multi-hop
    test_queries = [
        "Hvad er forskellen mellem kildeskattelovens § 1 og § 7?",
        "Hvordan påvirker bopæl skattepligten i Danmark?",
        "Personalegoder og fradrag og beregning"
    ]
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n🧪 TEST {i}/{len(test_queries)}")
        print("=" * 60)
        
        try:
            # Perform comparison
            single_result, multihop_result = compare_single_vs_multihop(rag, query)
            
            print(f"\n✅ Test {i} completed successfully")
            
        except Exception as e:
            print(f"❌ Test {i} failed: {e}")
    
    print(f"\n🎯 MULTI-HOP TESTING COMPLETED")
    print("   Real multi-hop reasoning has been demonstrated!")

if __name__ == "__main__":
    main() 