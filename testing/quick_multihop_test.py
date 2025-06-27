#!/usr/bin/env python3
"""
Quick Multi-hop Test
Demonstrates multi-hop reasoning using the existing SimpleRAG system
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.simple_rag import SimpleRAG, RAGConfig
import re
from typing import List, Tuple

def analyze_query_complexity(query: str) -> Tuple[str, bool]:
    """Analyze if query needs multi-hop reasoning"""
    
    # Check for comparison patterns
    if re.search(r'forskellen.*mellem.*og', query, re.IGNORECASE):
        return "HIGH", True
    if re.search(r'hvordan.*påvirker', query, re.IGNORECASE):
        return "HIGH", True
    if re.search(r'sammenhæng.*mellem', query, re.IGNORECASE):
        return "HIGH", True
    
    # Check for multiple paragraphs
    paragraph_count = len(re.findall(r'§\s*\d+', query))
    if paragraph_count >= 2:
        return "MEDIUM", True
        
    # Check for long queries
    if len(query.split()) > 15:
        return "MEDIUM", True
        
    return "LAV", False

def decompose_query(query: str) -> List[str]:
    """Simple query decomposition"""
    
    # Split on 'og'
    if ' og ' in query.lower():
        parts = re.split(r'\s+og\s+', query, flags=re.IGNORECASE)
        return [part.strip() for part in parts if part.strip()]
    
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
    
    # Default
    return [query]

def multihop_ask(rag: SimpleRAG, query: str):
    """Simple multi-hop implementation"""
    
    print(f"\n🔍 QUERY: {query}")
    print("="*60)
    
    # Step 1: Analyze complexity
    complexity, use_multihop = analyze_query_complexity(query)
    print(f"📊 Complexity: {complexity}, Multi-hop: {use_multihop}")
    
    if not use_multihop:
        print("📋 Using single-hop processing")
        response = rag.ask(query)
        print(f"📄 Answer: {response.answer[:200]}...")
        print(f"🎯 Confidence: {response.confidence:.2f}")
        return
    
    # Step 2: Decompose query
    sub_queries = decompose_query(query)
    print(f"🔧 Decomposed into {len(sub_queries)} sub-queries:")
    for i, sq in enumerate(sub_queries, 1):
        print(f"   {i}. {sq}")
    
    # Step 3: Process each hop
    hop_results = []
    print(f"\n🔄 Processing hops:")
    
    for i, sub_query in enumerate(sub_queries[:3], 1):
        print(f"\n   Hop {i}: {sub_query}")
        response = rag.ask(sub_query)
        hop_results.append({
            'hop': i,
            'query': sub_query,
            'answer': response.answer,
            'confidence': response.confidence,
            'docs': len(response.sources)
        })
        print(f"   📊 Confidence: {response.confidence:.2f}, Docs: {len(response.sources)}")
        print(f"   📄 Answer preview: {response.answer[:150]}...")
    
    # Step 4: Synthesize
    print(f"\n🔗 MULTI-HOP SYNTHESIS:")
    print("="*40)
    
    synthesis = f"**Samlet svar på: {query}**\n\n"
    
    for result in hop_results:
        synthesis += f"**{result['query']}:**\n{result['answer']}\n\n"
    
    synthesis += "**Sammenfatning:**\n"
    synthesis += "Baseret på ovenstående analyser kan vi se sammenhængen mellem de forskellige juridiske aspekter."
    
    print(synthesis[:500] + "..." if len(synthesis) > 500 else synthesis)
    
    # Overall confidence
    total_confidence = sum(r['confidence'] for r in hop_results) / len(hop_results)
    print(f"\n🎯 Total Confidence: {total_confidence:.2f}")
    print(f"📚 Total Hops: {len(hop_results)}")

def main():
    """Test multi-hop reasoning"""
    
    print("🚀 MULTI-HOP RAG TESTING")
    print("="*80)
    
    # Initialize RAG
    config = RAGConfig(verbose=True, max_documents=4)
    rag = SimpleRAG(config)
    
    # Test queries
    test_queries = [
        # Simple query (should be single-hop)
        "Kildeskattelovens § 7",
        
        # Comparison query (should be multi-hop)
        "Hvad er forskellen mellem kildeskattelovens § 1 og § 7?",
        
        # Causal query (should be multi-hop)
        "Hvordan påvirker bopæl skattepligten i Danmark?",
        
        # Multi-aspect query (should be multi-hop)
        "Personalegoder og fradrag og skattepligt",
    ]
    
    for query in test_queries:
        try:
            multihop_ask(rag, query)
            print("\n" + "="*80)
        except Exception as e:
            print(f"❌ Error processing '{query}': {e}")

if __name__ == "__main__":
    main() 