#!/usr/bin/env python3
import weaviate
import sys
sys.path.append('.')

from core.rag_system.retrieval.document_retriever import DocumentRetriever

print("🔍 DEBUGGING AI-AGENT SEARCH PATTERNS...")

# Test direkte med DocumentRetriever (som AI-Agent bruger)
retriever = DocumentRetriever()

# Test 1: Hvad søger AI-Agent Terminal efter?
query = "En dansk statsborger flytter til Sverige med sin familie og tager bopæl der pr. 1. januar. Han arbejder fortsat som lønmodtager i en dansk virksomhed og pendler dagligt over Øresund. Kan han opnå lempelse efter ligningslovens § 33 A"

print(f"Original query: {query[:100]}...")

# Test 2: Simuler forskellige søgemønstre
patterns = [
    "§ 33A",          # Uden mellemrum  
    "§ 33 A",         # Med mellemrum
    "ligningslovens § 33A",
    "ligningslovens § 33 A", 
    "udlandslempelse",
    "lempelse ligningslovens"
]

for pattern in patterns:
    print(f"\n=== TESTING PATTERN: '{pattern}' ===")
    
    try:
        # Test med DocumentRetriever's semantic search
        results = retriever.semantic_search(pattern, limit=3)
        print(f"   Semantic search: {len(results)} results")
        
        for i, result in enumerate(results[:2]):
            title = result.get('title', 'N/A')[:30]
            paragraph = result.get('paragraph', 'N/A') 
            print(f"   [{i+1}] {title} - {paragraph}")
            
    except Exception as e:
        print(f"   Semantic search failed: {e}")
    
    try:
        # Test med DocumentRetriever's paragraph search
        results = retriever.paragraph_search(pattern, limit=3)
        print(f"   Paragraph search: {len(results)} results")
        
    except Exception as e:
        print(f"   Paragraph search failed: {e}")

print("\nDone!") 