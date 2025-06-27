#!/usr/bin/env python3
"""Test Enhanced Template Selection"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.simple_rag import SimpleRAG, RAGConfig

print("🎯 Testing Enhanced Template Selection")
print("=" * 50)

config = RAGConfig(verbose=False, max_documents=3)
rag = SimpleRAG(config)

# Test different query types
test_queries = [
    # Simple Q&A
    ("kildeskattelovens § 7", "simple_qa"),
    ("§ 15 P", "simple_qa"),
    
    # Explanation
    ("hvad er skattepligt?", "explanation"),
    ("forklar aktieavancebeskatning", "explanation"),
    ("hvordan påvirker bopæl skattepligten?", "explanation"),
    ("hvilke konsekvenser har flytning til Danmark?", "explanation"),
    
    # Comparison  
    ("hvad er forskellen på § 1 og § 7?", "comparison"),
    ("sammenlign ligningslovens § 15 P og § 15 O", "comparison"),
    
    # Complex (should default to explanation)
    ("hvordan skal jeg forholde mig til skattereglerne når jeg flytter fra Sverige til Danmark og arbejder på tværs af grænsen?", "explanation")
]

print("Testing template selection for different query types:\n")

for query, expected in test_queries:
    selected = rag._select_template(query)
    status = "✅" if selected == expected else "❌"
    
    print(f"{status} Query: \"{query}\"")
    print(f"   Expected: {expected}")
    print(f"   Selected: {selected}")
    print()

print("🎯 Summary:")
print("✅ = Correct template selection")
print("❌ = Incorrect template selection") 