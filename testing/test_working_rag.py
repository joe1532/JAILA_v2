#!/usr/bin/env python3
"""Test working SimpleRAG"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from core.simple_rag import SimpleRAG, RAGConfig
    
    print("🚀 Testing SimpleRAG (NO hardcoding)")
    print("=" * 50)
    
    # Configure SimpleRAG
    config = RAGConfig(
        verbose=True,
        max_documents=3,
        search_type="auto",
        temperature=0.1,
        max_tokens=800
    )
    
    # Initialize
    print("🔧 Initializing SimpleRAG...")
    rag = SimpleRAG(config)
    
    # Test both queries
    queries = [
        "kildeskattelovens § 7, stk. 1",
        "hvad er forskellen på kildeskattelovens § 1, stk. 1, nr. 1 og kildeskattelovens § 7, stk. 1?"
    ]
    
    for i, query in enumerate(queries, 1):
        print(f"\n{'='*60}")
        print(f"🔍 TEST {i}: {query}")
        print(f"{'='*60}")
        
        response = rag.ask(query)
        
        print(f"💡 ANSWER:")
        print(f"   {response.answer}")
        
        print(f"\n📊 METADATA:")
        print(f"   Confidence: {response.confidence:.2f}")
        print(f"   Documents: {len(response.sources)}")
        print(f"   Template: {response.metadata.get('template_used')}")
        
        print(f"\n📚 SOURCES:")
        for j, source in enumerate(response.sources, 1):
            title = source.get('title', 'No title')
            paragraph = source.get('paragraph', '')
            print(f"   {j}. {title} {paragraph}")
        
        # Quality check
        if "beklager" in response.answer.lower():
            print("❌ ERROR IN RESPONSE")
        elif response.confidence > 0.6:
            print("✅ HIGH QUALITY RESPONSE")
        else:
            print("⚠️ MEDIUM QUALITY RESPONSE")
    
    print(f"\n🎉 SimpleRAG testing completed!")
    
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback  
    traceback.print_exc() 