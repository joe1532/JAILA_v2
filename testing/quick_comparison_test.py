#!/usr/bin/env python3
"""Quick comparison test"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from core.simple_rag import SimpleRAG, RAGConfig
    
    print("🔍 Quick Comparison Test")
    print("=" * 50)
    
    # Quick config
    config = RAGConfig(
        verbose=False,  # Less verbose for speed
        max_documents=4,
        max_tokens=800
    )
    
    rag = SimpleRAG(config)
    
    # Test one comparison
    query = "Hvad er forskellen på Ligningslovens § 15 P og § 15 O?"
    print(f"Query: {query}")
    
    response = rag.ask(query)
    
    print(f"\n💡 SVAR:")
    print(f"{response.answer}")
    
    print(f"\n📊 STATS:")
    print(f"   Confidence: {response.confidence:.2f}")
    print(f"   Documents: {len(response.sources)}")
    print(f"   Template: {response.metadata.get('template_used')}")
    
    print(f"\n📚 KILDER:")
    for i, source in enumerate(response.sources, 1):
        title = source.get('title', 'No title')
        paragraph = source.get('paragraph', '')
        print(f"   {i}. {title} {paragraph}")
    
    # Check quality
    if "15 p" in response.answer.lower() and "15 o" in response.answer.lower():
        print("\n✅ BOTH PARAGRAPHS COVERED")
    else:
        print("\n⚠️ MISSING COVERAGE")
    
    if response.confidence > 0.6:
        print("✅ GOOD CONFIDENCE")
    else:
        print("⚠️ LOW CONFIDENCE")
        
    print("\n🎉 Quick test completed!")
    
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc() 