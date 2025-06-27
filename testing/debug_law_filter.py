#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Debug law filter detection
"""

import sys
import os

# Add project root to path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

def test_law_filter():
    """Test law filter detection"""
    
    from core.retrieval.enhanced_graph_retriever_v2 import EnhancedGraphRetrieverV2
    
    retriever = EnhancedGraphRetrieverV2()
    
    query = "hvad er forskellen på kildeskattelovens § 1, stk. 1, nr. 1 og kildeskattelovens § 7, stk. 1?"
    
    print(f"🔍 Testing law filter for query: {query}")
    
    law_filter = retriever._detect_law_filter(query)
    
    print(f"📋 Detected law filter: '{law_filter}'")
    
    if law_filter:
        print(f"✅ Law filter detected: {law_filter}")
    else:
        print(f"❌ No law filter detected!")
    
    # Test individual patterns
    query_lower = query.lower()
    
    law_patterns = {
        'kildeskatteloven': ['kildeskattelovens', 'kildeskatteloven', 'kildeskattelov', 'ksl'],
        'ligningsloven': ['ligningslovens', 'ligningsloven', 'ligningslov', 'll'],
    }
    
    print(f"\n🔍 Manual pattern testing:")
    for law_name, patterns in law_patterns.items():
        for pattern in patterns:
            if pattern in query_lower:
                print(f"✅ Found pattern '{pattern}' for law '{law_name}'")
            else:
                print(f"❌ Pattern '{pattern}' not found")

if __name__ == "__main__":
    test_law_filter() 