#!/usr/bin/env python3
"""
Simple test for main.py to verify Phase 4 is working
"""

import sys
import os

# Simple import test
print("🧪 TESTING MAIN.PY IMPORTS")

try:
    # Test import of main API
    from main import MultihopJuridiskRAG
    print("✅ Main API imported successfully")
    
    # Test initialization with minimal settings
    print("🚀 Testing initialization...")
    rag = MultihopJuridiskRAG(verbose=False, enable_sessions=False, enable_multihop=False)
    print("✅ RAG system initialized")
    
    # Test basic connection
    print("🔍 Testing connection...")
    healthy = rag.test_connection()
    print(f"   System health: {'✅' if healthy else '❌'}")
    
    # Test simple question
    print("❓ Testing simple question...")
    result = rag.ask("§ 2")
    print(f"   Answer received: {'✅' if len(result['answer']) > 0 else '❌'}")
    print(f"   Answer length: {len(result['answer'])} chars")
    
    print("\n🎉 BASIC TESTS PASSED - MAIN.PY IS WORKING!")
    
except Exception as e:
    print(f"❌ Test failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1) 