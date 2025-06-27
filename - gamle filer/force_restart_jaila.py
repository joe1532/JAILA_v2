#!/usr/bin/env python3
"""
Force restart script to verify Claude analysis fixes
"""

import os
import sys
import subprocess
import time

def kill_python_processes():
    """Kill all Python processes"""
    try:
        # Kill all python processes
        subprocess.run(["taskkill", "/f", "/im", "python.exe"], capture_output=True)
        print("✅ Killed all Python processes")
        time.sleep(2)
    except Exception as e:
        print(f"⚠️ Error killing processes: {e}")

def test_simplified_analysis():
    """Test that simplified analysis is loaded"""
    print("🔄 Testing simplified query analysis...")
    
    try:
        from juridisk_rag_langchain import MultihopJuridiskRAG, LangChainRAGConfig
        
        config = LangChainRAGConfig(
            enable_query_decomposition=False,
            enable_interactive_clarification=False,
            max_hops=1,
            max_documents_per_hop=2
        )
        
        rag = MultihopJuridiskRAG(config=config, verbose=True)
        
        # Test query analysis directly
        result = rag._analyze_query("Test spørgsmål om bundfradrag")
        
        if "Simplified rule-based analysis" in result.get("reasoning", ""):
            print("✅ SIMPLIFIED ANALYSIS LOADED - FIX IS ACTIVE!")
            print(f"   Reasoning: {result['reasoning']}")
            return True
        else:
            print("❌ OLD ANALYSIS STILL RUNNING")
            print(f"   Reasoning: {result.get('reasoning', 'N/A')}")
            return False
            
    except Exception as e:
        print(f"❌ Test failed: {e}")
        return False

if __name__ == "__main__":
    print("🚀 FORCE RESTART AND VERIFICATION")
    print("="*50)
    
    # Step 1: Kill processes
    kill_python_processes()
    
    # Step 2: Test simplified analysis
    success = test_simplified_analysis()
    
    if success:
        print("\n🎉 SIMPLIFIED ANALYSIS CONFIRMED!")
        print("   The system should now run without hanging.")
        print("   You can safely run run_jaila.bat")
    else:
        print("\n⚠️ SIMPLIFIED ANALYSIS NOT DETECTED!")
        print("   There may be caching or import issues.")
        print("   Try restarting your terminal/IDE.") 