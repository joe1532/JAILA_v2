#!/usr/bin/env python3
"""
Simple test to diagnose graph loading issue
"""

import sys
sys.path.append('.')

import pickle
from core.graph.legal_graph import LegalGraph

def test_direct_load():
    """Test loading graph directly"""
    
    print("🔍 Testing direct graph loading...")
    
    try:
        # Load graph directly using the class method
        graph = LegalGraph.load_from_file("data/graphs/ligningsloven_correct_core.pkl")
        print("✅ Graph loaded successfully")
        
        # Test get_statistics
        print("📊 Testing get_statistics...")
        stats = graph.get_statistics()
        print(f"   Nodes: {stats['nodes']}")
        print(f"   Edges: {stats['edges']}")
        
        return graph
        
    except Exception as e:
        print(f"❌ Error: {e}")
        print(f"   Type: {type(e)}")
        import traceback
        traceback.print_exc()
        return None

def test_manual_load():
    """Test loading pickle data manually"""
    
    print("\n🔧 Testing manual pickle load...")
    
    try:
        with open("data/graphs/ligningsloven_correct_core.pkl", 'rb') as f:
            data = pickle.load(f)
        
        print(f"✅ Loaded pickle data: {type(data)}")
        
        if hasattr(data, 'get_statistics'):
            print("📊 Testing get_statistics on loaded object...")
            stats = data.get_statistics()
            print(f"   Stats: {stats}")
        else:
            print("   Object doesn't have get_statistics method")
            print(f"   Available methods: {[m for m in dir(data) if not m.startswith('_')]}")
        
        return data
        
    except Exception as e:
        print(f"❌ Error in manual load: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    # Test direct loading
    graph1 = test_direct_load()
    
    # Test manual loading  
    graph2 = test_manual_load() 