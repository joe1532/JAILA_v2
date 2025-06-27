#!/usr/bin/env python3
"""
Test Enhanced Graph Retriever Integration
=========================================

Test script to verify the enhanced graph retriever integration
with MANUAL_ANALYSIS_GRAPH.md data and JAILA RAG system
"""

import os
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

try:
    from core.retrieval.enhanced_graph_retriever import (
        create_enhanced_graph_retriever,
        EnhancedLegalGraph,
        LegalEntity,
        RelationType,
        GranularityExtractor
    )
except ImportError as e:
    print(f"❌ Import error: {e}")
    print("This might be due to missing dependencies. Continuing with basic test...")

def test_basic_graph_operations():
    """Test basic graph operations without external dependencies"""
    print("🧪 Testing Basic Graph Operations")
    print("=" * 50)
    
    try:
        # Create a basic legal graph
        graph = EnhancedLegalGraph("Ligningsloven")
        print("✅ Created EnhancedLegalGraph")
        
        # Create demo legal entities
        paragraph_entity = LegalEntity(
            id="§15O",
            content="Fritidsboliger skal beskattes efter særlige regler...",
            law_name="Ligningsloven",
            paragraph="15O",
            entity_type="paragraph",
            granularity_level=1,
            title="§15O - Fritidsboliger"
        )
        
        stykke_entity = LegalEntity(
            id="§15O, stk. 1",
            content="Bundfradrag beregnes efter standardsatser...",
            law_name="Ligningsloven",
            paragraph="15O",
            stykke="1",
            entity_type="stykke",
            parent_paragraph="§15O",
            granularity_level=2,
            title="§15O, stk. 1"
        )
        
        nummer_entity = LegalEntity(
            id="§15O, stk. 1, nr. 1",
            content="For ejerboliger gælder særlige satser...",
            law_name="Ligningsloven",
            paragraph="15O",
            stykke="1",
            nummer="1",
            entity_type="nummer",
            parent_paragraph="§15O, stk. 1",
            granularity_level=3,
            title="§15O, stk. 1, nr. 1"
        )
        
        # Add entities to graph
        graph.add_legal_entity(paragraph_entity)
        graph.add_legal_entity(stykke_entity)
        graph.add_legal_entity(nummer_entity)
        print("✅ Added 3 legal entities with different granularity levels")
        
        # Finalize hierarchical relations
        hierarchical_count = graph.finalize_hierarchical_relations()
        print(f"✅ Created {hierarchical_count} hierarchical relations")
        
        # Test graph statistics
        stats = graph.get_statistics()
        print(f"📊 Graph Statistics:")
        for key, value in stats.items():
            print(f"   {key}: {value}")
        
        # Test entity hierarchy
        hierarchy = graph.get_entity_hierarchy("§15O, stk. 1")
        print(f"🏗️ Hierarchy for §15O, stk. 1:")
        print(f"   Children: {hierarchy.get('children', [])}")
        print(f"   Ancestors: {hierarchy.get('ancestors', [])}")
        
        # Test related entities
        related = graph.get_related_entities("§15O", max_depth=2)
        print(f"🔗 Related entities to §15O: {related}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error in basic test: {e}")
        return False

def test_granularity_extractor():
    """Test the granularity extractor component"""
    print("\n🔍 Testing Granularity Extractor")
    print("=" * 50)
    
    try:
        extractor = GranularityExtractor()
        print("✅ Created GranularityExtractor")
        
        # Test different granularity levels
        test_cases = [
            "§15O",
            "§15O, stk. 2",
            "§15O, stk. 2, nr. 3",
            "§15O, stk. 2, nr. 3, litra a",
            "§16A, stk. 5, nr. 2"
        ]
        
        for test_text in test_cases:
            hierarchy = extractor.extract_hierarchy_from_text(test_text)
            entity_id = extractor.build_entity_id(hierarchy)
            parent = extractor.determine_parent_paragraph(hierarchy)
            
            print(f"📝 Text: '{test_text}'")
            print(f"   Entity ID: {entity_id}")
            print(f"   Type: {hierarchy.get('entity_type')}")
            print(f"   Level: {hierarchy.get('granularity_level')}")
            print(f"   Parent: {parent}")
            print()
        
        return True
        
    except Exception as e:
        print(f"❌ Error in granularity test: {e}")
        return False

def test_manual_analysis_integration():
    """Test integration with MANUAL_ANALYSIS_GRAPH.md"""
    print("\n📊 Testing MANUAL_ANALYSIS_GRAPH.md Integration")
    print("=" * 50)
    
    manual_analysis_path = "- gamle filer/graph_retriever/MANUAL_ANALYSIS_GRAPH.md"
    
    if not os.path.exists(manual_analysis_path):
        print(f"❌ MANUAL_ANALYSIS_GRAPH.md not found at: {manual_analysis_path}")
        return False
    
    try:
        # Read file info
        with open(manual_analysis_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        print(f"✅ Successfully read MANUAL_ANALYSIS_GRAPH.md")
        print(f"   File size: {len(content):,} characters")
        print(f"   Lines: {content.count(chr(10)):,}")
        
        # Extract some basic info
        paragraph_matches = content.count("**§")
        relation_mentions = content.count("[BEREGNING]") + content.count("[BETINGELSE]") + content.count("[REFERENCE]")
        
        print(f"   Estimated paragraphs: {paragraph_matches}")
        print(f"   Relation mentions: {relation_mentions}")
        
        # Check for key sections
        if "## RELATIONSTÆLLINGER PR. PARAGRAF" in content:
            print("✅ Found relation statistics section")
        
        if "## GRANULARITETS-TOPSCORER" in content:
            print("✅ Found granularity statistics section")
        
        if "## BIDIREKTIONELLE RELATIONER" in content:
            print("✅ Found bidirectional relations section")
        
        return True
        
    except Exception as e:
        print(f"❌ Error reading manual analysis: {e}")
        return False

def test_enhanced_retriever_creation():
    """Test creating the enhanced retriever without dependencies"""
    print("\n🚀 Testing Enhanced Retriever Creation")
    print("=" * 50)
    
    try:
        # Test without LLM manager (optional dependency)
        retriever = create_enhanced_graph_retriever()
        print("✅ Created Enhanced Graph Retriever without LLM manager")
        
        # Test basic methods
        stats = retriever.get_graph_statistics()
        print(f"✅ Got statistics: {stats}")
        
        central_nodes = retriever.get_central_nodes()
        print(f"✅ Got central nodes: {central_nodes}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error creating retriever: {e}")
        return False

def main():
    """Run all tests"""
    print("🎯 Enhanced Graph Retriever Integration Tests")
    print("=" * 60)
    
    tests = [
        ("Basic Graph Operations", test_basic_graph_operations),
        ("Granularity Extractor", test_granularity_extractor),
        ("MANUAL_ANALYSIS Integration", test_manual_analysis_integration),
        ("Enhanced Retriever Creation", test_enhanced_retriever_creation)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        try:
            success = test_func()
            if success:
                print(f"✅ {test_name} PASSED")
                passed += 1
            else:
                print(f"❌ {test_name} FAILED")
        except Exception as e:
            print(f"❌ {test_name} FAILED with exception: {e}")
    
    print(f"\n🏁 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! Enhanced Graph Retriever integration is working!")
        return True
    else:
        print("⚠️ Some tests failed. Check implementation or dependencies.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1) 