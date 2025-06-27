#!/usr/bin/env python3
"""
Check Weaviate Status - Multi-Class Analysis
===========================================

Analyze what classes exist and how Enhanced Graph Retriever should handle multi-class search.
"""

import weaviate
import json

def check_weaviate_status():
    """Check status of all classes in Weaviate"""
    
    try:
        client = weaviate.Client('http://localhost:8080')
        
        # Get schema
        schema = client.schema.get()
        classes = schema.get('classes', [])
        
        print("🔍 WEAVIATE MULTI-CLASS ANALYSIS")
        print("=" * 50)
        
        for cls in classes:
            class_name = cls['class']
            print(f"\n📊 Class: {class_name}")
            print("-" * 30)
            
            # Get count
            try:
                result = client.query.aggregate(class_name).with_meta_count().do()
                count = result['data']['Aggregate'][class_name][0]['meta']['count']
                print(f"   📈 Count: {count} objects")
            except Exception as e:
                print(f"   ❌ Count error: {e}")
            
            # Show properties
            properties = cls.get('properties', [])
            print(f"   🏗️ Properties: {len(properties)}")
            
            key_properties = []
            for prop in properties[:5]:  # Show first 5
                key_properties.append(prop['name'])
            print(f"   🔑 Key fields: {', '.join(key_properties)}")
            
            # Check for graph-specific fields
            prop_names = [p['name'] for p in properties]
            graph_fields = ['centrality_score', 'relation_types', 'outgoing_relations', 'multihop_paths']
            has_graph = any(field in prop_names for field in graph_fields)
            
            if has_graph:
                print("   🎯 GRAPH-ENHANCED: Contains graph metadata")
            else:
                print("   📄 STANDARD: Basic legal document")
            
            # Sample data
            try:
                sample = client.query.get(class_name, ['chunk_id', 'paragraph', 'title']).limit(3).do()
                samples = sample.get('data', {}).get('Get', {}).get(class_name, [])
                if samples:
                    print(f"   📋 Sample data:")
                    for i, item in enumerate(samples[:2]):
                        chunk_id = item.get('chunk_id', 'N/A')
                        paragraph = item.get('paragraph', 'N/A')
                        print(f"      {i+1}. {chunk_id} (§{paragraph})")
            except Exception as e:
                print(f"   ⚠️ Sample error: {e}")
        
        print("\n" + "=" * 50)
        print("🎯 MULTI-CLASS STRATEGY ANALYSIS")
        print("=" * 50)
        
        # Analyze strategy
        if len(classes) > 1:
            print("⚠️ MULTI-CLASS SITUATION DETECTED!")
            print("\nOptions for Enhanced Graph Retriever:")
            print("1. 🔄 MULTI-CLASS SEARCH: Search across all classes")
            print("2. 🎯 UNIFIED SCHEMA: Migrate all to single enhanced schema")
            print("3. 🔗 HYBRID APPROACH: Primary + fallback classes")
            
            # Recommendations
            print("\n💡 RECOMMENDATIONS:")
            
            legal_doc_count = 0
            enhanced_doc_count = 0
            graph_doc_count = 0
            
            for cls in classes:
                class_name = cls['class']
                try:
                    result = client.query.aggregate(class_name).with_meta_count().do()
                    count = result['data']['Aggregate'][class_name][0]['meta']['count']
                    
                    if class_name == 'LegalDocument':
                        legal_doc_count = count
                    elif class_name == 'EnhancedLegalDocument':
                        enhanced_doc_count = count
                    elif class_name == 'EnhancedGraphDocument':
                        graph_doc_count = count
                except:
                    pass
            
            print(f"   📊 LegalDocument: {legal_doc_count} objects")
            print(f"   📊 EnhancedLegalDocument: {enhanced_doc_count} objects") 
            print(f"   📊 EnhancedGraphDocument: {graph_doc_count} objects")
            
            if legal_doc_count > graph_doc_count:
                print("\n🚀 RECOMMENDED: Multi-class search")
                print("   - EnhancedGraphDocument for graph-enhanced results")
                print("   - LegalDocument for comprehensive coverage")
                print("   - Implement fallback strategy")
            else:
                print("\n🎯 RECOMMENDED: Focus on EnhancedGraphDocument")
                print("   - Graph data is primary")
                print("   - Consider migrating LegalDocument data")
        else:
            print("✅ SINGLE-CLASS: Optimal configuration")
        
        return True
        
    except Exception as e:
        print(f"❌ Error checking Weaviate: {e}")
        return False

if __name__ == "__main__":
    check_weaviate_status() 