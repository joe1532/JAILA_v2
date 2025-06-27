#!/usr/bin/env python3
"""
CHECK HYBRID DATABASE STATUS
Tjekker status på tiers og data fordeling
"""

import weaviate
import os

def check_hybrid_status():
    """Check hybrid database status"""
    
    print("📊 HYBRID DATABASE STATUS CHECK")
    print("=" * 40)
    
    # Connect to database
    client = weaviate.Client(
        url='http://localhost:8080',
        additional_headers={'X-OpenAI-Api-Key': os.getenv('OPENAI_API_KEY')}
    )
    
    print("✅ Connected to Weaviate")
    
    # Check Complete tier data
    try:
        result = client.query.aggregate('LegalDocument').with_meta_count().do()
        complete_count = result.get('data', {}).get('Aggregate', {}).get('LegalDocument', [{}])[0].get('meta', {}).get('count', 0)
        print(f"📊 Complete Tier (LegalDocument): {complete_count:,} dokumenter")
    except Exception as e:
        print(f"❌ Error checking Complete tier: {e}")
        complete_count = 0
    
    # Check all schemas
    try:
        schema = client.schema.get()
        classes = [c['class'] for c in schema.get('classes', [])]
        
        # Categorize classes
        current_classes = [c for c in classes if 'Current' in c]
        graph_classes = [c for c in classes if 'Graph' in c and 'Current' not in c]
        complete_classes = [c for c in classes if c == 'LegalDocument' or 'Document' in c and 'Current' not in c and 'Graph' not in c]
        
        print(f"\n🏗️  SCHEMA OVERVIEW:")
        print(f"   Total schemas: {len(classes)}")
        print(f"   ⚡ Current classes: {len(current_classes)}")
        print(f"   📊 Complete classes: {len(complete_classes)}")
        print(f"   🔗 Graph classes: {len(graph_classes)}")
        
        # List Current tier classes
        if current_classes:
            print(f"\n⚡ CURRENT TIER CLASSES:")
            for class_name in current_classes:
                try:
                    result = client.query.aggregate(class_name).with_meta_count().do()
                    count = result.get('data', {}).get('Aggregate', {}).get(class_name, [{}])[0].get('meta', {}).get('count', 0)
                    print(f"   {class_name}: {count:,} documents")
                except:
                    print(f"   {class_name}: ❌ Error or empty")
        
        # List Graph tier classes
        if graph_classes:
            print(f"\n🔗 GRAPH TIER CLASSES:")
            for class_name in graph_classes:
                try:
                    result = client.query.aggregate(class_name).with_meta_count().do()
                    count = result.get('data', {}).get('Aggregate', {}).get(class_name, [{}])[0].get('meta', {}).get('count', 0)
                    print(f"   {class_name}: {count:,} entities")
                except:
                    print(f"   {class_name}: ❌ Error or empty")
        
        # Determine next steps
        empty_current = sum(1 for c in current_classes if check_class_empty(client, c))
        empty_graph = sum(1 for c in graph_classes if check_class_empty(client, c))
        
        print(f"\n📋 STATUS SUMMARY:")
        print(f"   Complete tier: {'✅ Has data' if complete_count > 0 else '❌ Empty'}")
        print(f"   Current tier: {'❌ Needs population' if empty_current == len(current_classes) else '✅ Has some data'}")
        print(f"   Graph tier: {'❌ Needs population' if empty_graph == len(graph_classes) else '✅ Has some data'}")
        
        # Recommend next steps
        if complete_count > 0 and empty_current == len(current_classes):
            print(f"\n🎯 NEXT STEP: Populate Current tiers from Complete tier data")
            return "populate_current"
        elif complete_count > 0 and empty_graph == len(graph_classes):
            print(f"\n🎯 NEXT STEP: Populate Graph tiers")
            return "populate_graph"
        else:
            print(f"\n🎯 NEXT STEP: Test hybrid functionality")
            return "test_hybrid"
            
    except Exception as e:
        print(f"❌ Error checking schemas: {e}")
        return "error"

def check_class_empty(client, class_name):
    """Check if a class is empty"""
    try:
        result = client.query.aggregate(class_name).with_meta_count().do()
        count = result.get('data', {}).get('Aggregate', {}).get(class_name, [{}])[0].get('meta', {}).get('count', 0)
        return count == 0
    except:
        return True

if __name__ == "__main__":
    next_step = check_hybrid_status()
    print(f"\n🚀 Recommended next action: {next_step}") 