#!/usr/bin/env python3
"""
DEBUG CURRENT TIER ISSUES

Undersøger hvorfor Current tier har uventede chunk counts
"""

import weaviate
from collections import defaultdict

def create_weaviate_client():
    """Create Weaviate client"""
    try:
        client = weaviate.Client(url="http://localhost:8080")
        print("✅ Connected to Weaviate")
        return client
    except Exception as e:
        print(f"❌ Connection error: {e}")
        return None

def debug_current_tier_counts():
    """Debug current tier document counts"""
    
    print("🔍 DEBUGGING CURRENT TIER COUNTS")
    print("=" * 40)
    
    client = create_weaviate_client()
    if not client:
        return
    
    # Check each Current tier class
    current_classes = [
        'LigningslovenCurrent', 
        'StatsskattelovenCurrent',
        'AktieavancebeskatningslovenCurrent'
    ]
    
    for class_name in current_classes:
        print(f"\n📊 ANALYZING {class_name}")
        print("-" * 30)
        
        try:
            # Get count
            result = client.query.aggregate(class_name).with_meta_count().do()
            count = result.get('data', {}).get('Aggregate', {}).get(class_name, [{}])[0].get('meta', {}).get('count', 0)
            
            print(f"   📈 Total documents: {count}")
            
            if count == 0:
                print("   ℹ️  Empty class - skipping detailed analysis")
                continue
            
            # Get sample documents
            docs_result = client.query.get(class_name, [
                'chunk_id', 'title', 'law_version', 'effective_from', 
                'is_current_version', 'type', 'paragraph'
            ]).with_limit(min(10, count)).do()
            
            docs = docs_result.get('data', {}).get('Get', {}).get(class_name, [])
            
            if docs:
                print(f"   📋 Sample documents:")
                
                # Analyze sample
                titles = set()
                versions = set()
                types = defaultdict(int)
                
                for i, doc in enumerate(docs[:5]):
                    print(f"      {i+1}. chunk_id: {doc.get('chunk_id', 'N/A')[:20]}...")
                    print(f"         title: {doc.get('title', 'N/A')}")
                    print(f"         law_version: {doc.get('law_version', 'N/A')}")
                    print(f"         type: {doc.get('type', 'N/A')}")
                    print(f"         paragraph: {doc.get('paragraph', 'N/A')}")
                    print(f"         is_current: {doc.get('is_current_version', 'N/A')}")
                    print()
                    
                    titles.add(doc.get('title', 'Unknown'))
                    versions.add(doc.get('law_version', 'Unknown'))
                    types[doc.get('type', 'Unknown')] += 1
                
                print(f"   📊 Distribution analysis:")
                print(f"      Unique titles: {list(titles)}")
                print(f"      Unique versions: {list(versions)}")
                print(f"      Type distribution: {dict(types)}")
                
                # Check for duplicates by chunk_id
                all_docs_result = client.query.get(class_name, ['chunk_id']).with_limit(count).do()
                all_docs = all_docs_result.get('data', {}).get('Get', {}).get(class_name, [])
                
                chunk_ids = [doc.get('chunk_id') for doc in all_docs if doc.get('chunk_id')]
                unique_chunk_ids = set(chunk_ids)
                
                print(f"   🔍 Duplicate analysis:")
                print(f"      Total chunks: {len(chunk_ids)}")
                print(f"      Unique chunk_ids: {len(unique_chunk_ids)}")
                print(f"      Duplicates: {len(chunk_ids) - len(unique_chunk_ids)}")
                
                if len(chunk_ids) != len(unique_chunk_ids):
                    print("   ⚠️  DUPLICATES FOUND!")
                    # Find duplicate chunk_ids
                    chunk_id_counts = defaultdict(int)
                    for chunk_id in chunk_ids:
                        chunk_id_counts[chunk_id] += 1
                    
                    duplicates = {k: v for k, v in chunk_id_counts.items() if v > 1}
                    print(f"      Duplicate chunk_ids (showing first 5):")
                    for i, (chunk_id, count) in enumerate(list(duplicates.items())[:5]):
                        print(f"         {chunk_id}: {count} copies")
                
        except Exception as e:
            print(f"   ❌ Error analyzing {class_name}: {e}")

def compare_with_complete_tier():
    """Compare Current tier with Complete tier"""
    
    print(f"\n🔄 COMPARING WITH COMPLETE TIER")
    print("=" * 40)
    
    client = create_weaviate_client()
    if not client:
        return
    
    # Get Complete tier data
    try:
        complete_result = client.query.get('LegalDocument', [
            'chunk_id', 'title', 'law_version', 'is_current_version'
        ]).with_where({
            "path": ["is_current_version"],
            "operator": "Equal",
            "valueBoolean": True
        }).with_limit(10000).do()
        
        complete_docs = complete_result.get('data', {}).get('Get', {}).get('LegalDocument', [])
        
        print(f"📊 Complete tier (is_current_version=True): {len(complete_docs)} documents")
        
        # Group by title
        complete_by_title = defaultdict(list)
        for doc in complete_docs:
            title = doc.get('title', 'Unknown').lower()
            complete_by_title[title].append(doc['chunk_id'])
        
        print(f"\n📋 Complete tier distribution:")
        for title, chunk_ids in complete_by_title.items():
            print(f"   {title}: {len(chunk_ids)} chunks")
        
        # Compare with Current tiers
        print(f"\n🔍 COMPARISON ANALYSIS:")
        
        # Ligningsloven
        lignings_complete = len(complete_by_title.get('ligningsloven', []))
        
        current_result = client.query.aggregate('LigningslovenCurrent').with_meta_count().do()
        lignings_current = current_result.get('data', {}).get('Aggregate', {}).get('LigningslovenCurrent', [{}])[0].get('meta', {}).get('count', 0)
        
        print(f"   Ligningsloven:")
        print(f"      Complete tier: {lignings_complete} chunks")
        print(f"      Current tier: {lignings_current} chunks")
        print(f"      Difference: {lignings_current - lignings_complete} (should be 0)")
        
        if lignings_current != lignings_complete:
            print(f"      ⚠️  MISMATCH DETECTED!")
        
        # Statsskatteloven  
        stats_complete = len(complete_by_title.get('statsskatteloven', []))
        
        current_result = client.query.aggregate('StatsskattelovenCurrent').with_meta_count().do()
        stats_current = current_result.get('data', {}).get('Aggregate', {}).get('StatsskattelovenCurrent', [{}])[0].get('meta', {}).get('count', 0)
        
        print(f"   Statsskatteloven:")
        print(f"      Complete tier: {stats_complete} chunks")
        print(f"      Current tier: {stats_current} chunks")
        print(f"      Difference: {stats_current - stats_complete} (should be 0)")
        
        if stats_current != stats_complete:
            print(f"      ⚠️  MISMATCH DETECTED!")
        
        # Ejendomsavancebeskatningsloven
        ejd_complete = len(complete_by_title.get('ejendomsavancebeskatningsloven', []))
        
        current_result = client.query.aggregate('AktieavancebeskatningslovenCurrent').with_meta_count().do()
        ejd_current = current_result.get('data', {}).get('Aggregate', {}).get('AktieavancebeskatningslovenCurrent', [{}])[0].get('meta', {}).get('count', 0)
        
        print(f"   Ejendomsavancebeskatningsloven:")
        print(f"      Complete tier: {ejd_complete} chunks")
        print(f"      Current tier: {ejd_current} chunks")
        print(f"      Expected in Current: {ejd_complete} (all should be there)")
        
        if ejd_current == 0 and ejd_complete > 0:
            print(f"      ❌ MISSING: All {ejd_complete} chunks should be in Current tier!")
        
    except Exception as e:
        print(f"❌ Error comparing tiers: {e}")

def main():
    """Main debug function"""
    
    debug_current_tier_counts()
    compare_with_complete_tier()
    
    print(f"\n🎯 SUMMARY & NEXT STEPS:")
    print("   1. Check for duplicate chunk_ids in Current tiers")
    print("   2. Verify mapping logic for Ejendomsavancebeskatningsloven")
    print("   3. Clean up any duplicates found")
    print("   4. Ensure 1:1 mapping between Complete and Current for current versions")

if __name__ == "__main__":
    main() 