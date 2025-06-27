#!/usr/bin/env python3
"""
Check is_current_version distribution in Complete tier
To understand why Current tier only has limited chunks
"""

import weaviate
import os
from collections import defaultdict

def create_weaviate_client():
    """Create Weaviate client"""
    try:
        client = weaviate.Client(
            url="http://localhost:8080"
        )
        print("✅ Connected to Weaviate")
        return client
    except Exception as e:
        print(f"❌ Connection error: {e}")
        return None

def analyze_is_current_version(client):
    """Analyze is_current_version distribution"""
    print("\n🔍 ANALYZING is_current_version DISTRIBUTION")
    print("=" * 50)
    
    try:
        # Get all documents with their is_current_version status
        result = client.query.get("LegalDocument", [
            "chunk_id", "title", "law_version", "effective_from", 
            "is_current_version", "document_class", "version_group"
        ]).with_limit(10000).do()
        
        docs = result.get('data', {}).get('Get', {}).get('LegalDocument', [])
        
        print(f"📊 Total documents in Complete tier: {len(docs)}")
        
        # Analyze by is_current_version
        current_true = [d for d in docs if d.get('is_current_version') == True]
        current_false = [d for d in docs if d.get('is_current_version') == False]
        current_none = [d for d in docs if d.get('is_current_version') is None]
        
        print(f"\n📈 is_current_version DISTRIBUTION:")
        print(f"   ✅ True: {len(current_true)} documents")
        print(f"   ❌ False: {len(current_false)} documents") 
        print(f"   ❓ None/Missing: {len(current_none)} documents")
        
        # Analyze by law/title
        by_title = defaultdict(lambda: {'true': 0, 'false': 0, 'none': 0, 'total': 0})
        
        for doc in docs:
            title = doc.get('title', 'Unknown')
            is_current = doc.get('is_current_version')
            
            by_title[title]['total'] += 1
            
            if is_current == True:
                by_title[title]['true'] += 1
            elif is_current == False:
                by_title[title]['false'] += 1
            else:
                by_title[title]['none'] += 1
        
        print(f"\n📋 BY LAW TITLE:")
        for title, counts in by_title.items():
            print(f"   📄 {title}:")
            print(f"      ✅ True: {counts['true']}")
            print(f"      ❌ False: {counts['false']}")
            print(f"      ❓ None: {counts['none']}")
            print(f"      📊 Total: {counts['total']}")
            
            # Calculate percentage with is_current_version=True
            if counts['total'] > 0:
                percent_current = (counts['true'] / counts['total']) * 100
                print(f"      📈 % Current: {percent_current:.1f}%")
            print()
        
        # Analyze version information
        print(f"\n🕐 VERSION ANALYSIS:")
        
        versions_by_title = defaultdict(set)
        for doc in docs:
            title = doc.get('title', 'Unknown')
            version = doc.get('law_version', 'No version')
            versions_by_title[title].add(version)
        
        for title, versions in versions_by_title.items():
            print(f"   📄 {title}:")
            print(f"      🔢 Unique versions: {len(versions)}")
            for version in sorted(versions):
                print(f"         - {version}")
            print()
        
        # Show examples of documents without is_current_version=True
        if current_false or current_none:
            print(f"\n🔍 EXAMPLES OF NON-CURRENT DOCUMENTS:")
            
            examples = (current_false + current_none)[:5]
            for i, doc in enumerate(examples):
                print(f"   📄 Example {i+1}:")
                print(f"      🆔 chunk_id: {doc.get('chunk_id', 'N/A')}")
                print(f"      📋 title: {doc.get('title', 'N/A')}")
                print(f"      📅 law_version: {doc.get('law_version', 'N/A')}")
                print(f"      ⭐ is_current: {doc.get('is_current_version', 'N/A')}")
                print()
        
        return {
            'total': len(docs),
            'true': len(current_true),
            'false': len(current_false),
            'none': len(current_none),
            'by_title': dict(by_title),
            'versions_by_title': {k: list(v) for k, v in versions_by_title.items()}
        }
        
    except Exception as e:
        print(f"❌ Analysis error: {e}")
        return None

def check_chunker_output():
    """Check if problem originates from chunker output"""
    print(f"\n🔍 CHECKING CHUNKER OUTPUT FILES")
    print("=" * 30)
    
    import json
    import jsonlines
    
    # Look for chunker output files
    chunker_dirs = ['output', 'output temporal', 'embeding-import/input']
    
    for dir_name in chunker_dirs:
        if os.path.exists(dir_name):
            print(f"\n📁 Checking {dir_name}/")
            
            jsonl_files = [f for f in os.listdir(dir_name) if f.endswith('.jsonl')]
            
            for file in jsonl_files[:2]:  # Check first 2 files
                file_path = os.path.join(dir_name, file)
                print(f"   📄 {file}:")
                
                try:
                    with jsonlines.open(file_path) as reader:
                        chunks = list(reader)
                        
                    print(f"      📊 Total chunks: {len(chunks)}")
                    
                    # Check is_current_version values in file
                    current_true_file = sum(1 for c in chunks if c.get('is_current_version') == True)
                    current_false_file = sum(1 for c in chunks if c.get('is_current_version') == False) 
                    current_none_file = sum(1 for c in chunks if c.get('is_current_version') is None)
                    current_missing_file = sum(1 for c in chunks if 'is_current_version' not in c)
                    
                    print(f"      ✅ is_current_version=True: {current_true_file}")
                    print(f"      ❌ is_current_version=False: {current_false_file}")
                    print(f"      ❓ is_current_version=None: {current_none_file}")
                    print(f"      🚫 Missing field: {current_missing_file}")
                    
                    # Show sample chunk
                    if chunks:
                        sample = chunks[0]
                        print(f"      📋 Sample chunk fields:")
                        relevant_fields = ['title', 'law_version', 'effective_from', 'is_current_version', 'version_group']
                        for field in relevant_fields:
                            if field in sample:
                                print(f"         {field}: {sample[field]}")
                    
                except Exception as e:
                    print(f"      ❌ Error reading {file}: {e}")

def main():
    """Main analysis function"""
    client = create_weaviate_client()
    if not client:
        return
    
    # Analyze database
    db_analysis = analyze_is_current_version(client)
    
    # Check chunker output
    check_chunker_output()
    
    # Summary
    if db_analysis:
        print(f"\n🎯 SUMMARY:")
        print(f"   📊 Total documents: {db_analysis['total']}")
        print(f"   ✅ Current=True: {db_analysis['true']} ({(db_analysis['true']/db_analysis['total']*100):.1f}%)")
        print(f"   ❌ Current=False: {db_analysis['false']}")
        print(f"   ❓ Current=None: {db_analysis['none']}")
        
        print(f"\n💡 ANALYSIS:")
        if db_analysis['true'] < db_analysis['total']:
            print(f"   ⚠️  PROBLEM FOUND: Not all chunks have is_current_version=True")
            print(f"   🔍 This explains why Current tier only has {db_analysis['true']} chunks")
            print(f"   📝 Expected: All {db_analysis['total']} chunks should have is_current_version=True")
            print(f"   🎯 Solution: Fix is_current_version values in Complete tier")
        else:
            print(f"   ✅ All chunks correctly have is_current_version=True")

if __name__ == "__main__":
    main() 