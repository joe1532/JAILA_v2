#!/usr/bin/env python3
"""
ANALYZE SOURCE DATA

Undersøger om problemet ligger i kilde data (embedder/chunker) 
eller i populate logikken
"""

import os
import json
import jsonlines
from collections import defaultdict

def analyze_jsonl_files():
    """Analyser alle JSONL filer i input mappen"""
    
    print("🔍 ANALYZING SOURCE JSONL FILES")
    print("=" * 40)
    
    input_dir = "embeding-import/input"
    
    if not os.path.exists(input_dir):
        print(f"❌ Input directory not found: {input_dir}")
        return
    
    jsonl_files = [f for f in os.listdir(input_dir) if f.endswith('.jsonl')]
    
    if not jsonl_files:
        print(f"❌ No JSONL files found in {input_dir}")
        return
    
    print(f"📄 Found {len(jsonl_files)} JSONL files:")
    
    total_analysis = {
        'files': {},
        'total_chunks': 0,
        'total_unique_chunks': 0,
        'problems_found': []
    }
    
    for file in jsonl_files:
        file_path = os.path.join(input_dir, file)
        print(f"\n📊 ANALYZING: {file}")
        print("-" * 30)
        
        try:
            with jsonlines.open(file_path) as reader:
                chunks = list(reader)
            
            print(f"   📈 Total chunks: {len(chunks)}")
            
            if not chunks:
                print("   ⚠️  Empty file!")
                total_analysis['problems_found'].append(f"{file}: Empty file")
                continue
            
            # Analyze chunk_ids for duplicates
            chunk_ids = []
            titles = set()
            law_versions = set()
            is_current_counts = defaultdict(int)
            
            for chunk in chunks:
                chunk_id = chunk.get('chunk_id')
                if chunk_id:
                    chunk_ids.append(chunk_id)
                
                title = chunk.get('title')
                if title:
                    titles.add(title)
                
                law_version = chunk.get('law_version')
                if law_version:
                    law_versions.add(law_version)
                
                is_current = chunk.get('is_current_version')
                is_current_counts[is_current] += 1
            
            unique_chunk_ids = set(chunk_ids)
            duplicates_in_file = len(chunk_ids) - len(unique_chunk_ids)
            
            print(f"   🔍 Unique chunk_ids: {len(unique_chunk_ids)}")
            print(f"   ⚠️  Duplicates in file: {duplicates_in_file}")
            
            if duplicates_in_file > 0:
                print(f"   ❌ PROBLEM: File contains {duplicates_in_file} duplicate chunk_ids!")
                total_analysis['problems_found'].append(f"{file}: {duplicates_in_file} duplicates")
                
                # Find specific duplicates
                chunk_id_counts = defaultdict(int)
                for chunk_id in chunk_ids:
                    chunk_id_counts[chunk_id] += 1
                
                duplicates = {k: v for k, v in chunk_id_counts.items() if v > 1}
                print(f"      First 3 duplicate chunk_ids:")
                for i, (chunk_id, count) in enumerate(list(duplicates.items())[:3]):
                    print(f"         {chunk_id}: {count} copies")
            
            print(f"   📋 Content analysis:")
            print(f"      Titles: {list(titles)}")
            print(f"      Law versions: {list(law_versions)}")
            print(f"      is_current_version distribution:")
            for value, count in is_current_counts.items():
                print(f"         {value}: {count} chunks")
            
            # Sample chunk analysis
            sample_chunk = chunks[0]
            print(f"   📄 Sample chunk fields:")
            relevant_fields = ['chunk_id', 'title', 'law_version', 'effective_from', 'is_current_version', 'type']
            for field in relevant_fields:
                if field in sample_chunk:
                    value = sample_chunk[field]
                    if isinstance(value, str) and len(value) > 50:
                        value = value[:47] + "..."
                    print(f"      {field}: {value}")
            
            # Store analysis
            file_analysis = {
                'total_chunks': len(chunks),
                'unique_chunk_ids': len(unique_chunk_ids),
                'duplicates': duplicates_in_file,
                'titles': list(titles),
                'law_versions': list(law_versions),
                'is_current_distribution': dict(is_current_counts)
            }
            
            total_analysis['files'][file] = file_analysis
            total_analysis['total_chunks'] += len(chunks)
            total_analysis['total_unique_chunks'] += len(unique_chunk_ids)
            
        except Exception as e:
            print(f"   ❌ Error reading {file}: {e}")
            total_analysis['problems_found'].append(f"{file}: Read error - {e}")
    
    # Overall summary
    print(f"\n🎯 OVERALL ANALYSIS")
    print("=" * 30)
    print(f"📊 Total files analyzed: {len(jsonl_files)}")
    print(f"📈 Total chunks across all files: {total_analysis['total_chunks']}")
    print(f"🔍 Total unique chunks: {total_analysis['total_unique_chunks']}")
    print(f"⚠️  Total duplicates in source: {total_analysis['total_chunks'] - total_analysis['total_unique_chunks']}")
    
    print(f"\n📋 BY LAW:")
    law_totals = defaultdict(int)
    for file, analysis in total_analysis['files'].items():
        for title in analysis['titles']:
            law_totals[title.lower()] += analysis['total_chunks']
    
    for law, count in law_totals.items():
        print(f"   {law}: {count} chunks")
    
    if total_analysis['problems_found']:
        print(f"\n❌ PROBLEMS FOUND:")
        for problem in total_analysis['problems_found']:
            print(f"   - {problem}")
    else:
        print(f"\n✅ NO PROBLEMS FOUND IN SOURCE DATA")
    
    return total_analysis

def compare_with_complete_tier():
    """Sammenlign source data med Complete tier"""
    
    print(f"\n🔄 COMPARING SOURCE VS COMPLETE TIER")
    print("=" * 40)
    
    try:
        import weaviate
        client = weaviate.Client(url="http://localhost:8080")
        
        # Get Complete tier data
        result = client.query.get('LegalDocument', [
            'chunk_id', 'title', 'law_version', 'is_current_version'
        ]).with_limit(10000).do()
        
        complete_docs = result.get('data', {}).get('Get', {}).get('LegalDocument', [])
        
        print(f"📊 Complete tier total: {len(complete_docs)}")
        
        # Group by title
        complete_by_title = defaultdict(int)
        for doc in complete_docs:
            title = doc.get('title', 'Unknown').lower()
            complete_by_title[title] += 1
        
        print(f"📋 Complete tier by law:")
        for title, count in complete_by_title.items():
            print(f"   {title}: {count} chunks")
        
        return complete_by_title
        
    except Exception as e:
        print(f"❌ Could not connect to Weaviate: {e}")
        return None

def main():
    """Main analysis function"""
    
    source_analysis = analyze_jsonl_files()
    complete_analysis = compare_with_complete_tier()
    
    print(f"\n🎯 CONCLUSION:")
    print("=" * 20)
    
    if source_analysis['problems_found']:
        print("❌ PROBLEMS FOUND IN SOURCE DATA:")
        print("   The issue originates from the embedder/chunker process")
        for problem in source_analysis['problems_found']:
            print(f"   - {problem}")
    else:
        print("✅ SOURCE DATA IS CLEAN:")
        print("   No duplicates or problems in JSONL files")
        print("   The issue must be in the populate logic or database upload")
    
    # Check if source matches database
    if complete_analysis:
        print(f"\n📊 SOURCE vs DATABASE COMPARISON:")
        
        source_by_law = defaultdict(int)
        for file, analysis in source_analysis['files'].items():
            for title in analysis['titles']:
                source_by_law[title.lower()] += analysis['unique_chunk_ids']
        
        for law in source_by_law:
            source_count = source_by_law[law]
            db_count = complete_analysis.get(law, 0)
            
            print(f"   {law}:")
            print(f"      Source: {source_count} chunks")
            print(f"      Database: {db_count} chunks")
            
            if source_count != db_count:
                print(f"      ⚠️  MISMATCH: {abs(source_count - db_count)} difference")
            else:
                print(f"      ✅ MATCH")

if __name__ == "__main__":
    main() 