# -*- coding: utf-8 -*-
"""
ANALYZE LIGNINGSLOVEN CHUNKS FOR GRAPH RETRIEVER STRATEGY
"""

import json
import os
from typing import Dict, List, Set
from collections import defaultdict, Counter

def analyze_chunks_structure():
    """Analyze the structure of Ligningsloven chunks"""
    
    file_path = "import embedding/Ligningsloven (2023-01-13 nr. 42)_chunks.jsonl"
    
    if not os.path.exists(file_path):
        print(f"❌ File not found: {file_path}")
        return
    
    print("🔍 ANALYZING LIGNINGSLOVEN CHUNKS")
    print("=" * 50)
    
    # Statistics
    total_chunks = 0
    total_tokens = 0
    paragraphs = set()
    chunk_types = Counter()
    text_lengths = []
    sample_chunks = []
    
    # Hierarchical structure
    hierarchy = defaultdict(list)
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                if line.strip():
                    try:
                        chunk = json.loads(line)
                        total_chunks += 1
                        
                        # Collect sample chunks (first 3)
                        if len(sample_chunks) < 3:
                            sample_chunks.append(chunk)
                        
                        # Analyze structure
                        text = chunk.get('text', '')
                        paragraph = chunk.get('paragraph', '')
                        chunk_type = chunk.get('type', 'unknown')
                        title = chunk.get('title', '')
                        
                        # Count tokens (rough estimate: 1 token ≈ 4 characters)
                        estimated_tokens = len(text) // 4
                        total_tokens += estimated_tokens
                        text_lengths.append(len(text))
                        
                        # Track paragraphs and types
                        if paragraph:
                            paragraphs.add(paragraph)
                        chunk_types[chunk_type] += 1
                        
                        # Build hierarchy
                        if paragraph and '§' in paragraph:
                            hierarchy[paragraph].append({
                                'text_length': len(text),
                                'type': chunk_type,
                                'title': title
                            })
                        
                        # Progress indicator
                        if total_chunks % 100 == 0:
                            print(f"   Processed {total_chunks} chunks...")
                            
                    except json.JSONDecodeError as e:
                        print(f"   ⚠️ JSON error on line {line_num}: {e}")
                        continue
                        
    except Exception as e:
        print(f"❌ Error reading file: {e}")
        return
    
    # Print analysis results
    print(f"\n📊 CHUNK ANALYSIS RESULTS:")
    print(f"   Total chunks: {total_chunks:,}")
    print(f"   Estimated total tokens: {total_tokens:,}")
    print(f"   Average tokens per chunk: {total_tokens/total_chunks:.1f}")
    print(f"   Unique paragraphs: {len(paragraphs)}")
    print(f"   Average text length: {sum(text_lengths)/len(text_lengths):.0f} chars")
    
    print(f"\n📋 CHUNK TYPES:")
    for chunk_type, count in chunk_types.most_common():
        print(f"   {chunk_type}: {count:,} chunks")
    
    print(f"\n🏗️ SAMPLE CHUNK STRUCTURES:")
    for i, chunk in enumerate(sample_chunks, 1):
        print(f"\n   Sample {i}:")
        print(f"     Paragraph: {chunk.get('paragraph', 'N/A')}")
        print(f"     Type: {chunk.get('type', 'N/A')}")
        print(f"     Title: {chunk.get('title', 'N/A')[:50]}...")
        print(f"     Text length: {len(chunk.get('text', ''))} chars")
        print(f"     Text preview: {chunk.get('text', '')[:100]}...")
    
    print(f"\n🔗 HIERARCHICAL STRUCTURE ANALYSIS:")
    paragraph_sections = defaultdict(list)
    
    for paragraph in sorted(paragraphs):
        if '§' in paragraph:
            # Extract section number
            if '§' in paragraph:
                try:
                    section_part = paragraph.split('§')[1].strip()
                    base_section = section_part.split(',')[0].split(' ')[0]
                    paragraph_sections[base_section].append(paragraph)
                except:
                    paragraph_sections['other'].append(paragraph)
    
    print(f"   Found {len(paragraph_sections)} different section groups")
    
    # Show some examples
    for section, paras in list(paragraph_sections.items())[:5]:
        print(f"     § {section}: {len(paras)} variations")
        for para in paras[:3]:  # Show first 3
            print(f"       - {para}")
        if len(paras) > 3:
            print(f"       ... and {len(paras)-3} more")
    
    return {
        'total_chunks': total_chunks,
        'total_tokens': total_tokens,
        'paragraphs': paragraphs,
        'chunk_types': chunk_types,
        'hierarchy': hierarchy,
        'sample_chunks': sample_chunks
    }

def suggest_graph_strategy(analysis_data):
    """Suggest graph retriever strategy based on analysis"""
    
    print(f"\n🎯 GRAPH RETRIEVER STRATEGY RECOMMENDATION:")
    print("=" * 50)
    
    total_chunks = analysis_data['total_chunks']
    total_tokens = analysis_data['total_tokens']
    
    print(f"\n📊 SCALE ASSESSMENT:")
    print(f"   {total_chunks:,} chunks = Medium scale dataset")
    print(f"   {total_tokens:,} tokens for batch processing")
    print(f"   Estimated batch cost: ${total_tokens * 0.075 / 1_000_000:.3f} (input) + ${total_tokens * 0.3 / 1_000_000:.3f} (output) = ${(total_tokens * 0.375 / 1_000_000):.3f}")
    
    print(f"\n🏗️ RECOMMENDED ARCHITECTURE:")
    print(f"   1. LAW-LEVEL GRAPH: Focus on Ligningsloven only")
    print(f"   2. HIERARCHICAL STRUCTURE:")
    print(f"      - Law → Chapter → Section → Paragraph → Stykke")
    print(f"   3. RELATIONSHIP TYPES:")
    print(f"      - Explicit references (jf. §, se §)")
    print(f"      - Hierarchical (parent-child)")
    print(f"      - Conceptual (same legal concepts)")
    
    print(f"\n🔧 IMPLEMENTATION APPROACH:")
    print(f"   1. BATCH PROCESSING:")
    print(f"      - Process all {total_chunks:,} chunks via OpenAI Batch API")
    print(f"      - 50% cost reduction = ${(total_tokens * 0.375 / 1_000_000 * 0.5):.3f}")
    print(f"      - 24-hour processing time")
    
    print(f"   2. GRAPH STORAGE:")
    print(f"      - JSON file: ligningsloven_graph.json")
    print(f"      - Content-based hashing for chunk identification")
    print(f"      - Semantic keys: 'ligningsloven_§15p_stk1'")
    
    print(f"   3. RELATIONSHIP EXTRACTION:")
    print(f"      - Explicit: Regex patterns for 'jf. §', 'se §'")
    print(f"      - Hierarchical: Parse paragraph structure")
    print(f"      - Conceptual: LLM analysis of legal concepts")
    
    print(f"\n⚡ PERFORMANCE OPTIMIZATION:")
    print(f"   - In-memory graph loading (small enough)")
    print(f"   - Fast lookup via content hashes")
    print(f"   - Lazy loading of full chunk content")

if __name__ == "__main__":
    analysis_data = analyze_chunks_structure()
    if analysis_data:
        suggest_graph_strategy(analysis_data) 