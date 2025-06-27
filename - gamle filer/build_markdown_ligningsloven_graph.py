#!/usr/bin/env python3
"""
Build complete Ligningsloven knowledge graph from markdown JSON data using GPT-4o-2024-08-06.
"""

import json
import time
import os
from openai import OpenAI
from typing import List, Dict, Any, Optional

def load_paragraphs(file_path: str) -> List[Dict[str, Any]]:
    """Load paragraphs from JSON file."""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def estimate_cost(paragraphs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Estimate API cost for processing all paragraphs."""
    
    total_chars = sum(len(p['content']) for p in paragraphs)
    
    # GPT-4o-2024-08-06 pricing
    input_price_per_1k = 0.0025
    output_price_per_1k = 0.01
    
    # Rough token estimation (1 token ≈ 4 characters)
    estimated_input_tokens = total_chars / 4
    estimated_output_tokens = len(paragraphs) * 150  # Estimated output per paragraph
    
    estimated_input_cost = (estimated_input_tokens / 1000) * input_price_per_1k
    estimated_output_cost = (estimated_output_tokens / 1000) * output_price_per_1k
    total_estimated_cost = estimated_input_cost + estimated_output_cost
    
    return {
        "total_paragraphs": len(paragraphs),
        "total_characters": total_chars,
        "estimated_input_tokens": int(estimated_input_tokens),
        "estimated_output_tokens": int(estimated_output_tokens),
        "estimated_input_cost": estimated_input_cost,
        "estimated_output_cost": estimated_output_cost,
        "total_estimated_cost": total_estimated_cost
    }

def group_paragraphs_by_chapter(paragraphs: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """Group paragraphs by chapter for optimal context."""
    
    chapters = {}
    for p in paragraphs:
        chapter = p['metadata']['chapter']
        if chapter not in chapters:
            chapters[chapter] = []
        chapters[chapter].append(p)
    
    return chapters

def build_relations_prompt(paragraphs: List[Dict[str, Any]]) -> str:
    """Build the prompt for relation extraction."""
    
    # Create paragraph context
    paragraph_context = ""
    for p in paragraphs:
        paragraph_context += f"\n{p['id']}: {p['content'][:300]}..."
    
    prompt = f"""You are analyzing Danish tax law (Ligningsloven) to identify semantic relations between paragraphs.

PARAGRAPH CONTEXT:{paragraph_context}

TASK: Identify semantic relations between these paragraphs following these exact relation types:

1. **explicit_reference**: One paragraph explicitly mentions another (e.g., "jf. § 5, stk. 2")
2. **hierarchical**: Paragraphs in a clear hierarchy (general principle → specific rule)
3. **conceptual**: Paragraphs dealing with the same concept/area (e.g., both about depreciation)
4. **procedural**: Paragraphs that are steps in the same process/procedure

CONSTRAINTS:
- Only use paragraph IDs that exist in the input
- Strength: 0.0-1.0 (higher = stronger relation)
- Confidence: 0.0-1.0 (how certain you are)
- Minimum strength: 0.7, minimum confidence: 0.8

OUTPUT FORMAT (valid JSON only):
{{
  "relations": [
    {{
      "from": "§X",
      "to": "§Y", 
      "type": "relation_type",
      "strength": 0.85,
      "confidence": 0.90,
      "explanation": "Brief explanation"
    }}
  ]
}}

Analyze the paragraphs and identify high-quality relations between them."""

    return prompt

def call_openai_api(client: OpenAI, prompt: str) -> Dict[str, Any]:
    """Call OpenAI API with error handling."""
    
    try:
        response = client.chat.completions.create(
            model="gpt-4o-2024-08-06",
            messages=[{
                "role": "user", 
                "content": prompt
            }],
            temperature=0.3,
            max_tokens=4000
        )
        
        return {
            "success": True,
            "content": response.choices[0].message.content,
            "usage": response.usage
        }
        
    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }

def parse_relations_response(response_content: str, valid_paragraph_ids: set) -> List[Dict[str, Any]]:
    """Parse and validate relations from API response."""
    
    try:
        # Clean and parse JSON
        content = response_content.strip()
        if content.startswith('```json'):
            content = content[7:]
        if content.endswith('```'):
            content = content[:-3]
        
        data = json.loads(content)
        relations = data.get('relations', [])
        
        valid_relations = []
        for rel in relations:
            # Validate relation
            if (rel.get('from') in valid_paragraph_ids and 
                rel.get('to') in valid_paragraph_ids and
                rel.get('strength', 0) >= 0.7 and
                rel.get('confidence', 0) >= 0.8 and
                rel.get('type') in ['explicit_reference', 'hierarchical', 'conceptual', 'procedural']):
                
                valid_relations.append(rel)
            else:
                print(f"  Invalid relation filtered: {rel.get('from')} -> {rel.get('to')}")
        
        return valid_relations
        
    except json.JSONDecodeError as e:
        print(f"  JSON parse error: {e}")
        print(f"  Content: {response_content[:200]}...")
        return []
    except Exception as e:
        print(f"  Error parsing relations: {e}")
        return []

def build_knowledge_graph(paragraphs: List[Dict[str, Any]], output_file: str = "ligningsloven_markdown_graph.json"):
    """Build the complete knowledge graph."""
    
    # Initialize OpenAI client
    client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
    
    # Group by chapters for optimal processing
    chapters = group_paragraphs_by_chapter(paragraphs)
    valid_paragraph_ids = {p['id'] for p in paragraphs}
    
    all_relations = []
    total_cost = 0
    
    print(f"\nProcessing {len(chapters)} chapters...")
    print("=" * 50)
    
    for i, (chapter_name, chapter_paragraphs) in enumerate(chapters.items(), 1):
        print(f"\n[{i}/{len(chapters)}] {chapter_name}")
        print(f"  Paragraphs: {len(chapter_paragraphs)}")
        
        # Build prompt for this chapter
        prompt = build_relations_prompt(chapter_paragraphs)
        
        # Call OpenAI API
        print(f"  Calling GPT-4o-2024-08-06...")
        response = call_openai_api(client, prompt)
        
        if response['success']:
            # Parse relations
            relations = parse_relations_response(response['content'], valid_paragraph_ids)
            all_relations.extend(relations)
            
            # Track cost
            usage = response['usage']
            input_cost = (usage.prompt_tokens / 1000) * 0.0025
            output_cost = (usage.completion_tokens / 1000) * 0.01
            chapter_cost = input_cost + output_cost
            total_cost += chapter_cost
            
            print(f"  Relations found: {len(relations)}")
            print(f"  Cost: ${chapter_cost:.4f}")
            print(f"  Tokens: {usage.prompt_tokens} in + {usage.completion_tokens} out")
            
            # Show a sample relation if found
            if relations:
                sample = relations[0]
                print(f"  Sample: {sample['from']} --{sample['type']}--> {sample['to']} (strength: {sample['strength']})")
            
            # Rate limiting
            time.sleep(2)
        else:
            print(f"  ERROR: {response['error']}")
    
    # Build final graph structure
    graph = {
        "nodes": paragraphs,
        "relations": all_relations,
        "metadata": {
            "source": "Ligningsloven markdown",
            "total_paragraphs": len(paragraphs),
            "total_relations": len(all_relations),
            "chapters_processed": len(chapters),
            "total_cost": total_cost,
            "model": "gpt-4o-2024-08-06",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        }
    }
    
    # Save graph
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(graph, f, ensure_ascii=False, indent=2)
    
    # Print comprehensive summary
    print(f"\n" + "=" * 60)
    print(f"LIGNINGSLOVEN KNOWLEDGE GRAPH COMPLETE")
    print(f"=" * 60)
    print(f"Source: Ligningsloven markdown file")
    print(f"Total paragraphs: {len(paragraphs)}")
    print(f"Total relations: {len(all_relations)}")
    print(f"Chapters processed: {len(chapters)}")
    print(f"Total cost: ${total_cost:.4f}")
    print(f"Graph saved to: {output_file}")
    
    if all_relations:
        avg_strength = sum(r['strength'] for r in all_relations) / len(all_relations)
        avg_confidence = sum(r['confidence'] for r in all_relations) / len(all_relations)
        print(f"Average relation strength: {avg_strength:.2f}")
        print(f"Average relation confidence: {avg_confidence:.2f}")
        
        # Relation type distribution
        type_counts = {}
        for rel in all_relations:
            rel_type = rel['type']
            type_counts[rel_type] = type_counts.get(rel_type, 0) + 1
        
        print(f"\nRelation type distribution:")
        for rel_type, count in sorted(type_counts.items()):
            print(f"  {rel_type}: {count}")
        
        # Show most connected nodes
        node_connections = {}
        for rel in all_relations:
            node_connections[rel['from']] = node_connections.get(rel['from'], 0) + 1
            node_connections[rel['to']] = node_connections.get(rel['to'], 0) + 1
        
        if node_connections:
            print(f"\nMost connected paragraphs:")
            for node, count in sorted(node_connections.items(), key=lambda x: x[1], reverse=True)[:5]:
                print(f"  {node}: {count} connections")
    
    return graph

def main():
    """Main function."""
    
    print("Building Ligningsloven Knowledge Graph from Markdown Data")
    print("=" * 55)
    
    # Load paragraphs
    input_file = "ligningsloven_paragraphs.json"
    if not os.path.exists(input_file):
        print(f"ERROR: {input_file} not found!")
        print("Please run convert_markdown_to_json.py first.")
        return
    
    paragraphs = load_paragraphs(input_file)
    print(f"Loaded {len(paragraphs)} paragraphs from {input_file}")
    
    # Show chapter distribution
    chapters = group_paragraphs_by_chapter(paragraphs)
    print(f"\nChapter distribution:")
    for chapter, paras in chapters.items():
        print(f"  {chapter}: {len(paras)} paragraphs")
    
    # Estimate cost
    cost_estimate = estimate_cost(paragraphs)
    print(f"\nCOST ESTIMATE:")
    print(f"  Input tokens: {cost_estimate['estimated_input_tokens']:,}")
    print(f"  Output tokens: {cost_estimate['estimated_output_tokens']:,}")
    print(f"  Estimated cost: ${cost_estimate['total_estimated_cost']:.2f}")
    
    # Build the graph immediately (since cost is low)
    print(f"\nStarting knowledge graph build...")
    graph = build_knowledge_graph(paragraphs)
    
    print(f"\nKnowledge graph build complete!")
    print(f"File: ligningsloven_markdown_graph.json")

if __name__ == "__main__":
    main() 