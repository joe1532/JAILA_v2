#!/usr/bin/env python3
"""
Build complete Ligningsloven knowledge graph from granular entities (without content).
"""

import json
import time
import os
from openai import OpenAI
from typing import List, Dict, Any, Optional

def load_entities(file_path: str) -> List[Dict[str, Any]]:
    """Load entities from JSON file."""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def estimate_cost(entities: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Estimate API cost for processing all entities."""
    
    # Count by type
    paragraphs = [e for e in entities if e['metadata']['entity_type'] == 'paragraph']
    stykker = [e for e in entities if e['metadata']['entity_type'] == 'stykke']
    numre = [e for e in entities if e['metadata']['entity_type'] == 'nummer']
    
    # GPT-4o-2024-08-06 pricing
    input_price_per_1k = 0.0025
    output_price_per_1k = 0.01
    
    # Estimate tokens for metadata-only processing
    # Each entity has ~100 chars of metadata
    total_metadata_chars = len(entities) * 100
    
    # Rough token estimation (1 token ≈ 4 characters)
    estimated_input_tokens = total_metadata_chars / 4
    estimated_output_tokens = len(entities) * 5  # ~5 tokens per potential relation
    
    estimated_input_cost = (estimated_input_tokens / 1000) * input_price_per_1k
    estimated_output_cost = (estimated_output_tokens / 1000) * output_price_per_1k
    estimated_total_cost = estimated_input_cost + estimated_output_cost
    
    return {
        "total_entities": len(entities),
        "paragraphs": len(paragraphs),
        "stykker": len(stykker),
        "numre": len(numre),
        "estimated_input_tokens": int(estimated_input_tokens),
        "estimated_output_tokens": int(estimated_output_tokens),
        "estimated_cost": estimated_total_cost,
        "input_cost": estimated_input_cost,
        "output_cost": estimated_output_cost
    }

def build_relations_prompt(entities: List[Dict[str, Any]]) -> str:
    """Build prompt for GPT-4o to identify relations between entities."""
    
    entity_list = []
    for entity in entities:
        entity_info = f"{entity['id']} ({entity['metadata']['entity_type']})"
        if entity['metadata']['entity_type'] in ['stykke', 'nummer']:
            entity_info += f" [parent: {entity['metadata']['parent_paragraph']}]"
        entity_list.append(entity_info)
    
    prompt = f"""Du er en ekspert i dansk skatteret og skal identificere relationer mellem paragraffer, stykker og numre i Ligningsloven.

OPGAVE: Identificer juridiske relationer mellem følgende {len(entities)} enheder fra Ligningsloven:

{chr(10).join(entity_list)}

RELATION TYPER:
1. explicit_reference: Direkte henvisning (fx "jf. §15P")
2. hierarchical: Hierarkisk relation (fx §15P, stk. 2 → §15P)
3. conceptual: Samme juridiske koncept (fx forskellige bundfradragsregler)
4. procedural: Procedurelt relateret (fx betingelser → anvendelse)

KVALITETSKRAV:
- Kun relationer med styrke ≥ 0.7 og tillid ≥ 0.8
- Fokuser på de vigtigste juridiske sammenhænge
- Undgå trivielle hierarkiske relationer (stk. → hovedparagraf er automatisk)

OUTPUT FORMAT (JSON):
{{
  "relations": [
    {{
      "from": "§15P",
      "to": "§15Q", 
      "type": "conceptual",
      "strength": 0.85,
      "confidence": 0.90,
      "explanation": "Begge omhandler bundfradrag ved udlejning"
    }}
  ]
}}

Identificer de vigtigste relationer mellem enhederne baseret på juridisk sammenhæng og relevans."""

    return prompt

def extract_relations_with_gpt4o(entities: List[Dict[str, Any]], client: OpenAI) -> List[Dict[str, Any]]:
    """Extract relations using GPT-4o."""
    
    prompt = build_relations_prompt(entities)
    
    try:
        response = client.chat.completions.create(
            model="gpt-4o-2024-08-06",
            messages=[
                {"role": "system", "content": "Du er en ekspert i dansk skatteret og juridisk analyse."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1,
            max_tokens=4000
        )
        
        response_text = response.choices[0].message.content.strip()
        
        # Extract JSON from response
        if "```json" in response_text:
            json_start = response_text.find("```json") + 7
            json_end = response_text.find("```", json_start)
            json_text = response_text[json_start:json_end].strip()
        else:
            json_text = response_text
        
        # Parse JSON
        result = json.loads(json_text)
        relations = result.get("relations", [])
        
        # Validate relations
        valid_relations = []
        entity_ids = {e['id'] for e in entities}
        
        for rel in relations:
            if (rel.get('from') in entity_ids and 
                rel.get('to') in entity_ids and
                rel.get('strength', 0) >= 0.7 and
                rel.get('confidence', 0) >= 0.8):
                valid_relations.append(rel)
        
        return valid_relations
        
    except Exception as e:
        print(f"❌ Fejl ved GPT-4o kald: {e}")
        return []

def main():
    print("LIGNINGSLOVEN GRANULAR KNOWLEDGE GRAPH BUILDER")
    print("="*60)
    
    # Load entities
    entities = load_entities('ligningsloven_granular_entities_fixed.json')
    
    # Show statistics
    cost_info = estimate_cost(entities)
    print(f"\n📊 DATASÆT STATISTIK:")
    print(f"   📋 Paragraffer: {cost_info['paragraphs']}")
    print(f"   📝 Stykker: {cost_info['stykker']}")
    print(f"   🔢 Numre: {cost_info['numre']}")
    print(f"   📦 Total enheder: {cost_info['total_entities']}")
    
    print(f"\n💰 COST ESTIMAT:")
    print(f"   🔤 Input tokens: {cost_info['estimated_input_tokens']:,}")
    print(f"   🔤 Output tokens: {cost_info['estimated_output_tokens']:,}")
    print(f"   💵 Estimeret cost: ${cost_info['estimated_cost']:.4f}")
    
    # Confirm
    proceed = input(f"\n🚀 Fortsæt med knowledge graph building? (y/n): ").strip().lower()
    if proceed != 'y':
        print("❌ Afbrudt af bruger")
        return
    
    # Initialize OpenAI client
    client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
    
    print(f"\n🔄 Bygger knowledge graph...")
    start_time = time.time()
    
    # Extract relations
    relations = extract_relations_with_gpt4o(entities, client)
    
    end_time = time.time()
    processing_time = end_time - start_time
    
    # Results
    print(f"\n✅ KNOWLEDGE GRAPH FÆRDIG!")
    print(f"   ⏱️  Tid: {processing_time:.1f} sekunder")
    print(f"   🔗 Relationer fundet: {len(relations)}")
    
    if relations:
        avg_strength = sum(r['strength'] for r in relations) / len(relations)
        avg_confidence = sum(r['confidence'] for r in relations) / len(relations)
        print(f"   💪 Gennemsnitlig styrke: {avg_strength:.2f}")
        print(f"   🎯 Gennemsnitlig tillid: {avg_confidence:.2f}")
        
        # Show relation types
        relation_types = {}
        for rel in relations:
            rel_type = rel['type']
            relation_types[rel_type] = relation_types.get(rel_type, 0) + 1
        
        print(f"   📊 Relation typer:")
        for rel_type, count in relation_types.items():
            print(f"      {rel_type}: {count}")
    
    # Save results
    output_data = {
        "metadata": {
            "source": "Ligningsloven markdown",
            "entities_processed": len(entities),
            "relations_found": len(relations),
            "processing_time": processing_time,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        },
        "entities": entities,
        "relations": relations
    }
    
    output_file = f"ligningsloven_granular_graph_{time.strftime('%Y%m%d_%H%M%S')}.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    
    print(f"\n💾 Gemt til: {output_file}")
    
    # Show some example relations
    if relations:
        print(f"\n🔍 EKSEMPEL RELATIONER:")
        for i, rel in enumerate(relations[:5]):
            print(f"   {i+1}. {rel['from']} → {rel['to']}")
            print(f"      Type: {rel['type']} | Styrke: {rel['strength']} | Tillid: {rel['confidence']}")
            print(f"      Forklaring: {rel['explanation']}")

if __name__ == "__main__":
    main() 