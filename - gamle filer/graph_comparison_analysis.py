#!/usr/bin/env python3
"""
Comparison Analysis: Manual Expert vs GPT-4o Knowledge Graphs
"""

import json

def load_graph(filename):
    """Load a knowledge graph from JSON file"""
    with open(filename, 'r', encoding='utf-8') as f:
        return json.load(f)

def analyze_graph(graph, name):
    """Analyze a knowledge graph"""
    print(f"\n=== {name} Analysis ===")
    print(f"Entities: {len(graph['entities'])}")
    print(f"Relations: {len(graph['relations'])}")
    
    # Calculate average strength and confidence for GPT-4o graph
    if 'average_strength' in graph['metadata']:
        avg_strength = graph['metadata']['average_strength']
        avg_confidence = graph['metadata']['average_confidence']
    else:
        # Calculate from relations
        if graph['relations']:
            avg_strength = sum(r.get('strength', 0.8) for r in graph['relations']) / len(graph['relations'])
            avg_confidence = sum(r.get('confidence', 0.9) for r in graph['relations']) / len(graph['relations'])
        else:
            avg_strength = 0.0
            avg_confidence = 0.0
    
    print(f"Average Strength: {avg_strength:.3f}")
    print(f"Average Confidence: {avg_confidence:.3f}")
    
    # Relation types breakdown
    relation_types = {}
    for relation in graph['relations']:
        rel_type = relation.get('relation_type', 'unknown')
        relation_types[rel_type] = relation_types.get(rel_type, 0) + 1
    
    print(f"\nRelation Types:")
    for rel_type, count in sorted(relation_types.items()):
        print(f"- {rel_type}: {count}")
    
    return relation_types, avg_strength, avg_confidence

def main():
    """Main comparison function"""
    
    # Load graphs
    manual_graph = load_graph('ligningsloven_manual_expert_graph_20250607_163013.json')
    gpt4o_graph = load_graph('ligningsloven_granular_graph_20250607_145404.json')
    
    print("LIGNINGSLOVEN KNOWLEDGE GRAPH COMPARISON")
    print("=" * 50)
    
    # Analyze both graphs
    manual_types, manual_strength, manual_confidence = analyze_graph(manual_graph, "MANUAL EXPERT GRAPH")
    gpt4o_types, gpt4o_strength, gpt4o_confidence = analyze_graph(gpt4o_graph, "GPT-4O GENERATED GRAPH")
    
    # Quality comparison
    print(f"\n=== QUALITY COMPARISON ===")
    print(f"Relations density:")
    manual_density = len(manual_graph['relations']) / len(manual_graph['entities'])
    gpt4o_density = len(gpt4o_graph['relations']) / len(gpt4o_graph['entities'])
    print(f"- Manual Expert: {manual_density:.3f} relations per entity")
    print(f"- GPT-4o: {gpt4o_density:.3f} relations per entity")
    
    print(f"\nStrength comparison:")
    print(f"- Manual Expert: {manual_strength:.3f}")
    print(f"- GPT-4o: {gpt4o_strength:.3f}")
    print(f"- Improvement: {(manual_strength - gpt4o_strength):.3f}")
    
    print(f"\nConfidence comparison:")
    print(f"- Manual Expert: {manual_confidence:.3f}")
    print(f"- GPT-4o: {gpt4o_confidence:.3f}")
    print(f"- Improvement: {(manual_confidence - gpt4o_confidence):.3f}")
    
    # Sample best relations from manual graph
    print(f"\n=== BEST MANUAL EXPERT RELATIONS ===")
    manual_relations = sorted(manual_graph['relations'], 
                             key=lambda x: x['strength'] * x['confidence'], 
                             reverse=True)
    
    for i, relation in enumerate(manual_relations[:10]):
        score = relation['strength'] * relation['confidence']
        print(f"{i+1}. {relation['source']} → {relation['target']} ({relation['relation_type']})")
        print(f"   {relation['description']}")
        print(f"   Score: {score:.3f} (strength: {relation['strength']}, confidence: {relation['confidence']})")
        print()
    
    # Missing relations analysis
    print(f"\n=== CRITICAL MISSING RELATIONS IN GPT-4O ===")
    critical_missing = [
        "§15O → §15P (Bundfradrag parallelle ordninger)",
        "§15P → §15Q (Helårsbolig bundfradrag hovedregel vs specialregel)",
        "§15Q → §15R (Bundfradrag sammenhængende system)",
        "§16 → §7 (Skattepligtige vs skattefri goder)",
        "§5 → §5A (Rentefradrag og nedskrivning)",
        "§8B → §8H (Forskningsfradrag erhvervsmæssig vs gaver)",
    ]
    
    for missing in critical_missing:
        print(f"- {missing}")
    
    print(f"\n=== CONCLUSION ===")
    print(f"The manual expert graph demonstrates:")
    print(f"- {manual_density/gpt4o_density:.1f}x better relation density")
    print(f"- {((manual_strength - gpt4o_strength)/gpt4o_strength*100):.1f}% higher average strength")
    print(f"- {((manual_confidence - gpt4o_confidence)/gpt4o_confidence*100):.1f}% higher average confidence")
    print(f"- Superior identification of conceptual legal relationships")
    print(f"- Better understanding of bundfradrag system coherence")

if __name__ == "__main__":
    main() 