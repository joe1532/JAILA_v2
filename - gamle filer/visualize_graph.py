#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Visualisér den byggede graf og skab oversigt over resultater
"""

import json
from datetime import datetime

def analyze_graph_results(graph_file: str):
    """Analysér graf resultater og skab oversigt"""
    
    with open(graph_file, 'r', encoding='utf-8') as f:
        graph_data = json.load(f)
    
    print("🔗 LIGNINGSLOVEN KNOWLEDGE GRAPH RESULTATER")
    print("="*60)
    print(f"Skabt: {graph_data['metadata']['created_at']}")
    print(f"Model: {graph_data['metadata']['model_used']}")
    print(f"Lov: {graph_data['metadata']['law_name']}")
    
    # Grundlæggende statistikker
    stats = graph_data['statistics']
    print(f"\n📊 GRAF STATISTIKKER:")
    print(f"   • Total noder: {stats['total_nodes']}")
    print(f"   • Total relationer: {stats['total_relations']}")
    print(f"   • Gennemsnitlig styrke: {stats['avg_strength']:.2f}")
    print(f"   • Gennemsnitlig confidence: {stats['avg_confidence']:.2f}")
    
    # Relation typer
    print(f"\n🔗 RELATION TYPER:")
    for rel_type, count in stats['relation_types'].items():
        print(f"   • {rel_type}: {count} relationer")
    
    # Detaljeret relation analyse
    print(f"\n📋 DETALJEREDE RELATIONER:")
    relations = graph_data['relations']
    
    # Gruppér relationer efter type
    by_type = {}
    for rel in relations:
        rel_type = rel['relation_type']
        if rel_type not in by_type:
            by_type[rel_type] = []
        by_type[rel_type].append(rel)
    
    # Vis hver type
    for rel_type, type_relations in by_type.items():
        print(f"\n   🔸 {rel_type.upper()} ({len(type_relations)} relationer):")
        for rel in sorted(type_relations, key=lambda x: x['strength'], reverse=True):
            print(f"      {rel['source']} → {rel['target']} (styrke: {rel['strength']:.2f})")
            print(f"         💭 {rel['explanation']}")
    
    # Node analyse
    print(f"\n📄 NODE ANALYSE:")
    nodes = graph_data['nodes']
    
    # Gruppér noder efter kapitel
    by_chapter = {}
    for node_id, node in nodes.items():
        chapter = node['metadata']['chapter']
        if chapter not in by_chapter:
            by_chapter[chapter] = []
        by_chapter[chapter].append(node)
    
    for chapter, chapter_nodes in by_chapter.items():
        print(f"\n   📚 {chapter} ({len(chapter_nodes)} noder):")
        for node in chapter_nodes:
            print(f"      {node['id']}: {node['metadata']['title']}")
    
    # Relation connectivity analyse
    print(f"\n🕸️ CONNECTIVITY ANALYSE:")
    
    # Find mest forbundne noder
    node_connections = {}
    for rel in relations:
        source = rel['source']
        target = rel['target']
        
        node_connections[source] = node_connections.get(source, 0) + 1
        node_connections[target] = node_connections.get(target, 0) + 1
    
    # Sortér efter forbindelser
    sorted_connections = sorted(node_connections.items(), key=lambda x: x[1], reverse=True)
    
    print(f"   📊 Mest forbundne noder:")
    for node_id, connections in sorted_connections[:5]:
        node_title = nodes[node_id]['metadata']['title']
        print(f"      {node_id}: {connections} forbindelser - {node_title}")
    
    # Cross-chapter relations
    cross_chapter_relations = []
    for rel in relations:
        source_chapter = nodes[rel['source']]['metadata']['chapter']
        target_chapter = nodes[rel['target']]['metadata']['chapter']
        if source_chapter != target_chapter:
            cross_chapter_relations.append(rel)
    
    print(f"\n🌉 CROSS-CHAPTER RELATIONER ({len(cross_chapter_relations)}):")
    for rel in cross_chapter_relations:
        source_chapter = nodes[rel['source']]['metadata']['chapter']
        target_chapter = nodes[rel['target']]['metadata']['chapter']
        print(f"   {rel['source']} ({source_chapter}) → {rel['target']} ({target_chapter})")
        print(f"      Type: {rel['relation_type']}, Styrke: {rel['strength']:.2f}")
    
    # Quality assessment
    print(f"\n✅ KVALITETSVURDERING:")
    high_quality_relations = [r for r in relations if r['strength'] >= 0.8 and r['confidence'] >= 0.8]
    medium_quality_relations = [r for r in relations if 0.6 <= r['strength'] < 0.8 or 0.6 <= r['confidence'] < 0.8]
    low_quality_relations = [r for r in relations if r['strength'] < 0.6 or r['confidence'] < 0.6]
    
    print(f"   🟢 Høj kvalitet: {len(high_quality_relations)} relationer")
    print(f"   🟡 Medium kvalitet: {len(medium_quality_relations)} relationer")
    print(f"   🔴 Lav kvalitet: {len(low_quality_relations)} relationer")
    
    # Explicit references check
    explicit_refs = [r for r in relations if r['relation_type'] == 'explicit_reference']
    print(f"\n📌 EXPLICIT REFERENCES ({len(explicit_refs)}):")
    for rel in explicit_refs:
        print(f"   {rel['source']} → {rel['target']}: {rel['explanation']}")

def create_graph_summary(graph_file: str):
    """Skab kort sammenfatning af graf resultater"""
    
    with open(graph_file, 'r', encoding='utf-8') as f:
        graph_data = json.load(f)
    
    summary = {
        'success': True,
        'created_at': datetime.now().isoformat(),
        'graph_file': graph_file,
        'model': graph_data['metadata']['model_used'],
        'law': graph_data['metadata']['law_name'],
        'stats': graph_data['statistics'],
        'quality_assessment': {
            'high_quality_relations': len([r for r in graph_data['relations'] 
                                         if r['strength'] >= 0.8 and r['confidence'] >= 0.8]),
            'total_relations': len(graph_data['relations']),
            'avg_strength': graph_data['statistics']['avg_strength'],
            'avg_confidence': graph_data['statistics']['avg_confidence']
        }
    }
    
    summary_file = 'graph_build_summary.json'
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    
    print(f"\n💾 Summary gemt til {summary_file}")
    return summary

def main():
    # Find newest graph file
    import glob
    import os
    
    graph_files = glob.glob('ligningsloven_graph_*.json')
    if not graph_files:
        print("❌ Ingen graf filer fundet")
        return
    
    # Get newest file
    newest_file = max(graph_files, key=os.path.getctime)
    print(f"📈 Analyserer: {newest_file}")
    
    # Analyze results
    analyze_graph_results(newest_file)
    
    # Create summary
    summary = create_graph_summary(newest_file)
    
    print(f"\n🎯 KONKLUSION:")
    print(f"   ✅ Graph bygget succesfuldt med GPT-4o-2024-08-06")
    print(f"   ✅ {summary['stats']['total_nodes']} noder og {summary['stats']['total_relations']} relationer")
    print(f"   ✅ {summary['quality_assessment']['high_quality_relations']} høj-kvalitet relationer")
    print(f"   ✅ Gennemsnitlig confidence: {summary['quality_assessment']['avg_confidence']:.1%}")
    print(f"   🔸 Klar til integration med JAILA search engine")

if __name__ == "__main__":
    main() 