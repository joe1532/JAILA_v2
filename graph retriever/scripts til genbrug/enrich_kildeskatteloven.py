#!/usr/bin/env python3
"""
Script til berigelse af Kildeskatteloven noder med summary, rule_type og entities
Tilpasset til kildeskattelovens specifikke domæner og termer
"""

import json
import re
from datetime import datetime

def create_summary(node):
    """
    Opretter struktureret summary for kildeskatteloven noder
    """
    content = node.get('content', '')
    node_type = node.get('type', '')
    title = node.get('title', '')
    
    summary = {
        "hovedregel": "",
        "hvem_rammes": "",
        "undtagelser": ""
    }
    
    # Hovedregel
    if content:
        hovedregel = content
        if len(hovedregel) > 200:
            hovedregel = hovedregel[:200] + "..."
        summary["hovedregel"] = hovedregel
    else:
        summary["hovedregel"] = title
    
    # Hvem rammes - tilpasset kildeskatteloven
    if 'lønmodtager' in node_type or 'løn' in content.lower():
        summary["hvem_rammes"] = "Lønmodtagere og deres arbejdsgivere"
    elif 'pensionist' in node_type or 'pension' in content.lower():
        summary["hvem_rammes"] = "Pensionister og pensionsudbydere"
    elif 'arbejdsgiver' in node_type or 'indeholdelse' in content.lower():
        summary["hvem_rammes"] = "Arbejdsgivere med indeholdelsespligt"
    elif 'a_skat' in node_type or 'a-skat' in content.lower():
        summary["hvem_rammes"] = "Skattepligtige omfattet af A-skat"
    elif 'b_skat' in node_type or 'b-skat' in content.lower():
        summary["hvem_rammes"] = "Skattepligtige omfattet af B-skat"
    elif 'forskudsregistrering' in node_type or 'forskud' in content.lower():
        summary["hvem_rammes"] = "Skattepligtige med forskudsregistrering"
    elif 'udenlandsk' in content.lower():
        summary["hvem_rammes"] = "Udenlandske skattepligtige"
    elif 'selskab' in content.lower():
        summary["hvem_rammes"] = "Selskaber og juridiske personer"
    elif 'fysisk person' in content.lower():
        summary["hvem_rammes"] = "Fysiske personer"
    else:
        summary["hvem_rammes"] = "Relevante skattepligtige"
    
    # Undtagelser
    undtagelser = []
    if 'undtagen' in content.lower():
        undtagelser.append("Se lovbestemmelsens specifikke undtagelser")
    if 'ikke omfatter' in content.lower():
        undtagelser.append("Visse forhold er ikke omfattet")
    if 'dog ikke' in content.lower():
        undtagelser.append("Der findes begrænsninger i anvendelsen")
    if 'medmindre' in content.lower():
        undtagelser.append("Betingede undtagelser kan forekomme")
    
    if undtagelser:
        summary["undtagelser"] = "; ".join(undtagelser)
    else:
        summary["undtagelser"] = "Ingen specifikke undtagelser angivet"
    
    return summary

def extract_entities(node):
    """
    Udtrækker entities specifikt for kildeskatteloven
    """
    entities = []
    
    # Fra keywords og domain
    keywords = node.get('keywords', [])
    entities.extend(keywords)
    
    domain = node.get('domain')
    if domain:
        entities.append(domain)
    
    # Fra metadata topics
    metadata = node.get('metadata', {})
    topics = metadata.get('topics', [])
    entities.extend(topics)
    
    # Kildeskattelov-specifikke juridiske termer
    content = node.get('content', '').lower()
    kildeskat_termer = [
        'a-skat', 'b-skat', 'indeholdelse', 'forskudsregistrering',
        'lønmodtager', 'arbejdsgiver', 'pensionist', 'pension',
        'skattekortet', 'frikort', 'bikort', 'hovedkort',
        'forskudsskat', 'restskat', 'overskydende skat',
        'månedsfradrag', 'personfradrag', 'bundfradrag',
        'kildeskat', 'udbytteskat', 'royaltyskat',
        'arbejdsmarkedsbidrag', 'am-bidrag', 'særlig indkomstskat'
    ]
    
    for term in kildeskat_termer:
        if term in content:
            entities.append(term.replace('-', '_').replace(' ', '_'))
    
    # Fjern dubletter og bevar orden
    unique_entities = []
    seen = set()
    for entity in entities:
        if entity and entity not in seen:
            unique_entities.append(entity)
            seen.add(entity)
    
    return unique_entities[:10]

def enrich_node(node):
    """
    Beriger en kildeskatteloven node
    """
    if 'summary' not in node:
        node['summary'] = create_summary(node)
    
    if 'entities' not in node:
        node['entities'] = extract_entities(node)
    
    if 'rule_type' not in node and 'type' in node:
        node['rule_type'] = node['type']
    
    return node

def enrich_kildeskatteloven_graph(input_file, output_file=None):
    """
    Beriger hele Kildeskatteloven grafen
    """
    print(f"Læser kildeskatteloven fil: {input_file}")
    
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    entities = data.get('entities', [])
    enriched_count = 0
    
    for i, entity in enumerate(entities):
        if entity.get('id'):
            original_entity = entity.copy()
            enriched_entity = enrich_node(entity)
            
            if ('summary' not in original_entity) or ('entities' not in original_entity):
                enriched_count += 1
                
        if (i + 1) % 50 == 0:
            print(f"Behandlet {i + 1} kildeskatteloven entities...")
    
    # Opdater metadata for kildeskatteloven
    if 'metadata' in data:
        data['metadata']['enriched_date'] = datetime.now().isoformat()
        data['metadata']['enriched_nodes'] = enriched_count
        data['metadata']['source_law'] = 'kildeskatteloven'
        features = data['metadata'].get('features', [])
        if 'kildeskat_enriched_summaries' not in features:
            features.append('kildeskat_enriched_summaries')
        if 'kildeskat_domain_entities' not in features:
            features.append('kildeskat_domain_entities')
        data['metadata']['features'] = features
    
    if not output_file:
        output_file = input_file.replace('.json', '_enriched.json')
    
    print(f"Skriver berigede kildeskatteloven data til: {output_file}")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    
    print(f"\nKildeskatteloven berigelse fuldført!")
    print(f"- Total entities: {len(entities)}")
    print(f"- Berigede entities: {enriched_count}")
    print(f"- Output fil: {output_file}")
    
    return output_file

if __name__ == "__main__":
    # Tilpas filnavn til kildeskatteloven
    input_file = "kildeskatteloven.json"  # eller hvor kildeskatteloven filen ligger
    output_file = enrich_kildeskatteloven_graph(input_file)
    print(f"\nKildeskatteloven berigelse fuldført. Se resultat i: {output_file}") 