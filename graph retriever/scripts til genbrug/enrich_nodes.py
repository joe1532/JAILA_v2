#!/usr/bin/env python3
"""
Script til berigelse af noder med summary, rule_type og entities
Bruger domæne-specifik skabelon: Hovedregel? Hvem rammes? Undtagelser?
"""

import json
import re
from datetime import datetime

def create_summary(node):
    """
    Opretter en struktureret summary baseret på noddens content og type
    """
    content = node.get('content', '')
    node_type = node.get('type', '')
    title = node.get('title', '')
    
    # Standard skabelon
    summary = {
        "hovedregel": "",
        "hvem_rammes": "",
        "undtagelser": ""
    }
    
    # Bestem hovedregel baseret på content
    if content:
        # Forkortet version af content som hovedregel
        hovedregel = content
        if len(hovedregel) > 200:
            hovedregel = hovedregel[:200] + "..."
        summary["hovedregel"] = hovedregel
    else:
        summary["hovedregel"] = title
    
    # Hvem rammes - baseret på type og indhold
    if 'transfer_pricing' in node_type:
        summary["hvem_rammes"] = "Skattepligtige med kontrolrelationer eller nærtstående forbindelser"
    elif 'gaar' in node_type:
        summary["hvem_rammes"] = "Skattepligtige der indgår i ikke-reelle arrangementer"
    elif 'renteudgifter' in node_type or 'interest' in node.get('domain', ''):
        summary["hvem_rammes"] = "Skattepligtige med renteudgifter eller gældsforhold"
    elif 'international' in node.get('domain', ''):
        summary["hvem_rammes"] = "Skattepligtige med internationale relationer"
    elif 'grundlæggende' in node_type:
        summary["hvem_rammes"] = "Alle skattepligtige"
    elif 'selskaber' in content.lower():
        summary["hvem_rammes"] = "Selskaber og juridiske personer"
    elif 'fysiske personer' in content.lower():
        summary["hvem_rammes"] = "Fysiske personer"
    else:
        summary["hvem_rammes"] = "Relevante skattepligtige"
    
    # Undtagelser - søg efter nøgleord i content
    undtagelser = []
    if 'undtagen' in content.lower():
        undtagelser.append("Se lovbestemmelsens specifikke undtagelser")
    if 'ikke omfatter' in content.lower():
        undtagelser.append("Visse forhold er ikke omfattet")
    if 'dog ikke' in content.lower():
        undtagelser.append("Der findes begrænsninger i anvendelsen")
    
    if undtagelser:
        summary["undtagelser"] = "; ".join(undtagelser)
    else:
        summary["undtagelser"] = "Ingen specifikke undtagelser angivet"
    
    return summary

def extract_entities(node):
    """
    Udtrækker relevante entities fra node
    """
    entities = []
    
    # Fra keywords
    keywords = node.get('keywords', [])
    entities.extend(keywords)
    
    # Fra domain
    domain = node.get('domain')
    if domain:
        entities.append(domain)
    
    # Fra topics i metadata
    metadata = node.get('metadata', {})
    topics = metadata.get('topics', [])
    entities.extend(topics)
    
    # Fra content - søg efter specifikke juridiske termer
    content = node.get('content', '').lower()
    juridiske_termer = [
        'armslængdeprincippet', 'bestemmende indflydelse', 'transfer pricing',
        'gaar', 'ikke-reelt', 'skatterådet', 'dobbeltbeskatning',
        'renteudgifter', 'fradrag', 'periodisering', 'selskabsskat'
    ]
    
    for term in juridiske_termer:
        if term in content:
            entities.append(term.replace(' ', '_'))
    
    # Fjern dubletter og bevar orden
    unique_entities = []
    seen = set()
    for entity in entities:
        if entity and entity not in seen:
            unique_entities.append(entity)
            seen.add(entity)
    
    return unique_entities[:10]  # Begræns til 10 entities

def enrich_node(node):
    """
    Beriger en enkelt node med summary og entities
    """
    # Tilføj summary hvis den ikke findes
    if 'summary' not in node:
        node['summary'] = create_summary(node)
    
    # Tilføj entities hvis de ikke findes
    if 'entities' not in node:
        node['entities'] = extract_entities(node)
    
    # Sørg for at rule_type er sat (brug existing type som rule_type)
    if 'rule_type' not in node and 'type' in node:
        node['rule_type'] = node['type']
    
    return node

def enrich_ligningslov_graph(input_file, output_file=None):
    """
    Beriger hele Ligningslov grafen
    """
    print(f"Læser fil: {input_file}")
    
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Berig alle entities
    entities = data.get('entities', [])
    enriched_count = 0
    
    for i, entity in enumerate(entities):
        if entity.get('id'):  # Kun berig hvis det er en rigtig node
            original_entity = entity.copy()
            enriched_entity = enrich_node(entity)
            
            # Check om der blev tilføjet noget nyt
            if ('summary' not in original_entity) or ('entities' not in original_entity):
                enriched_count += 1
                
        if (i + 1) % 50 == 0:
            print(f"Behandlet {i + 1} entities...")
    
    # Opdater metadata
    if 'metadata' in data:
        data['metadata']['enriched_date'] = datetime.now().isoformat()
        data['metadata']['enriched_nodes'] = enriched_count
        features = data['metadata'].get('features', [])
        if 'enriched_summaries' not in features:
            features.append('enriched_summaries')
        if 'domain_specific_entities' not in features:
            features.append('domain_specific_entities')
        data['metadata']['features'] = features
    
    # Skriv resultat
    if not output_file:
        output_file = input_file.replace('.json', '_enriched.json')
    
    print(f"Skriver berigede data til: {output_file}")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    
    print(f"\nBerigelse fuldført!")
    print(f"- Total entities: {len(entities)}")
    print(f"- Berigede entities: {enriched_count}")
    print(f"- Output fil: {output_file}")
    
    return output_file

if __name__ == "__main__":
    input_file = "graph retriever/ligningsloven_lbk_1162_2016.json"
    output_file = enrich_ligningslov_graph(input_file)
    print(f"\nBerigelse fuldført. Se resultat i: {output_file}") 