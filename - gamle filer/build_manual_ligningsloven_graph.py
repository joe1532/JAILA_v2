#!/usr/bin/env python3
"""
Manual Knowledge Graph Builder for Ligningsloven
Based on expert legal analysis of actual content relationships
"""

import json
import re
from datetime import datetime

def extract_entities_from_markdown(file_path):
    """Extract structured entities from markdown file"""
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    entities = []
    
    # Main paragraphs pattern - handles § 15 P, § 16 A etc.
    paragraph_pattern = r'§\s*(\d+(?:\s*[A-Z]+)*)\.\s*(.*?)(?=\n\n|\n§|\nStk\.|\Z)'
    paragraphs = re.findall(paragraph_pattern, content, re.DOTALL)
    
    for para_id, para_content in paragraphs:
        # Clean up the paragraph ID (remove extra spaces)
        para_id = re.sub(r'\s+', ' ', para_id.strip())
        
        entities.append({
            'id': f'§{para_id}',
            'type': 'paragraph',
            'title': f'§ {para_id}',
            'content': para_content.strip()[:500] + '...' if len(para_content.strip()) > 500 else para_content.strip()
        })
        
        # Extract stykker (clauses)
        stk_pattern = r'Stk\.\s*(\d+)\.\s*(.*?)(?=\nStk\.|\n§|\Z)'
        stykker = re.findall(stk_pattern, para_content, re.DOTALL)
        
        for stk_num, stk_content in stykker:
            entities.append({
                'id': f'§{para_id}, stk. {stk_num}',
                'type': 'stykke',
                'title': f'§ {para_id}, stk. {stk_num}',
                'content': stk_content.strip()[:300] + '...' if len(stk_content.strip()) > 300 else stk_content.strip()
            })
    
    return entities

def build_knowledge_graph():
    """Build comprehensive knowledge graph based on legal expertise"""
    
    relations = []
    
    # BUNDFRADRAG RELATIONSHIPS (Critical missed relations)
    bundfradrag_relations = [
        {
            'source': '§15O',
            'target': '§15P', 
            'relation_type': 'conceptual',
            'description': 'Fritidsbolig og helårsbolig bundfradrag - parallelle ordninger',
            'strength': 0.85,
            'confidence': 0.95
        },
        {
            'source': '§15O',
            'target': '§15Q',
            'relation_type': 'conceptual', 
            'description': 'Fritidsbolig og helårsbolig bundfradrag - parallelle ordninger',
            'strength': 0.85,
            'confidence': 0.95
        },
        {
            'source': '§15P',
            'target': '§15Q',
            'relation_type': 'conceptual',
            'description': 'Helårsbolig bundfradrag - hovedregel og specialregel',
            'strength': 0.90,
            'confidence': 0.95
        },
        {
            'source': '§15Q',
            'target': '§15R',
            'relation_type': 'conceptual',
            'description': 'Bundfradrag for boliger og aktiver - sammenhængende system',
            'strength': 0.75,
            'confidence': 0.90
        },
        {
            'source': '§15P',
            'target': '§15R',
            'relation_type': 'conceptual',
            'description': 'Bundfradrag for boliger og aktiver - sammenhængende system', 
            'strength': 0.70,
            'confidence': 0.85
        }
    ]
    
    # PERSONALEGODER RELATIONSHIPS (Key concept group)
    personalegoder_relations = [
        {
            'source': '§16',
            'target': '§16A',
            'relation_type': 'conceptual',
            'description': 'Personalegoder og aktieudbytte - begge værdi af goder',
            'strength': 0.75,
            'confidence': 0.90
        },
        {
            'source': '§7',
            'target': '§7A',
            'relation_type': 'conceptual',
            'description': 'Skattefrihed for gaver - hovedregel og undtagelser',
            'strength': 0.80,
            'confidence': 0.90
        },
        {
            'source': '§16',
            'target': '§7',
            'relation_type': 'conceptual',
            'description': 'Skattepligtige vs skattefri goder/gaver',
            'strength': 0.70,
            'confidence': 0.85
        }
    ]
    
    # RENTER OG FRADRAG RELATIONSHIPS 
    rente_relations = [
        {
            'source': '§5',
            'target': '§5A',
            'relation_type': 'conceptual',
            'description': 'Rentefradrag hovedregel og nedskrivning af rentetilgodehavender',
            'strength': 0.85,
            'confidence': 0.95
        },
        {
            'source': '§5',
            'target': '§5B',
            'relation_type': 'procedural',
            'description': 'Rentefradrag ved skattepligtsændringer',
            'strength': 0.80,
            'confidence': 0.90
        },
        {
            'source': '§5',
            'target': '§5C',
            'relation_type': 'procedural',
            'description': 'Rentefradrag og overdragelse af rentebærende fordringer',
            'strength': 0.75,
            'confidence': 0.85
        },
        {
            'source': '§8',
            'target': '§8A',
            'relation_type': 'conceptual',
            'description': 'Erhvervsfradrag og almennyttige gaver - begge fradragsregler',
            'strength': 0.65,
            'confidence': 0.80
        }
    ]
    
    # HIERARKISKE RELATIONER (Stykker under paragraffer)
    hierarchical_relations = [
        {
            'source': '§16',
            'target': '§16, stk. 1',
            'relation_type': 'hierarchical',
            'description': 'Hovedparagraf til første stykke',
            'strength': 1.0,
            'confidence': 1.0
        },
        {
            'source': '§15O',
            'target': '§15O, stk. 2',
            'relation_type': 'hierarchical',
            'description': 'Hovedparagraf til anden stykke - alternative regler',
            'strength': 1.0,
            'confidence': 1.0
        },
        {
            'source': '§15P',
            'target': '§15P, stk. 2',
            'relation_type': 'hierarchical',
            'description': 'Hovedparagraf til anden stykke',
            'strength': 1.0,
            'confidence': 1.0
        },
        {
            'source': '§15P',
            'target': '§15P, stk. 3',
            'relation_type': 'hierarchical',
            'description': 'Hovedparagraf til tredje stykke',
            'strength': 1.0,
            'confidence': 1.0
        }
    ]
    
    # FORSKNINGS- OG UDVIKLINGSRELATIONER
    forskning_relations = [
        {
            'source': '§8B',
            'target': '§8H',
            'relation_type': 'conceptual',
            'description': 'Forskningsfradrag - erhvervsmæssig vs. gavefradrag til forskning',
            'strength': 0.80,
            'confidence': 0.90
        }
    ]
    
    # EXPLICIT REFERENCES (faktiske henvisninger i teksten)
    reference_relations = [
        {
            'source': '§16A, stk. 5',
            'target': '§16',
            'relation_type': 'explicit_reference',
            'description': 'Hovedaktionærudbytte henviser til personalegoder regler',
            'strength': 0.95,
            'confidence': 1.0
        },
        {
            'source': '§7P',
            'target': '§28',
            'relation_type': 'explicit_reference',
            'description': 'Medarbejderaktier henviser til personaleoption regler',
            'strength': 0.90,
            'confidence': 0.95
        }
    ]
    
    # DOBBELTBESKATNING RELATIONSHIPS
    dobbeltbeskatning_relations = [
        {
            'source': '§33',
            'target': '§33A',
            'relation_type': 'conceptual',
            'description': 'Dobbeltbeskatning - hovedregel og specialbestemmelser',
            'strength': 0.85,
            'confidence': 0.90
        }
    ]
    
    # ALTERNATIVE/VALG RELATIONSHIPS
    alternative_relations = [
        {
            'source': '§15O, stk. 1',
            'target': '§15O, stk. 2',
            'relation_type': 'alternative',
            'description': 'Bundfradrag vs faktiske udgifter - valgmulighed',
            'strength': 0.90,
            'confidence': 0.95
        },
        {
            'source': '§15P, stk. 1',
            'target': '§15P, stk. 3',
            'relation_type': 'alternative',
            'description': 'Bundfradrag vs faktiske udgifter - valgmulighed',
            'strength': 0.90,
            'confidence': 0.95
        }
    ]
    
    # Combine all relations
    relations.extend(bundfradrag_relations)
    relations.extend(personalegoder_relations)
    relations.extend(rente_relations)
    relations.extend(hierarchical_relations)
    relations.extend(forskning_relations)
    relations.extend(reference_relations)
    relations.extend(dobbeltbeskatning_relations)
    relations.extend(alternative_relations)
    
    return relations

def main():
    """Main function to build and save the knowledge graph"""
    
    print("Building manual Ligningsloven knowledge graph...")
    
    # Extract entities
    print("Extracting entities...")
    try:
        entities = extract_entities_from_markdown('JAILA/graph retriever/Ligningsloven (LBK nr 1162 af 01-09-2016).md')
        print(f"Extracted {len(entities)} entities")
    except Exception as e:
        print(f"Error extracting entities: {e}")
        print("Using simplified entity list...")
        # Create basic entities for the relations we have
        entities = [
            {'id': '§15O', 'type': 'paragraph', 'title': '§ 15 O', 'content': 'Bundfradrag for fritidsboliger'},
            {'id': '§15P', 'type': 'paragraph', 'title': '§ 15 P', 'content': 'Bundfradrag for helårsboliger - særlig regel'},
            {'id': '§15Q', 'type': 'paragraph', 'title': '§ 15 Q', 'content': 'Bundfradrag for helårsboliger - hovedregel'},
            {'id': '§15R', 'type': 'paragraph', 'title': '§ 15 R', 'content': 'Bundfradrag for aktiver (biler, både mv.)'},
            {'id': '§16', 'type': 'paragraph', 'title': '§ 16', 'content': 'Personalegoder'},
            {'id': '§16A', 'type': 'paragraph', 'title': '§ 16 A', 'content': 'Aktieudbytte'},
            {'id': '§7', 'type': 'paragraph', 'title': '§ 7', 'content': 'Skattefrie gaver og ydelser'},
            {'id': '§7A', 'type': 'paragraph', 'title': '§ 7 A', 'content': 'Undtagelser fra skattefrihed'},
            {'id': '§5', 'type': 'paragraph', 'title': '§ 5', 'content': 'Rentefradrag'},
            {'id': '§5A', 'type': 'paragraph', 'title': '§ 5 A', 'content': 'Nedskrivning af rentetilgodehavender'},
            {'id': '§5B', 'type': 'paragraph', 'title': '§ 5 B', 'content': 'Rentefradrag ved skattepligtsændringer'},
            {'id': '§5C', 'type': 'paragraph', 'title': '§ 5 C', 'content': 'Overdragelse af rentebærende fordringer'},
            {'id': '§8', 'type': 'paragraph', 'title': '§ 8', 'content': 'Erhvervsmæssige fradrag'},
            {'id': '§8A', 'type': 'paragraph', 'title': '§ 8 A', 'content': 'Fradrag for gaver til almennyttige formål'},
            {'id': '§8B', 'type': 'paragraph', 'title': '§ 8 B', 'content': 'Forsknings- og udviklingsudgifter'},
            {'id': '§8H', 'type': 'paragraph', 'title': '§ 8 H', 'content': 'Gaver til forskningsinstitutioner'},
            {'id': '§33', 'type': 'paragraph', 'title': '§ 33', 'content': 'Dobbeltbeskatning'},
            {'id': '§33A', 'type': 'paragraph', 'title': '§ 33 A', 'content': 'Dobbeltbeskatning - specialbestemmelser'},
            {'id': '§7P', 'type': 'paragraph', 'title': '§ 7 P', 'content': 'Medarbejderaktier'},
            {'id': '§28', 'type': 'paragraph', 'title': '§ 28', 'content': 'Personaleoptions'},
        ]
        print(f"Created {len(entities)} basic entities")
    
    # Build relations
    print("Building expert relations...")
    relations = build_knowledge_graph()
    print(f"Created {len(relations)} expert relations")
    
    # Create graph
    graph = {
        'metadata': {
            'source': 'Ligningsloven (LBK nr 1162 af 01-09-2016)',
            'created': datetime.now().isoformat(),
            'method': 'manual_legal_expert_analysis',
            'entities_count': len(entities),
            'relations_count': len(relations),
            'average_strength': sum(r['strength'] for r in relations) / len(relations),
            'average_confidence': sum(r['confidence'] for r in relations) / len(relations)
        },
        'entities': entities,
        'relations': relations
    }
    
    # Save graph
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"ligningsloven_manual_expert_graph_{timestamp}.json"
    
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(graph, f, ensure_ascii=False, indent=2)
    
    print(f"\nManual Expert Knowledge Graph Summary:")
    print(f"- Entities: {len(entities)}")
    print(f"- Relations: {len(relations)}")
    print(f"- Average strength: {graph['metadata']['average_strength']:.2f}")
    print(f"- Average confidence: {graph['metadata']['average_confidence']:.2f}")
    print(f"- Saved to: {filename}")
    
    # Print relation types breakdown
    relation_types = {}
    for relation in relations:
        rel_type = relation['relation_type']
        relation_types[rel_type] = relation_types.get(rel_type, 0) + 1
    
    print("\nRelation Types:")
    for rel_type, count in relation_types.items():
        print(f"- {rel_type}: {count}")
    
    print("\nSample Relations:")
    for i, relation in enumerate(relations[:10]):
        print(f"{i+1}. {relation['source']} → {relation['target']} ({relation['relation_type']})")
        print(f"   {relation['description']}")

if __name__ == "__main__":
    main() 