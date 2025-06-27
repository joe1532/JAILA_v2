#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Byg Graph med GPT-4o-2024-08-06
Bruger clean test data og grupperer efter kapitler for maksimal kontekst
Ingen batching - direkte API kald for bedste resultat
"""

import json
import os
import re
from typing import List, Dict, Any, Optional
from openai import OpenAI
from dataclasses import dataclass
from datetime import datetime

@dataclass
class GraphRelation:
    source: str
    target: str
    relation_type: str
    strength: float
    explanation: str
    confidence: float

@dataclass
class GraphNode:
    id: str
    content: str
    metadata: Dict[str, Any]
    relations: List[GraphRelation]

class TaxLawGraph:
    """Graf til skatteregler med nodes og relations"""
    
    def __init__(self, law_name: str):
        self.law_name = law_name
        self.nodes: Dict[str, GraphNode] = {}
        self.relations: List[GraphRelation] = []
        self.metadata = {
            'created_at': datetime.now().isoformat(),
            'model_used': 'gpt-4o-2024-08-06',
            'law_name': law_name
        }
    
    def add_node(self, paragraph_id: str, content: str, metadata: Dict[str, Any]):
        """Tilføj node til graf"""
        self.nodes[paragraph_id] = GraphNode(
            id=paragraph_id,
            content=content,
            metadata=metadata,
            relations=[]
        )
    
    def add_relation(self, source: str, target: str, relation_type: str, 
                    strength: float, explanation: str, confidence: float = 0.0):
        """Tilføj relation til graf"""
        relation = GraphRelation(
            source=source,
            target=target,
            relation_type=relation_type,
            strength=strength,
            explanation=explanation,
            confidence=confidence
        )
        self.relations.append(relation)
        
        # Tilføj også til source node hvis den findes
        if source in self.nodes:
            self.nodes[source].relations.append(relation)
    
    def get_statistics(self) -> Dict[str, Any]:
        """Få graf statistikker"""
        relation_types = {}
        for rel in self.relations:
            relation_types[rel.relation_type] = relation_types.get(rel.relation_type, 0) + 1
        
        return {
            'total_nodes': len(self.nodes),
            'total_relations': len(self.relations),
            'relation_types': relation_types,
            'avg_strength': sum(r.strength for r in self.relations) / len(self.relations) if self.relations else 0,
            'avg_confidence': sum(r.confidence for r in self.relations) / len(self.relations) if self.relations else 0
        }

class GraphBuilderGPT4o:
    """Graph builder der bruger GPT-4o-2024-08-06 til relation extraction"""
    
    def __init__(self, api_key: Optional[str] = None):
        self.client = OpenAI(api_key=api_key or os.getenv('OPENAI_API_KEY'))
        self.model = "gpt-4o-2024-08-06"
        self.total_cost = 0.0
    
    def build_graph(self, paragraphs: List[Dict[str, Any]]) -> TaxLawGraph:
        """Byg komplet graf fra paragraffer"""
        
        # Gruppér paragraffer efter kapitler for maksimal kontekst
        chapters = self._group_paragraphs_by_chapter(paragraphs)
        
        # Opret graf
        law_name = paragraphs[0]['metadata']['law_name'] if paragraphs else "Ukendt lov"
        graph = TaxLawGraph(law_name)
        
        # Tilføj alle noder først
        for paragraph in paragraphs:
            graph.add_node(
                paragraph['id'],
                paragraph['content'],
                paragraph['metadata']
            )
        
        print(f"🔗 Bygger graf med {len(paragraphs)} paragraffer i {len(chapters)} kapitler")
        
        # Process hvert kapitel med maksimal kontekst
        for chapter_name, chapter_paragraphs in chapters.items():
            print(f"\n📋 Processing {chapter_name} ({len(chapter_paragraphs)} paragraffer)")
            
            relations = self._extract_relations_for_chapter(chapter_paragraphs, paragraphs)
            
            # Tilføj relationer til graf
            for relation in relations:
                graph.add_relation(**relation)
            
            print(f"   ✅ Fundet {len(relations)} relationer i {chapter_name}")
        
        # Print statistikker
        stats = graph.get_statistics()
        print(f"\n📊 GRAF STATISTIKKER:")
        print(f"   Nodes: {stats['total_nodes']}")
        print(f"   Relationer: {stats['total_relations']}")
        print(f"   Gennemsnitlig styrke: {stats['avg_strength']:.2f}")
        print(f"   Gennemsnitlig confidence: {stats['avg_confidence']:.2f}")
        print(f"   Relation typer: {stats['relation_types']}")
        print(f"   Total API cost: ${self.total_cost:.4f}")
        
        return graph
    
    def _group_paragraphs_by_chapter(self, paragraphs: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
        """Gruppér paragraffer efter kapitler"""
        chapters = {}
        for paragraph in paragraphs:
            chapter = paragraph['metadata']['chapter']
            if chapter not in chapters:
                chapters[chapter] = []
            chapters[chapter].append(paragraph)
        return chapters
    
    def _extract_relations_for_chapter(self, chapter_paragraphs: List[Dict[str, Any]], 
                                     all_paragraphs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Extract relationer for et kapitel med fuld kontekst"""
        
        # Opret prompt med maksimal kontekst
        prompt = self._create_relation_extraction_prompt(chapter_paragraphs, all_paragraphs)
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "Du er en ekspert i danske skatteregler og juridisk analyse. Du skal identificere logiske forbindelser mellem paragraffers indhold og skabe en knowledge graph af relationer."
                    },
                    {
                        "role": "user", 
                        "content": prompt
                    }
                ],
                temperature=0.1,
                max_tokens=4000
            )
            
            # Beregn cost
            input_tokens = response.usage.prompt_tokens
            output_tokens = response.usage.completion_tokens
            cost = (input_tokens * 0.0025 + output_tokens * 0.01) / 1000  # GPT-4o prices
            self.total_cost += cost
            
            # Parse response
            relations = self._parse_gpt_response(response.choices[0].message.content)
            return relations
            
        except Exception as e:
            print(f"❌ Fejl ved GPT-4o kald: {e}")
            return []
    
    def _create_relation_extraction_prompt(self, chapter_paragraphs: List[Dict[str, Any]], 
                                         all_paragraphs: List[Dict[str, Any]]) -> str:
        """Opret prompt til relation extraction med fuld kontekst"""
        
        chapter_name = chapter_paragraphs[0]['metadata']['chapter']
        
        # Formatér kapitlets paragraffer
        chapter_text = f"KAPITEL: {chapter_name}\n\n"
        for para in chapter_paragraphs:
            chapter_text += f"{para['id']}: {para['metadata']['title']}\n"
            chapter_text += f"Indhold: {para['content']}\n\n"
        
        # Tilføj referenceliste til alle paragraffer 
        reference_list = "\nALLE TILGÆNGELIGE PARAGRAFFER TIL REFERENCE:\n"
        for para in all_paragraphs:
            reference_list += f"{para['id']}: {para['metadata']['title']} ({para['metadata']['chapter']})\n"
        
        prompt = f"""
OPGAVE: Identificér logiske relationer mellem paragrafferne i dette kapitel og til andre paragraffer.

{chapter_text}

{reference_list}

RELATION TYPER:
1. "explicit_reference" - Direkte henvisninger (§X, jf. §Y)
2. "hierarchical" - Hierarkisk relation (generel → specifik regel)  
3. "conceptual" - Begrebsmæssig forbindelse (samme emne/koncept)
4. "procedural" - Procesmæssig sammenhæng (rækkefølge i sagsbehandling)

SVAR FORMAT (JSON):
{{
  "relations": [
    {{
      "source": "§X",
      "target": "§Y", 
      "relation_type": "explicit_reference",
      "strength": 0.95,
      "explanation": "§X henviser direkte til §Y med 'jf. §Y'",
      "confidence": 0.9
    }}
  ]
}}

KRAV:
- Kun relationer til paragraffer der findes i referencelisten
- Strength: 0.0-1.0 (hvor stærk er forbindelsen)
- Confidence: 0.0-1.0 (hvor sikker er du på relationen)
- Kun reelle, logiske forbindelser
- Minimum 2-3 relationer hvis muligt

Identificér nu relationer for {chapter_name}:
"""
        return prompt
    
    def _parse_gpt_response(self, response_text: str) -> List[Dict[str, Any]]:
        """Parse GPT response til relationer"""
        try:
            # Find JSON i response
            json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
            if not json_match:
                print("❌ Ingen JSON fundet i GPT response")
                return []
            
            json_str = json_match.group(0)
            data = json.loads(json_str)
            
            if 'relations' not in data:
                print("❌ Ingen 'relations' key i JSON")
                return []
            
            # Validér og clean relationer
            clean_relations = []
            for rel in data['relations']:
                if self._validate_relation(rel):
                    clean_relations.append({
                        'source': rel['source'],
                        'target': rel['target'],
                        'relation_type': rel['relation_type'],
                        'strength': float(rel['strength']),
                        'explanation': rel['explanation'],
                        'confidence': float(rel.get('confidence', 0.8))
                    })
            
            return clean_relations
            
        except json.JSONDecodeError as e:
            print(f"❌ JSON parse fejl: {e}")
            print(f"Response text: {response_text[:200]}...")
            return []
        except Exception as e:
            print(f"❌ Fejl ved parsing: {e}")
            return []
    
    def _validate_relation(self, relation: Dict[str, Any]) -> bool:
        """Validér at relation har korrekt format"""
        required_fields = ['source', 'target', 'relation_type', 'strength', 'explanation']
        
        for field in required_fields:
            if field not in relation:
                print(f"❌ Mangler field: {field}")
                return False
        
        # Validér ID format
        if not re.match(r'^§\d+[A-Z]*$', relation['source']):
            print(f"❌ Ugyldig source ID: {relation['source']}")
            return False
            
        if not re.match(r'^§\d+[A-Z]*$', relation['target']):
            print(f"❌ Ugyldig target ID: {relation['target']}")
            return False
        
        # Validér strength
        if not (0.0 <= relation['strength'] <= 1.0):
            print(f"❌ Ugyldig strength: {relation['strength']}")
            return False
        
        return True

def save_graph_to_json(graph: TaxLawGraph, filename: str):
    """Gem graf til JSON fil"""
    
    graph_data = {
        'metadata': graph.metadata,
        'nodes': {
            node_id: {
                'id': node.id,
                'content': node.content,
                'metadata': node.metadata
            }
            for node_id, node in graph.nodes.items()
        },
        'relations': [
            {
                'source': rel.source,
                'target': rel.target,
                'relation_type': rel.relation_type,
                'strength': rel.strength,
                'explanation': rel.explanation,
                'confidence': rel.confidence
            }
            for rel in graph.relations
        ],
        'statistics': graph.get_statistics()
    }
    
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(graph_data, f, ensure_ascii=False, indent=2)
    
    print(f"💾 Graf gemt til {filename}")

def main():
    print("🔗 BYGGER GRAF MED GPT-4o-2024-08-06")
    print("="*50)
    
    # Check API key
    if not os.getenv('OPENAI_API_KEY'):
        print("❌ OPENAI_API_KEY environment variable ikke sat")
        return
    
    # Load extended test data with pension paragraphs
    try:
        with open('extended_test_data_with_pension.json', 'r', encoding='utf-8') as f:
            paragraphs = json.load(f)
        print(f"✅ Loaded {len(paragraphs)} paragraffer (inkl. pensionsrelaterede)")
    except FileNotFoundError:
        print("❌ extended_test_data_with_pension.json ikke fundet")
        return
    
    # Byg graf
    builder = GraphBuilderGPT4o()
    graph = builder.build_graph(paragraphs)
    
    # Gem graf
    output_file = f"ligningsloven_graph_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    save_graph_to_json(graph, output_file)
    
    print(f"\n🎯 GRAF BYGGET SUCCESSFULDT!")
    print(f"   Model: {builder.model}")
    print(f"   Output: {output_file}")
    print(f"   Total cost: ${builder.total_cost:.4f}")

if __name__ == "__main__":
    main() 