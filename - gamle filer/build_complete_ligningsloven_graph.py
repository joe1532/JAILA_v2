#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Byg KOMPLET Ligningsloven Graph med GPT-4o-2024-08-06
ALLE 804 paragraffer fra DOCX fil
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

class CompleteLigningslovGraphBuilder:
    """Graph builder til KOMPLET Ligningsloven (804 paragraffer)"""
    
    def __init__(self, api_key: Optional[str] = None):
        self.client = OpenAI(api_key=api_key or os.getenv('OPENAI_API_KEY'))
        self.model = "gpt-4o-2024-08-06"
        self.total_cost = 0.0
        self.processed_chapters = 0
        self.total_chapters = 0
    
    def estimate_cost(self, paragraphs: List[Dict[str, Any]]) -> float:
        """Estimér API cost for alle paragraffer"""
        
        # Gruppér efter kapitler
        chapters = self._group_paragraphs_by_chapter(paragraphs)
        
        total_chars = 0
        for chapter_paragraphs in chapters.values():
            # Estimér prompt size for hvert kapitel
            chapter_text = sum(len(p['content']) for p in chapter_paragraphs)
            reference_list = sum(len(f"{p['id']}: {p['metadata']['title']}") for p in paragraphs)
            prompt_chars = chapter_text + reference_list + 1000  # base prompt
            total_chars += prompt_chars
        
        # Estimér tokens (dansk tekst ~3.5 chars per token)
        estimated_input_tokens = total_chars / 3.5
        estimated_output_tokens = len(chapters) * 800  # ~800 tokens output per chapter
        
        # GPT-4o pricing: $0.0025/1k input, $0.01/1k output  
        cost = (estimated_input_tokens * 0.0025 + estimated_output_tokens * 0.01) / 1000
        
        return cost
    
    def build_complete_graph(self, paragraphs: List[Dict[str, Any]]) -> TaxLawGraph:
        """Byg komplet graf fra ALLE paragraffer"""
        
        # Estimér cost først
        estimated_cost = self.estimate_cost(paragraphs)
        print(f"💰 ESTIMERET COST: ${estimated_cost:.2f} USD (~{estimated_cost * 7.4:.0f} DKK)")
        
        # Bekræft med brugeren (simuleret)
        print(f"🔗 Bygger KOMPLET graf med {len(paragraphs)} paragraffer")
        
        # Gruppér paragraffer efter kapitler for maksimal kontekst
        chapters = self._group_paragraphs_by_chapter(paragraphs)
        self.total_chapters = len(chapters)
        
        # Opret graf
        law_name = paragraphs[0]['metadata']['law_name'] if paragraphs else "Ligningsloven"
        graph = TaxLawGraph(law_name)
        
        # Tilføj alle noder først
        print(f"📄 Tilføjer {len(paragraphs)} noder...")
        for paragraph in paragraphs:
            graph.add_node(
                paragraph['id'],
                paragraph['content'],
                paragraph['metadata']
            )
        
        print(f"🔗 Processing {len(chapters)} kapitler med maksimal kontekst...")
        
        # Process hvert kapitel
        for chapter_name, chapter_paragraphs in chapters.items():
            self.processed_chapters += 1
            progress = (self.processed_chapters / self.total_chapters) * 100
            
            print(f"\n📋 [{self.processed_chapters}/{self.total_chapters}] {chapter_name}")
            print(f"    📊 Progress: {progress:.1f}% | Paragraffer: {len(chapter_paragraphs)}")
            
            relations = self._extract_relations_for_chapter(chapter_paragraphs, paragraphs)
            
            # Tilføj relationer til graf
            for relation in relations:
                graph.add_relation(**relation)
            
            print(f"    ✅ Fundet {len(relations)} relationer")
            print(f"    💰 Running cost: ${self.total_cost:.3f}")
        
        # Final statistikker
        stats = graph.get_statistics()
        print(f"\n📊 KOMPLET LIGNINGSLOVEN GRAF STATISTIKKER:")
        print(f"   📄 Total noder: {stats['total_nodes']}")
        print(f"   🔗 Total relationer: {stats['total_relations']}")
        print(f"   💪 Gennemsnitlig styrke: {stats['avg_strength']:.3f}")
        print(f"   🎯 Gennemsnitlig confidence: {stats['avg_confidence']:.3f}")
        print(f"   📊 Relation typer: {stats['relation_types']}")
        print(f"   💰 Total API cost: ${self.total_cost:.3f} USD ({self.total_cost * 7.4:.1f} DKK)")
        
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
        
        # Begræns referencelisten for store kapitler (API limits)
        if len(chapter_paragraphs) > 50:
            print(f"    ⚠️ Stort kapitel ({len(chapter_paragraphs)} paragraffer) - begrænser kontekst")
            # Fokusér på nærliggende paragraffer
            reference_paragraphs = self._get_nearby_paragraphs(chapter_paragraphs, all_paragraphs)
        else:
            reference_paragraphs = all_paragraphs
        
        # Opret prompt med kontekst
        prompt = self._create_relation_extraction_prompt(chapter_paragraphs, reference_paragraphs)
        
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
            cost = (input_tokens * 0.0025 + output_tokens * 0.01) / 1000
            self.total_cost += cost
            
            # Parse response
            relations = self._parse_gpt_response(response.choices[0].message.content)
            return relations
            
        except Exception as e:
            print(f"    ❌ Fejl ved GPT-4o kald: {e}")
            return []
    
    def _get_nearby_paragraphs(self, chapter_paragraphs: List[Dict[str, Any]], 
                              all_paragraphs: List[Dict[str, Any]], 
                              context_window: int = 100) -> List[Dict[str, Any]]:
        """Få nærliggende paragraffer for store kapitler"""
        
        chapter_ids = {p['id'] for p in chapter_paragraphs}
        
        # Find index range af kapitlet
        chapter_indices = []
        for i, p in enumerate(all_paragraphs):
            if p['id'] in chapter_ids:
                chapter_indices.append(i)
        
        if not chapter_indices:
            return all_paragraphs[:context_window]
        
        # Udvid vindue omkring kapitlet
        start_idx = max(0, min(chapter_indices) - context_window // 2)
        end_idx = min(len(all_paragraphs), max(chapter_indices) + context_window // 2)
        
        return all_paragraphs[start_idx:end_idx]
    
    def _create_relation_extraction_prompt(self, chapter_paragraphs: List[Dict[str, Any]], 
                                         reference_paragraphs: List[Dict[str, Any]]) -> str:
        """Opret prompt til relation extraction"""
        
        chapter_name = chapter_paragraphs[0]['metadata']['chapter']
        
        # Formatér kapitlets paragraffer (begræns til første 200 chars pr paragraf for store kapitler)
        chapter_text = f"KAPITEL: {chapter_name}\n\n"
        for para in chapter_paragraphs[:20]:  # Max 20 paragraffer i prompt
            content_preview = para['content'][:200] + "..." if len(para['content']) > 200 else para['content']
            chapter_text += f"{para['id']}: {para['metadata']['title']}\n"
            chapter_text += f"Indhold: {content_preview}\n\n"
        
        if len(chapter_paragraphs) > 20:
            chapter_text += f"... og {len(chapter_paragraphs) - 20} flere paragraffer\n\n"
        
        # Begræns referenceliste
        reference_list = "\nRELEVANTE PARAGRAFFER TIL REFERENCE:\n"
        for para in reference_paragraphs[:100]:  # Max 100 references
            reference_list += f"{para['id']}: {para['metadata']['title']}\n"
        
        prompt = f"""
OPGAVE: Identificér de vigtigste logiske relationer i dette kapitel.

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
- Fokusér på de VIGTIGSTE relationer (max 10 per kapitel)
- Kun relationer til paragraffer der findes i referencelisten
- Strength: 0.0-1.0, Confidence: 0.0-1.0
- Prioritér explicit_reference og hierarchical relationer

Identificér relationer for {chapter_name}:
"""
        return prompt
    
    def _parse_gpt_response(self, response_text: str) -> List[Dict[str, Any]]:
        """Parse GPT response til relationer"""
        try:
            json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
            if not json_match:
                return []
            
            data = json.loads(json_match.group(0))
            
            if 'relations' not in data:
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
            
        except Exception as e:
            print(f"    ❌ Parse fejl: {str(e)[:100]}")
            return []
    
    def _validate_relation(self, relation: Dict[str, Any]) -> bool:
        """Validér relation format"""
        required_fields = ['source', 'target', 'relation_type', 'strength', 'explanation']
        
        for field in required_fields:
            if field not in relation:
                return False
        
        # Validér ID format (tillad flere varianter)
        if not re.match(r'^§\d+[A-Z]*$', relation['source']) and not re.match(r'^§\d+', relation['source']):
            return False
            
        if not re.match(r'^§\d+[A-Z]*$', relation['target']) and not re.match(r'^§\d+', relation['target']):
            return False
        
        # Validér strength
        if not (0.0 <= relation['strength'] <= 1.0):
            return False
        
        return True

def save_complete_graph(graph: TaxLawGraph, filename: str):
    """Gem komplet graf til JSON fil"""
    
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
    
    print(f"💾 KOMPLET graf gemt til {filename}")

def main():
    print("🏛️ BYGGER KOMPLET LIGNINGSLOVEN KNOWLEDGE GRAPH")
    print("="*60)
    print("📋 Model: GPT-4o-2024-08-06")
    print("📄 Source: law_from_docx.json (804 paragraffer)")
    print("🎯 Mål: Komplet knowledge graph af Ligningsloven")
    
    # Check API key
    if not os.getenv('OPENAI_API_KEY'):
        print("❌ OPENAI_API_KEY environment variable ikke sat")
        return
    
    # Load komplet datasæt
    try:
        with open('law_from_docx.json', 'r', encoding='utf-8') as f:
            paragraphs = json.load(f)
        print(f"✅ Loaded {len(paragraphs)} paragraffer fra DOCX")
    except FileNotFoundError:
        print("❌ law_from_docx.json ikke fundet")
        return
    
    # Byg komplet graf
    builder = CompleteLigningslovGraphBuilder()
    graph = builder.build_complete_graph(paragraphs)
    
    # Gem graf
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_file = f"complete_ligningsloven_graph_{timestamp}.json"
    save_complete_graph(graph, output_file)
    
    print(f"\n🎯 KOMPLET LIGNINGSLOVEN GRAF FÆRDIG!")
    print(f"   📄 Noder: {len(graph.nodes)}")
    print(f"   🔗 Relationer: {len(graph.relations)}")
    print(f"   💰 Total cost: ${builder.total_cost:.3f} USD")
    print(f"   📁 Output: {output_file}")
    print(f"\n🚀 KLAR TIL JAILA INTEGRATION!")

if __name__ == "__main__":
    main() 