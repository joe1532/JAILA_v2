#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Chunk Enricher med GPT-4o
Beriger eksisterende fallback chunks med AI analyse fra OpenAI GPT-4o
"""

import os
import json
import argparse
import time
from pathlib import Path
from typing import Dict, List, Optional
import openai
from openai import OpenAI
import re

class GPT4oChunkEnricher:
    """Beriger chunks med GPT-4o AI analyse"""
    
    def __init__(self, api_key: Optional[str] = None, demo_mode: bool = False):
        self.demo_mode = demo_mode
        if not demo_mode:
            self.client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))
        else:
            self.client = None
            print("DEMO MODE: Ingen API calls vil blive lavet")
        self.model = "gpt-4o"
        self.rate_limit_delay = 1.0  # Sekunder mellem requests
        
    def enrich_chunk(self, chunk: Dict) -> Dict:
        """Berig en enkelt chunk med AI analyse"""
        
        # Skip hvis chunken allerede er beriget
        if chunk.get("metadata", {}).get("status") != "fallback":
            print(f"Springer chunk over - allerede beriget: {chunk.get('metadata', {}).get('chunk_id', 'unknown')}")
            return chunk
            
        # Byg prompt
        prompt = self._build_enrichment_prompt(chunk)
        
        try:
            print(f"Beriger chunk: {chunk.get('metadata', {}).get('title', 'Unknown')}")
            
            # Kald GPT-4o
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self._get_system_prompt()},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
                max_tokens=1000
            )
            
            # Parse AI respons
            ai_response = response.choices[0].message.content.strip()
            enrichment_data = self._parse_ai_response(ai_response)
            
            # Opdater chunk med AI data
            enriched_chunk = self._apply_enrichment(chunk, enrichment_data)
            
            # Rate limiting
            time.sleep(self.rate_limit_delay)
            
            return enriched_chunk
            
        except Exception as e:
            print(f"Fejl ved berigelse af chunk: {e}")
            # Returner original chunk ved fejl
            return chunk
    
    def _get_system_prompt(self) -> str:
        """System prompt for GPT-4o"""
        return """Du er en juridisk AI-assistent der analyserer danske lovtekster.

Du skal analysere lovtekster og returnere JSON med følgende felter:

{
  "law_id": "kort_id_for_loven",
  "title": "præcis_titel_på_sektionen", 
  "summary": "kort_sammenfatning_af_indholdet",
  "keywords": ["nøgleord1", "nøgleord2", "nøgleord3"],
  "entities": ["entitet1", "entitet2"],
  "rule_type": "hovedregel|undtagelse|fortolkning|henvisning"
}

Hvor:
- law_id: Kort ID udledt fra lovens navn (fx "digitallov", "kildeskatteloven")
- title: Den præcise titel på paragraffen/sektionen
- summary: 1-2 sætninger om hvad reglen betyder
- keywords: 3-5 relevante søgeord for juridiske begreber
- entities: Specifikke juridiske enheder, myndigheder, eller begreber
- rule_type: Klassificering af regeltypen

Svar KUN med valid JSON."""

    def _build_enrichment_prompt(self, chunk: Dict) -> str:
        """Byg prompt til berigelse af chunk"""
        embedding_text = chunk.get("embedding_text", "")
        current_title = chunk.get("metadata", {}).get("title", "")
        
        return f"""Analyser følgende danske lovtekst og berig metadata:

Nuværende titel: {current_title}

Lovtekst:
{embedding_text}

Generer forbedret metadata som JSON."""

    def _parse_ai_response(self, response: str) -> Dict:
        """Parse AI respons til dict"""
        try:
            # Fjern eventuelle markdown kodeblokke
            response = re.sub(r'^```json\s*', '', response, flags=re.MULTILINE)
            response = re.sub(r'^```\s*$', '', response, flags=re.MULTILINE)
            response = response.strip()
            
            # Find JSON object
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
            else:
                return json.loads(response)
                
        except json.JSONDecodeError as e:
            print(f"Fejl ved parsing af AI respons: {e}")
            print(f"Respons var: {response}")
            return {}
    
    def _apply_enrichment(self, chunk: Dict, enrichment: Dict) -> Dict:
        """Anvend berigelse på chunk"""
        enriched = chunk.copy()
        
        # Opdater metadata
        metadata = enriched.get("metadata", {})
        
        # Anvend berigelse hvis den er valid
        if enrichment:
            if "law_id" in enrichment:
                metadata["law_id"] = enrichment["law_id"]
            if "title" in enrichment:
                metadata["title"] = enrichment["title"]
            if "summary" in enrichment:
                metadata["summary"] = enrichment["summary"]
            
            # Tilføj nye felter direkte i metadata
            if "keywords" in enrichment:
                metadata["keywords"] = enrichment["keywords"]
            if "entities" in enrichment:
                metadata["entities"] = enrichment["entities"]
            if "rule_type" in enrichment:
                metadata["rule_type"] = enrichment["rule_type"]
        
        # Opdater status
        metadata["status"] = "enriched"
        metadata["enriched_with"] = "gpt-4o"
        
        # Forbedre quality score
        enriched["quality_score"] = 0.8
        
        enriched["metadata"] = metadata
        return enriched

    def process_jsonl_file(self, input_file: str, output_file: str = None) -> Dict:
        """Process en JSONL fil"""
        input_path = Path(input_file)
        if not input_path.exists():
            raise FileNotFoundError(f"Input fil ikke fundet: {input_file}")
        
        if output_file is None:
            output_file = str(input_path.parent / f"{input_path.stem}_enriched.jsonl")
        
        chunks = []
        enriched_count = 0
        skipped_count = 0
        
        # Læs chunks fra JSONL
        print(f"Læser chunks fra: {input_file}")
        with open(input_file, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                try:
                    chunk = json.loads(line.strip())
                    chunks.append(chunk)
                except json.JSONDecodeError as e:
                    print(f"Fejl på linje {line_num}: {e}")
        
        print(f"Læste {len(chunks)} chunks")
        
        # Berig chunks
        enriched_chunks = []
        for i, chunk in enumerate(chunks, 1):
            print(f"Behandler chunk {i}/{len(chunks)}")
            
            if chunk.get("metadata", {}).get("status") == "fallback":
                enriched_chunk = self.enrich_chunk(chunk)
                enriched_chunks.append(enriched_chunk)
                enriched_count += 1
            else:
                enriched_chunks.append(chunk)
                skipped_count += 1
        
        # Gem berigede chunks
        print(f"Gemmer berigede chunks til: {output_file}")
        with open(output_file, 'w', encoding='utf-8') as f:
            for chunk in enriched_chunks:
                f.write(json.dumps(chunk, ensure_ascii=False) + '\n')
        
        return {
            "total_chunks": len(chunks),
            "enriched_chunks": enriched_count,
            "skipped_chunks": skipped_count,
            "output_file": output_file
        }

def main():
    parser = argparse.ArgumentParser(description="Berig chunks med GPT-4o")
    parser.add_argument("input_file", help="Input JSONL fil med chunks")
    parser.add_argument("--output", "-o", help="Output fil (standard: input_enriched.jsonl)")
    parser.add_argument("--api-key", help="OpenAI API nøgle (eller brug OPENAI_API_KEY env var)")
    parser.add_argument("--delay", type=float, default=1.0, help="Delay mellem API calls (sekunder)")
    
    args = parser.parse_args()
    
    try:
        enricher = GPT4oChunkEnricher(api_key=args.api_key)
        enricher.rate_limit_delay = args.delay
        
        result = enricher.process_jsonl_file(args.input_file, args.output)
        
        print("\n=== Berigelse Afsluttet ===")
        print(f"Total chunks: {result['total_chunks']}")
        print(f"Berigede chunks: {result['enriched_chunks']}")
        print(f"Sprunget over: {result['skipped_chunks']}")
        print(f"Output fil: {result['output_file']}")
        
    except Exception as e:
        print(f"Fejl: {e}")
        exit(1)

if __name__ == "__main__":
    main() 