#!/usr/bin/env python3
"""
Script til at tilføje manglende version filtering felter til lovbekendtgørelse chunks
"""

import json
import os
from pathlib import Path
import re
from datetime import datetime

def extract_law_info(filename):
    """Ekstraherer lov information fra filnavn"""
    # Eksempel: "Ligningsloven (2025-04-11 nr. 42)_chunks.jsonl"
    
    # Ekstrahér lovnavn
    law_name = filename.split(' (')[0].lower().replace(' ', '_')
    
    # Ekstrahér dato og nummer
    match = re.search(r'\((\d{4}-\d{2}-\d{2}) nr\. (\d+)\)', filename)
    if match:
        date = match.group(1)
        number = match.group(2)
        
        # Beregn version priority baseret på dato
        date_obj = datetime.strptime(date, '%Y-%m-%d')
        # Brug år + måned + dag som priority (nyere = højere)
        version_priority = int(date_obj.strftime('%Y%m%d'))
        
        return {
            'law_name': law_name,
            'date': date,
            'number': number,
            'version_priority': version_priority,
            'law_version': f"LBK_{number}_{date.replace('-', '_')}",
            'version_group': law_name,
            'document_class': 'LegalBekendtgørelseDocument'
        }
    
    return None

def add_version_fields_to_chunk(chunk, law_info):
    """Tilføjer version filtering felter til en chunk"""
    
    # Tilføj de manglende felter
    chunk['version_priority'] = law_info['version_priority']
    chunk['is_current_version'] = True  # Antag alle er aktuelle for nu
    chunk['document_class'] = law_info['document_class']
    chunk['version_group'] = law_info['version_group']
    chunk['supersedes_versions'] = []  # Tom liste for nu
    
    # Sørg for at document_type er sat
    if 'document_type' not in chunk or not chunk['document_type']:
        chunk['document_type'] = 'lovbekendtgørelse'
    
    return chunk

def process_file(input_file, output_file, law_info):
    """Behandler en enkelt fil og tilføjer version felter"""
    
    print(f"📄 Behandler: {input_file.name}")
    print(f"   Lov: {law_info['law_name']}")
    print(f"   Dato: {law_info['date']}")
    print(f"   Version Priority: {law_info['version_priority']}")
    
    chunks_processed = 0
    
    with open(input_file, 'r', encoding='utf-8') as infile, \
         open(output_file, 'w', encoding='utf-8') as outfile:
        
        for line in infile:
            chunk = json.loads(line.strip())
            
            # Tilføj version felter
            chunk = add_version_fields_to_chunk(chunk, law_info)
            
            # Skriv opdateret chunk
            outfile.write(json.dumps(chunk, ensure_ascii=False) + '\n')
            chunks_processed += 1
    
    print(f"   ✅ Behandlet {chunks_processed} chunks")
    return chunks_processed

def main():
    """Hovedfunktion"""
    
    input_dir = Path("- gamle filer/chunker/lbkg/output")
    output_dir = Path("- gamle filer/chunker/lbkg/output_updated")
    
    print("🚀 TILFØJER VERSION FILTERING FELTER TIL LBK FILER")
    print("=" * 60)
    
    # Opret output mappe
    output_dir.mkdir(exist_ok=True)
    print(f"📁 Output mappe: {output_dir.absolute()}")
    
    # Find alle JSONL filer
    jsonl_files = list(input_dir.glob("*.jsonl"))
    
    if not jsonl_files:
        print("❌ Ingen JSONL filer fundet!")
        return
    
    print(f"📊 Fandt {len(jsonl_files)} filer at behandle")
    
    total_chunks = 0
    
    for input_file in jsonl_files:
        # Ekstrahér lov information
        law_info = extract_law_info(input_file.name)
        
        if not law_info:
            print(f"⚠️  Kunne ikke parse: {input_file.name}")
            continue
        
        # Definer output fil
        output_file = output_dir / input_file.name
        
        # Behandl filen
        try:
            chunks_count = process_file(input_file, output_file, law_info)
            total_chunks += chunks_count
            
        except Exception as e:
            print(f"❌ Fejl ved behandling af {input_file.name}: {e}")
    
    print(f"\n✅ BEHANDLING FULDFØRT!")
    print("=" * 60)
    print(f"📊 Behandlede filer: {len(jsonl_files)}")
    print(f"📦 Total chunks opdateret: {total_chunks}")
    print(f"📁 Opdaterede filer gemt i: {output_dir}")
    
    # Vis eksempel på tilføjede felter
    if jsonl_files:
        example_file = output_dir / jsonl_files[0].name
        if example_file.exists():
            print(f"\n🔍 EKSEMPEL PÅ TILFØJEDE FELTER ({jsonl_files[0].name}):")
            with open(example_file, 'r', encoding='utf-8') as f:
                chunk = json.loads(f.readline())
                
            version_fields = [
                'version_priority', 'is_current_version', 'document_class',
                'version_group', 'supersedes_versions', 'document_type'
            ]
            
            for field in version_fields:
                value = chunk.get(field, 'MANGLER')
                print(f"   {field}: {value}")

if __name__ == "__main__":
    main() 