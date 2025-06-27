#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script til at regenerere LBK filer med temporal felter i toppen
Bruger den opdaterede chunkerlbkg.py med temporal felter først
"""

import os
import sys
import json
import shutil
from pathlib import Path

# Tilføj chunker til path
sys.path.append(os.path.join(os.path.dirname(__file__), "gamle filer", "Chunker"))

from chunkerlbkg import process_file

def regenerate_lbkg_files():
    """Regenerer alle LBK filer med temporal felter i toppen"""
    
    # Input og output mapper
    input_dir = "- gamle filer/chunker/lbkg/input"
    output_dir = "- gamle filer/chunker/lbkg/output_temporal_first"
    
    # Opret output mappe
    os.makedirs(output_dir, exist_ok=True)
    
    # Find alle DOCX filer i input mappen
    input_path = Path(input_dir)
    docx_files = list(input_path.glob("*.docx"))
    
    if not docx_files:
        print(f"❌ Ingen DOCX filer fundet i {input_dir}")
        return
    
    print(f"🔍 Fundet {len(docx_files)} DOCX filer:")
    for file in docx_files:
        print(f"   - {file.name}")
    
    print(f"\n🚀 Starter regenerering med temporal felter først...")
    
    # Process hver fil
    for docx_file in docx_files:
        print(f"\n📄 Behandler: {docx_file.name}")
        
        try:
            # Kør chunker med opdateret metadata struktur
            result = process_file(
                file_path=str(docx_file),
                use_llm=True,  # Brug LLM for bedre metadata
                use_batch=False,
                batch_size=10,
                max_workers=5
            )
            
            if result:
                print(f"✅ {docx_file.name} behandlet succesfuldt")
                
                # Find output fil
                output_file = None
                for file in os.listdir("output"):
                    if file.startswith(docx_file.stem) and file.endswith("_chunks.jsonl"):
                        output_file = os.path.join("output", file)
                        break
                
                if output_file:
                    # Flyt til den nye output mappe
                    new_output_file = os.path.join(output_dir, os.path.basename(output_file))
                    shutil.move(output_file, new_output_file)
                    print(f"📁 Flyttet til: {new_output_file}")
                    
                    # Verificer temporal felter er først
                    verify_temporal_fields_first(new_output_file)
                else:
                    print(f"⚠️  Kunne ikke finde output fil for {docx_file.name}")
            else:
                print(f"❌ Fejl ved behandling af {docx_file.name}")
                
        except Exception as e:
            print(f"❌ Fejl ved behandling af {docx_file.name}: {e}")
    
    print(f"\n🎯 Regenerering færdig! Filer gemt i: {output_dir}")

def verify_temporal_fields_first(file_path):
    """Verificer at temporal felter er først i JSON strukturen"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            first_line = f.readline().strip()
            if first_line:
                chunk = json.loads(first_line)
                
                # Tjek de første felter
                keys = list(chunk.keys())
                expected_first_fields = [
                    "document_class",
                    "version_priority", 
                    "is_current_version",
                    "version_group",
                    "effective_from"
                ]
                
                # Verificer at temporal felter er blandt de første
                first_5_keys = keys[:5]
                temporal_fields_found = sum(1 for field in expected_first_fields if field in first_5_keys)
                
                if temporal_fields_found >= 3:
                    print(f"✅ Temporal felter er i toppen: {first_5_keys[:3]}")
                else:
                    print(f"⚠️  Temporal felter ikke i toppen: {first_5_keys}")
                    
    except Exception as e:
        print(f"❌ Fejl ved verificering af {file_path}: {e}")

if __name__ == "__main__":
    print("🔄 Regenererer LBK filer med temporal felter i toppen...")
    regenerate_lbkg_files() 