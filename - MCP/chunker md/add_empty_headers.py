#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re

def add_empty_headers(content):
    """
    Tilføjer tomme markdown headers efterfulgt af linjeskift.
    Juridisk tekst vises som normal tekst på separate linjer.
    """
    
    # Split content into lines
    lines = content.split('\n')
    processed_lines = []
    
    for line in lines:
        original_line = line
        
        # Skip empty lines and lines that already have headers
        if not line.strip() or line.strip().startswith('#'):
            processed_lines.append(line)
            continue
        
        # 1. AFSNIT (største niveau) - brug tom #
        if re.match(r'^AFSNIT\s+[IVX]+[AB]?\.', line.strip()):
            processed_lines.append("# ")
            processed_lines.append(line.strip())
            continue
        
        # 2. § (paragraf) - brug tom ##
        if re.match(r'^§\s*\d+[A-Z]?\s*[AB]?\.', line.strip()):
            processed_lines.append("## ")
            processed_lines.append(line.strip())
            continue
        
        # 3. Stk. (stykke) - brug tom ###
        if re.match(r'^Stk\.\s+\d+\.', line.strip()):
            processed_lines.append("### ")
            processed_lines.append(line.strip())
            continue
        
        # 4. Nummererede punkter - brug tom ####
        if re.match(r'^\d+\.\s+', line.strip()):
            processed_lines.append("#### ")
            processed_lines.append(line.strip())
            continue
        
        # 5. Nummererede punkter med ) - brug tom ####
        if re.match(r'^\d+\)\s+', line.strip()):
            processed_lines.append("#### ")
            processed_lines.append(line.strip())
            continue
        
        # Alle andre linjer
        processed_lines.append(line)
    
    return '\n'.join(processed_lines)

def process_files():
    """Process all markdown files in the input directory."""
    
    input_dir = "./input"
    output_dir = "./input_empty_headers"
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Process all .md files in input directory
    for filename in os.listdir(input_dir):
        if filename.endswith('.md'):
            input_path = os.path.join(input_dir, filename)
            output_filename = filename.replace('.md', '_empty_headers.md')
            output_path = os.path.join(output_dir, output_filename)
            
            print(f"Processing {filename}...")
            
            with open(input_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Add empty headers
            processed_content = add_empty_headers(content)
            
            # Write to output file
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(processed_content)
            
            print(f"Saved to {output_filename}")

if __name__ == "__main__":
    process_files()
    print("All files processed successfully!") 