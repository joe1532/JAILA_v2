#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re

def add_clean_structure(content):
    """
    Tilføjer simple struktur-markører til dansk juridisk tekst.
    Bruger ingen markdown-syntax for at undgå blå tekst og synlige tegn.
    """
    
    # Split content into lines
    lines = content.split('\n')
    processed_lines = []
    
    for line in lines:
        original_line = line
        
        # Skip empty lines and lines that already have prefixes
        if not line.strip() or line.strip().startswith(('AFSNIT:', 'PARAGRAF:', 'PUNKT:', 'STYKKE:')):
            processed_lines.append(line)
            continue
        
        # 1. AFSNIT (største niveau)
        if re.match(r'^AFSNIT\s+[IVX]+[AB]?\.', line.strip()):
            line = f"AFSNIT: {line.strip()}"
        
        # 2. Paragraf (§)
        elif re.match(r'^§\s*\d+[A-Z]?\s*[A-Z]?\.', line.strip()):
            line = f"PARAGRAF: {line.strip()}"
        
        # 3. Numbered points (1), (2), etc.
        elif re.match(r'^\d+\)', line.strip()):
            line = f"PUNKT: {line.strip()}"
        
        # 4. Stykke (Stk.)
        elif re.match(r'^Stk\.\s*\d+\.', line.strip()):
            line = f"STYKKE: {line.strip()}"
        
        processed_lines.append(line)
    
    return '\n'.join(processed_lines)

def process_file(input_path, output_path):
    """Process a single markdown file."""
    try:
        with open(input_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Add clean structure
        processed_content = add_clean_structure(content)
        
        # Write to output file
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(processed_content)
        
        print(f"✅ Processed: {os.path.basename(input_path)}")
        return True
        
    except Exception as e:
        print(f"❌ Error processing {input_path}: {str(e)}")
        return False

def main():
    # Input and output directories
    input_dir = "./input"
    output_dir = "./input_clean_structure"
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Process all .md files in input directory
    processed = 0
    total = 0
    
    for filename in os.listdir(input_dir):
        if filename.endswith('.md'):
            total += 1
            input_path = os.path.join(input_dir, filename)
            output_filename = filename.replace('.md', '_clean_structure.md')
            output_path = os.path.join(output_dir, output_filename)
            
            if process_file(input_path, output_path):
                processed += 1
    
    print(f"\n📊 Summary:")
    print(f"   Total files: {total}")
    print(f"   Processed: {processed}")
    print(f"   Output directory: {output_dir}")

if __name__ == "__main__":
    main() 