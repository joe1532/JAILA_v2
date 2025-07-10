#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re

def add_markdown_markers(content):
    """
    Tilføjer markdown-markører til dansk juridisk tekst.
    Bruger * i stedet for # for at undgå blå overskrift-formatering.
    """
    
    # Split content into lines
    lines = content.split('\n')
    processed_lines = []
    
    for line in lines:
        original_line = line
        
        # Skip empty lines and lines that already have formatting
        if not line.strip() or line.strip().startswith('*'):
            processed_lines.append(line)
            continue
        
        # 1. AFSNIT (største niveau) - brug **
        if re.match(r'^AFSNIT\s+[IVX]+[AB]?\.', line.strip()):
            line = f"**{line.strip()}**"
        
        # 2. Paragraf (§) - brug **
        elif re.match(r'^§\s*\d+[A-Z]?\s*[A-Z]?\.', line.strip()):
            line = f"**{line.strip()}**"
        
        # 3. Numbered points (1), (2), etc. - brug *
        elif re.match(r'^\d+\)', line.strip()):
            line = f"*{line.strip()}*"
        
        # 4. Stykke (Stk.) - brug ***
        elif re.match(r'^Stk\.\s*\d+\.', line.strip()):
            line = f"***{line.strip()}***"
        
        processed_lines.append(line)
    
    return '\n'.join(processed_lines)

def process_file(input_path, output_path):
    """Process a single markdown file."""
    try:
        with open(input_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Add markdown markers
        processed_content = add_markdown_markers(content)
        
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
    output_dir = "./input_with_star_formatting"
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Process all .md files in input directory
    processed = 0
    total = 0
    
    for filename in os.listdir(input_dir):
        if filename.endswith('.md'):
            total += 1
            input_path = os.path.join(input_dir, filename)
            output_filename = filename.replace('.md', '_with_star_formatting.md')
            output_path = os.path.join(output_dir, output_filename)
            
            if process_file(input_path, output_path):
                processed += 1
    
    print(f"\n📊 Summary:")
    print(f"   Total files: {total}")
    print(f"   Processed: {processed}")
    print(f"   Output directory: {output_dir}")

if __name__ == "__main__":
    main() 