#!/usr/bin/env python3
"""
JURV Chunk Mapper - Converts chunk format to match database schema
"""

import json
import re
from pathlib import Path

def map_chunk_to_schema(chunk):
    """Map chunk format to database schema format"""
    
    # Start with chunk data
    mapped_chunk = chunk.copy()
    
    # CRITICAL FIELD MAPPINGS
    
    # 1. content → text (primary content field)
    if 'content' in chunk:
        mapped_chunk['text'] = chunk['content']
        # Keep content for backward compatibility, but text is primary
    
    # 2. text_for_embedding stays as is (used for embeddings)
    
    # 3. Extract paragraph, stk, nr, section from content if possible
    content_text = chunk.get('content', '')
    
    # Try to extract paragraph reference from content
    para_match = re.search(r'§\s*(\d+[A-Z]*)', content_text)
    if para_match:
        mapped_chunk['paragraph'] = para_match.group(1)
    else:
        mapped_chunk['paragraph'] = ''
    
    # Try to extract stk (stykke)
    stk_match = re.search(r'stk\.\s*(\d+)', content_text, re.IGNORECASE)
    if stk_match:
        mapped_chunk['stk'] = stk_match.group(1)
    else:
        mapped_chunk['stk'] = ''
    
    # Try to extract nr (nummer)
    nr_match = re.search(r'nr\.\s*(\d+)', content_text, re.IGNORECASE)
    if nr_match:
        mapped_chunk['nr'] = nr_match.group(1)
    else:
        mapped_chunk['nr'] = ''
    
    # Extract section from section_path or heading
    section_path = chunk.get('section_path', '')
    section_title = chunk.get('section_title', '')
    heading = chunk.get('heading', '')
    
    # Use the most specific section identifier available
    if section_path:
        mapped_chunk['section'] = section_path
    elif section_title:
        mapped_chunk['section'] = section_title
    elif heading:
        mapped_chunk['section'] = heading
    else:
        mapped_chunk['section'] = ''
    
    # 4. Map other required fields with defaults
    mapped_chunk['law_number'] = mapped_chunk.get('law_number', '2025-1')
    mapped_chunk['rule_type_confidence'] = mapped_chunk.get('rule_type_confidence', 95)
    mapped_chunk['rule_type_explanation'] = mapped_chunk.get('rule_type_explanation', 'Automatisk klassificeret som juridisk vejledning')
    
    # 5. Version and temporal fields
    mapped_chunk['version_supersedes'] = mapped_chunk.get('supersedes_versions', [])
    mapped_chunk['temporal_metadata'] = f"JURV 2025-1 gyldig fra {chunk.get('effective_from', '2025-01-31')} til {chunk.get('effective_to', '2025-07-31')}"
    
    # 6. Technical fields
    mapped_chunk['llm_model_used'] = mapped_chunk.get('llm_model_used', 'text-embedding-3-large')
    mapped_chunk['tier_type'] = mapped_chunk.get('tier_type', 'complete')
    mapped_chunk['domain'] = mapped_chunk.get('domain', 'tax_law')
    mapped_chunk['sync_timestamp'] = mapped_chunk.get('sync_timestamp', '2025-06-18T21:53:00Z')
    
    # 7. Status field
    mapped_chunk['status'] = mapped_chunk.get('status', 'active')
    
    # Remove fields that don't exist in database schema (but keep for debugging)
    # We'll let the upload script handle field filtering
    
    return mapped_chunk

def convert_chunks_file(input_file, output_file):
    """Convert a complete chunks file to database schema format"""
    
    print(f"🔄 Converting: {input_file} → {output_file}")
    
    converted_count = 0
    error_count = 0
    
    try:
        with open(input_file, 'r', encoding='utf-8') as infile, \
             open(output_file, 'w', encoding='utf-8') as outfile:
            
            for line_num, line in enumerate(infile, 1):
                try:
                    # Parse original chunk
                    chunk = json.loads(line.strip())
                    
                    # Map to schema format
                    mapped_chunk = map_chunk_to_schema(chunk)
                    
                    # Write mapped chunk
                    outfile.write(json.dumps(mapped_chunk, ensure_ascii=False) + '\n')
                    converted_count += 1
                    
                    if line_num % 1000 == 0:
                        print(f"  Processed {line_num:,} chunks...")
                        
                except Exception as e:
                    print(f"❌ Error processing line {line_num}: {e}")
                    error_count += 1
                    
    except Exception as e:
        print(f"❌ File processing error: {e}")
        return False
    
    print(f"✅ Conversion completed:")
    print(f"  Converted: {converted_count:,} chunks")
    print(f"  Errors: {error_count:,}")
    
    return error_count == 0

def test_mapped_chunk(mapped_file):
    """Test a sample mapped chunk against schema"""
    
    print(f"\n🔍 Testing mapped chunk: {mapped_file}")
    
    try:
        with open(mapped_file, 'r', encoding='utf-8') as f:
            first_line = f.readline()
            chunk = json.loads(first_line.strip())
        
        # Check key fields
        key_fields = ['chunk_id', 'text', 'paragraph', 'stk', 'nr', 'section', 'document_class']
        
        print("📊 Mapped chunk sample:")
        for field in key_fields:
            value = chunk.get(field, 'MISSING')
            if isinstance(value, str) and len(value) > 50:
                value = value[:50] + "..."
            print(f"  {field}: {value}")
        
        # Count total fields
        print(f"\n📊 Total fields: {len(chunk)}")
        
        return True
        
    except Exception as e:
        print(f"❌ Test error: {e}")
        return False

def main():
    """Convert JURV chunks to database schema format"""
    
    print("🔄 JURV CHUNK SCHEMA MAPPER")
    print("=" * 40)
    
    # Find ALL .jsonl files in input directory
    input_dir = Path("input")
    if not input_dir.exists():
        print(f"❌ Input directory not found: {input_dir}")
        return False
    
    # Get all JSONL files
    input_files = list(input_dir.glob("*.jsonl"))
    
    if not input_files:
        print(f"❌ No .jsonl files found in {input_dir}")
        return False
    
    print(f"📁 Found {len(input_files)} JSONL files in input directory:")
    for f in input_files:
        print(f"  • {f.name}")
    print()
    
    # Create mapped directory
    mapped_dir = Path("mapped")
    mapped_dir.mkdir(exist_ok=True)
    
    all_success = True
    
    for input_file in input_files:
        # Generate output filename
        output_file = mapped_dir / f"{input_file.stem}_MAPPED.jsonl"
        
        # Skip if already mapped
        if output_file.exists():
            print(f"⏭️  Skipping {input_file.name} (already mapped)")
            continue
        
        # Convert file
        success = convert_chunks_file(str(input_file), str(output_file))
        if success:
            # Test converted file
            test_mapped_chunk(output_file)
        else:
            all_success = False
    
    if all_success:
        print(f"\n✅ ALL CONVERSIONS SUCCESSFUL!")
        print(f"📁 Mapped files ready in: {mapped_dir}")
        print(f"🚀 Next step: python upload_jurv.py --input-dir mapped")
    else:
        print(f"\n❌ SOME CONVERSIONS FAILED!")
    
    return all_success

if __name__ == "__main__":
    main() 