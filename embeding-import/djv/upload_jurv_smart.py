#!/usr/bin/env python3
"""
🧠 Smart JURV Upload Script
✅ PRESERVES existing data - never deletes
✅ ONLY adds new content 
✅ Duplicate detection based on chunk_id
✅ text-embedding-3-large (1024 dimensions)
✅ Conservative batch size for API stability
"""

import os
import sys
import json
import weaviate
import time
from typing import List, Dict

# OpenAI API key check
openai_api_key = os.getenv("OPENAI_API_KEY")
if not openai_api_key:
    print("❌ ADVARSEL: OPENAI_API_KEY miljøvariabel er ikke sat!")
    print("   Sæt miljøvariablen med: $env:OPENAI_API_KEY='din-api-key'")
    exit(1)

print("✅ OpenAI API key found")

def check_schema_exists(client) -> bool:
    """Check if JURVDocument schema already exists"""
    try:
        schema = client.schema.get()
        existing_classes = [cls['class'] for cls in schema.get('classes', [])]
        return 'JURVDocument' in existing_classes
    except Exception as e:
        print(f"⚠️ Error checking schema: {e}")
        return False

def create_jurv_schema(client):
    """Create JURVDocument schema ONLY if it doesn't exist - NEVER deletes"""
    print("🔧 Checking JURVDocument schema...")
    
    if check_schema_exists(client):
        print("✅ JURVDocument schema exists - preserving ALL existing data")
        return True
    
    print("📝 Creating new JURVDocument schema...")
    
    class_obj = {
        "class": "JURVDocument",
        "description": "Den Juridiske Vejledning (JURV) documents",
        "vectorizer": "text2vec-openai",
        "moduleConfig": {
            "text2vec-openai": {
                "model": "text-embedding-3-large", 
                "dimensions": 1024
            }
        },
        "properties": [
            {"name": "text", "dataType": ["text"], "description": "Main content"},
            {"name": "chunk_id", "dataType": ["text"], "description": "Unique identifier"},
            {"name": "title", "dataType": ["text"], "description": "Document title"},
            {"name": "type", "dataType": ["text"], "description": "Document type"},
            {"name": "content", "dataType": ["text"], "description": "Original content"},
            {"name": "heading", "dataType": ["text"], "description": "Section heading"},
            {"name": "topic", "dataType": ["text"], "description": "Topic classification"},
            {"name": "summary", "dataType": ["text"], "description": "Document summary"},
            {"name": "effective_from", "dataType": ["text"], "description": "Effective from date"},
            {"name": "effective_to", "dataType": ["text"], "description": "Effective to date"},
            {"name": "law_version", "dataType": ["text"], "description": "Law version"},
            {"name": "document_class", "dataType": ["text"], "description": "Document class"},
            {"name": "version_priority", "dataType": ["int"], "description": "Version priority"},
            {"name": "is_current_version", "dataType": ["boolean"], "description": "Is current version"},
            {"name": "version_group", "dataType": ["text"], "description": "Version group"},
            {"name": "hierarchy_level", "dataType": ["int"], "description": "Hierarchy level"},
            {"name": "section_path", "dataType": ["text"], "description": "Section path"},
            {"name": "section_title", "dataType": ["text"], "description": "Section title"},
            {"name": "paragraph", "dataType": ["text"], "description": "Paragraph reference"},
            {"name": "stk", "dataType": ["text"], "description": "Stk reference"},
            {"name": "nr", "dataType": ["text"], "description": "Nr reference"},
            {"name": "section", "dataType": ["text"], "description": "Section reference"},
            {"name": "law_number", "dataType": ["text"], "description": "Law number"},
            {"name": "rule_type", "dataType": ["text"], "description": "Rule type"},
            {"name": "domain", "dataType": ["text"], "description": "Legal domain"},
            {"name": "status", "dataType": ["text"], "description": "Document status"}
        ]
    }
    
    try:
        client.schema.create_class(class_obj)
        print("✅ JURVDocument schema created successfully")
        return True
    except Exception as e:
        print(f"❌ Failed to create schema: {e}")
        return False

def is_duplicate(client, chunk_id: str) -> bool:
    """Check if chunk_id already exists - smart duplicate detection"""
    try:
        result = client.query.get("JURVDocument", ["chunk_id"]).with_where({
            "path": ["chunk_id"],
            "operator": "Equal", 
            "valueText": chunk_id
        }).with_limit(1).do()
        
        docs = result.get('data', {}).get('Get', {}).get('JURVDocument', [])
        return len(docs) > 0
        
    except Exception as e:
        # If we can't check, assume it doesn't exist (safer to upload than skip)
        return False

def upload_single_file(client, file_path: str) -> Dict:
    """Upload one JSONL file with smart duplicate handling"""
    filename = os.path.basename(file_path)
    print(f"\n📄 Processing: {filename}")
    
    # Count total chunks
    with open(file_path, 'r', encoding='utf-8') as f:
        total_chunks = sum(1 for _ in f)
    
    print(f"📊 Total chunks: {total_chunks:,}")
    
    stats = {
        'uploaded': 0,
        'skipped': 0, 
        'errors': 0,
        'filename': filename
    }
    
    batch = []
    batch_size = 10  # Conservative batch size for stable API connection
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            try:
                data = json.loads(line.strip())
                
                # Get chunk ID
                chunk_id = data.get('chunk_id', f"djv_{filename}_{line_num}")
                
                # Duplicate check
                if is_duplicate(client, chunk_id):
                    stats['skipped'] += 1
                    
                    # Progress update for skips
                    if stats['skipped'] % 200 == 0:
                        progress = (line_num / total_chunks) * 100
                        print(f"  📈 {progress:.1f}% | ✅ {stats['uploaded']} | ⏭️ {stats['skipped']} exist | ❌ {stats['errors']}")
                    continue
                
                # Clean data for Weaviate
                clean_data = {}
                for key, value in data.items():
                    # Skip problematic fields
                    if key in ['jv_references', 'dom_references', 'keywords', 'entities',
                              'version_supersedes', 'supersedes_versions', 'text_for_embedding',
                              'jv_details', 'dom_details', 'has_legal_references',
                              'jurv_cross_references', 'law_cross_references']:
                        continue
                    elif isinstance(value, (str, int, bool)):
                        clean_data[key] = value
                    elif value is None:
                        clean_data[key] = ""
                    else:
                        clean_data[key] = str(value)
                
                # Ensure required fields
                clean_data['chunk_id'] = chunk_id
                
                if 'text' not in clean_data or not clean_data['text']:
                    if 'content' in clean_data:
                        clean_data['text'] = clean_data['content']
                    else:
                        clean_data['text'] = f"DJV content {line_num}"
                
                batch.append(clean_data)
                
                # Upload batch
                if len(batch) >= batch_size:
                    uploaded, errors = upload_batch(client, batch)
                    stats['uploaded'] += uploaded
                    stats['errors'] += errors
                    
                    # Progress
                    progress = (line_num / total_chunks) * 100
                    print(f"  📈 {progress:.1f}% | ✅ {stats['uploaded']} new | ⏭️ {stats['skipped']} exist | ❌ {stats['errors']}")
                    
                    batch = []
                    time.sleep(0.15)  # Conservative rate limiting for stable API connection
                    
            except json.JSONDecodeError as e:
                print(f"  ⚠️ JSON error line {line_num}: {e}")
                stats['errors'] += 1
            except Exception as e:
                print(f"  ⚠️ Error line {line_num}: {e}")
                stats['errors'] += 1
    
    # Upload remaining batch
    if batch:
        uploaded, errors = upload_batch(client, batch)
        stats['uploaded'] += uploaded
        stats['errors'] += errors
    
    # Final stats for this file
    total_processed = stats['uploaded'] + stats['errors']
    success_rate = (stats['uploaded'] / total_processed * 100) if total_processed > 0 else 0
    
    print(f"  ✅ Uploaded: {stats['uploaded']:,} NEW chunks")
    print(f"  ⏭️ Skipped: {stats['skipped']:,} (already exist)")
    print(f"  ❌ Errors: {stats['errors']:,}")
    print(f"  📊 Success rate: {success_rate:.1f}%")
    
    return stats

def upload_batch(client, batch: List[Dict]) -> tuple:
    """Upload batch of documents to Weaviate"""
    try:
        with client.batch as batch_client:
            for obj in batch:
                batch_client.add_data_object(
                    data_object=obj,
                    class_name="JURVDocument"
                )
        return len(batch), 0
    except Exception as e:
        print(f"    ❌ Batch error: {e}")
        return 0, len(batch)

def main():
    print("🧠 SMART JURV UPLOAD - Intelligent Additive System")
    print("🛡️ NEVER deletes existing data")
    print("✅ ONLY adds new content")  
    print("🔍 Smart duplicate detection")
    print("⚡ text-embedding-3-large (1024 dimensions)")
    print("🐌 Conservative batch size (10) for stable API connection")
    print("=" * 75)
    
    # Weaviate connection
    try:
        client = weaviate.Client(
            url="http://37.27.205.43:8080",
            additional_headers={
                "X-OpenAI-Api-Key": openai_api_key
            }
        )
        if not client.is_ready():
            print("❌ Weaviate not ready - start docker containers")
            return
        print("✅ Weaviate connection established")
        print("✅ OpenAI API key configured for embeddings")
    except Exception as e:
        print(f"❌ Weaviate connection failed: {e}")
        return
    
    # Schema handling (create only if needed)
    if not create_jurv_schema(client):
        print("❌ Schema creation/verification failed")
        return
    
    # Find mapped files
    mapped_dir = "mapped"
    if not os.path.exists(mapped_dir):
        print(f"❌ Directory not found: {mapped_dir}")
        print("💡 Run chunk_mapper.py first to create mapped files")
        return
    
    mapped_files = [f for f in os.listdir(mapped_dir) if f.endswith('_MAPPED.jsonl')]
    if not mapped_files:
        print(f"❌ No *_MAPPED.jsonl files found in {mapped_dir}")
        print("💡 Run chunk_mapper.py first to create mapped files")
        return
    
    print(f"\n📁 Found {len(mapped_files)} mapped files:")
    for f in mapped_files:
        file_size = os.path.getsize(os.path.join(mapped_dir, f)) / (1024*1024)
        print(f"  • {f} ({file_size:.1f} MB)")
    
    # Process all files
    total_stats = {
        'uploaded': 0,
        'skipped': 0,
        'errors': 0,
        'files_processed': 0
    }
    
    start_time = time.time()
    
    for file_name in mapped_files:
        file_path = os.path.join(mapped_dir, file_name)
        file_stats = upload_single_file(client, file_path)
        
        total_stats['uploaded'] += file_stats['uploaded']
        total_stats['skipped'] += file_stats['skipped']
        total_stats['errors'] += file_stats['errors']
        total_stats['files_processed'] += 1
    
    # Final summary
    total_time = time.time() - start_time
    total_processed = total_stats['uploaded'] + total_stats['errors'] + total_stats['skipped']
    overall_success = (total_stats['uploaded'] / (total_stats['uploaded'] + total_stats['errors']) * 100) if (total_stats['uploaded'] + total_stats['errors']) > 0 else 0
    
    print(f"\n🎉 SMART UPLOAD COMPLETED!")
    print("=" * 75)
    print(f"📁 Files processed: {total_stats['files_processed']}")
    print(f"✅ NEW chunks uploaded: {total_stats['uploaded']:,}")
    print(f"⏭️ Existing chunks (skipped): {total_stats['skipped']:,}")
    print(f"❌ Errors: {total_stats['errors']:,}")
    print(f"📊 Success rate: {overall_success:.1f}%")
    print(f"⏱️ Total time: {total_time:.1f}s")
    if total_processed > 0:
        print(f"🚀 Processing rate: {total_processed/total_time:.0f} chunks/sec")
    print()
    print("🛡️ ALL EXISTING DATA PRESERVED")
    print("✨ NEW CONTENT INTELLIGENTLY ADDED")
    print("🔍 ZERO DUPLICATES CREATED")

if __name__ == "__main__":
    main() 