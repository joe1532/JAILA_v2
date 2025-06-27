#!/usr/bin/env python3
"""
Direct DJV Upload Script
Uploads mapped DJV files to JURVDocument class
"""

import os
import sys
import json
import weaviate
import time
from typing import List, Dict

def create_jurv_schema(client):
    """Create JURVDocument schema"""
    print("🔧 Creating JURVDocument schema...")
    
    # Delete existing schema if it exists
    try:
        client.schema.delete_class("JURVDocument")
        print("♻️ Deleted existing JURVDocument schema")
    except:
        pass
    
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
    
    client.schema.create_class(class_obj)
    print("✅ JURVDocument schema created")

def upload_djv_file(client, file_path: str):
    """Upload a single DJV JSONL file"""
    print(f"\n📄 Processing: {os.path.basename(file_path)}")
    
    # Count total lines first
    with open(file_path, 'r', encoding='utf-8') as f:
        total_lines = sum(1 for _ in f)
    
    print(f"📊 Total chunks to process: {total_lines}")
    
    uploaded = 0
    errors = 0
    batch = []
    batch_size = 10
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            try:
                data = json.loads(line.strip())
                
                # Clean the data for Weaviate upload
                clean_data = {}
                for key, value in data.items():
                    if key in ['jv_references', 'dom_references', 'keywords', 'entities', 
                              'version_supersedes', 'supersedes_versions']:
                        # Skip list fields that might cause issues
                        continue
                    elif key == 'text_for_embedding':
                        # Skip embedding field
                        continue
                    elif isinstance(value, (str, int, bool)):
                        clean_data[key] = value
                    elif value is None:
                        clean_data[key] = ""
                    else:
                        clean_data[key] = str(value)
                
                # Ensure required fields
                if 'chunk_id' not in clean_data or not clean_data['chunk_id']:
                    clean_data['chunk_id'] = f"djv_{line_num}"
                
                if 'text' not in clean_data or not clean_data['text']:
                    if 'content' in clean_data:
                        clean_data['text'] = clean_data['content']
                    else:
                        clean_data['text'] = f"DJV content {line_num}"
                
                batch.append(clean_data)
                
                # Upload batch when it reaches batch_size
                if len(batch) >= batch_size:
                    success, err = upload_batch(client, batch)
                    uploaded += success
                    errors += err
                    
                    # Progress update
                    progress = (line_num / total_lines) * 100
                    print(f"  📈 Progress: {progress:.1f}% | ✅ {uploaded} | ❌ {errors}")
                    
                    batch = []
                    time.sleep(0.1)  # Rate limiting
                    
            except json.JSONDecodeError as e:
                print(f"  ⚠️ JSON error at line {line_num}: {e}")
                errors += 1
                continue
            except Exception as e:
                print(f"  ⚠️ Error at line {line_num}: {e}")
                errors += 1
                continue
    
    # Upload remaining batch
    if batch:
        success, err = upload_batch(client, batch)
        uploaded += success
        errors += err
    
    success_rate = (uploaded / (uploaded + errors) * 100) if (uploaded + errors) > 0 else 0
    print(f"  ✅ Uploaded: {uploaded}")
    print(f"  ❌ Errors: {errors}")
    print(f"  📊 Success rate: {success_rate:.1f}%")
    
    return uploaded, errors

def upload_batch(client, batch: List[Dict]) -> tuple:
    """Upload a batch of documents"""
    try:
        with client.batch as batch_client:
            for obj in batch:
                batch_client.add_data_object(
                    data_object=obj,
                    class_name="JURVDocument"
                )
        return len(batch), 0
    except Exception as e:
        print(f"    ❌ Batch upload failed: {e}")
        return 0, len(batch)

def main():
    print("🚀 DJV MAPPED FILES UPLOAD")
    print("=" * 40)
    
    # Check Weaviate connection
    try:
        client = weaviate.Client("http://localhost:8080")
        if not client.is_ready():
            print("❌ Weaviate not ready")
            return
        print("✅ Weaviate connection OK")
    except Exception as e:
        print(f"❌ Weaviate connection failed: {e}")
        return
    
    # Create schema
    create_jurv_schema(client)
    
    # Find mapped files
    mapped_dir = "embeding-import/djv/mapped"
    if not os.path.exists(mapped_dir):
        print(f"❌ Mapped directory not found: {mapped_dir}")
        return
    
    mapped_files = [f for f in os.listdir(mapped_dir) if f.endswith('_MAPPED.jsonl')]
    if not mapped_files:
        print(f"❌ No mapped files found in {mapped_dir}")
        return
    
    print(f"📁 Found {len(mapped_files)} mapped files:")
    for f in mapped_files:
        print(f"  • {f}")
    
    # Upload files
    total_uploaded = 0
    total_errors = 0
    
    for file_name in mapped_files:
        file_path = os.path.join(mapped_dir, file_name)
        uploaded, errors = upload_djv_file(client, file_path)
        total_uploaded += uploaded
        total_errors += errors
    
    print(f"\n🎉 UPLOAD COMPLETE!")
    print(f"✅ Total uploaded: {total_uploaded}")
    print(f"❌ Total errors: {total_errors}")
    
    # Verify upload
    try:
        result = client.query.aggregate("JURVDocument").with_meta_count().do()
        count = result['data']['Aggregate']['JURVDocument'][0]['meta']['count']
        print(f"📊 JURVDocument class now has {count} documents")
    except Exception as e:
        print(f"⚠️ Could not verify count: {e}")

if __name__ == "__main__":
    main() 