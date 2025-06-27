#!/usr/bin/env python3
"""
Upload LBKG Documents Directly to Hetzner
Uses local chunked LBKG files to populate Hetzner with missing § 33A documents
"""

import json
import requests
import os
import uuid
from pathlib import Path

class LBKGUploaderToHetzner:
    def __init__(self):
        self.hetzner_url = "http://37.27.205.43:8080"
        self.headers = {"Content-Type": "application/json"}
        
        print("📤 LBKG UPLOADER TO HETZNER")
        print("=" * 40)
        print("🎯 Goal: Upload missing § 33A documents to Hetzner")
    
    def find_lbkg_chunk_files(self):
        """Find all LBKG chunk files"""
        chunk_files = []
        
        # Look in multiple locations
        search_paths = [
            "chunker/lbkg/output",
            "embeding-import/lbkg/input", 
            "embeding-import/lbkg/allerede uploadet"
        ]
        
        for search_path in search_paths:
            if os.path.exists(search_path):
                for file in os.listdir(search_path):
                    if file.endswith('_chunks.jsonl'):
                        full_path = os.path.join(search_path, file)
                        chunk_files.append(full_path)
                        
        return chunk_files
    
    def load_chunks_from_file(self, file_path):
        """Load chunks from a JSONL file"""
        chunks = []
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        chunk = json.loads(line)
                        chunks.append(chunk)
            
            print(f"   📁 Loaded {len(chunks)} chunks from {os.path.basename(file_path)}")
            return chunks
            
        except Exception as e:
            print(f"   ❌ Error loading {file_path}: {e}")
            return []
    
    def convert_chunk_to_weaviate_object(self, chunk):
        """Convert chunk to Weaviate object format"""
        # Generate UUID
        obj_id = str(uuid.uuid4())
        
        # Prepare properties
        properties = {}
        
        # Copy all fields that exist
        field_mapping = {
            'title': 'title',
            'content': 'content', 
            'paragraph': 'paragraph',
            'document_class': 'document_class',
            'is_current_version': 'is_current_version',
            'version_priority': 'version_priority',
            'law_version': 'law_version',
            'source_file': 'source_file',
            'chunk_id': 'chunk_id',
            'effective_from': 'effective_from',
            'effective_to': 'effective_to',
            'supersedes_versions': 'supersedes_versions',
            'version_group': 'version_group',
            'entity_mentions': 'entity_mentions',
            'legal_concepts': 'legal_concepts',
            'cross_references': 'cross_references',
            'metadata': 'metadata'
        }
        
        for chunk_field, weaviate_field in field_mapping.items():
            if chunk_field in chunk:
                value = chunk[chunk_field]
                if value is not None:
                    properties[weaviate_field] = value
        
        # Ensure text_for_embedding
        if 'text_for_embedding' not in properties:
            title = properties.get('title', '')
            content = properties.get('content', '')
            properties['text_for_embedding'] = f"{title} {content}".strip()
        
        # Ensure is_current_version is boolean
        if 'is_current_version' in properties:
            properties['is_current_version'] = bool(properties['is_current_version'])
        
        return {
            "class": "LegalDocument",
            "id": obj_id,
            "properties": properties
        }
    
    def upload_chunks_batch(self, chunks, batch_size=50):
        """Upload chunks in batches"""
        total_uploaded = 0
        total_errors = 0
        para_33a_count = 0
        
        # Convert chunks to Weaviate objects
        weaviate_objects = []
        for chunk in chunks:
            try:
                obj = self.convert_chunk_to_weaviate_object(chunk)
                weaviate_objects.append(obj)
                
                # Count § 33A
                paragraph = obj.get('properties', {}).get('paragraph', '')
                if paragraph and '33' in paragraph and 'A' in paragraph.upper():
                    para_33a_count += 1
                    
            except Exception as e:
                print(f"   ⚠️ Error converting chunk: {e}")
                total_errors += 1
        
        print(f"   📊 Converted {len(weaviate_objects)} objects (§ 33A: {para_33a_count})")
        
        # Upload in batches
        total_batches = (len(weaviate_objects) + batch_size - 1) // batch_size
        
        for batch_num in range(total_batches):
            start_idx = batch_num * batch_size
            end_idx = min(start_idx + batch_size, len(weaviate_objects))
            batch_objects = weaviate_objects[start_idx:end_idx]
            
            try:
                batch_request = {"objects": batch_objects}
                
                response = requests.post(f"{self.hetzner_url}/v1/batch/objects", 
                                       headers=self.headers, 
                                       json=batch_request, 
                                       timeout=30)
                
                if response.status_code == 200:
                    total_uploaded += len(batch_objects)
                    print(f"   Batch {batch_num + 1}/{total_batches}: ✅ {len(batch_objects)} objects")
                else:
                    total_errors += len(batch_objects)
                    print(f"   Batch {batch_num + 1}/{total_batches}: ❌ {response.status_code}")
                    print(f"   Response: {response.text[:200]}...")
                    
            except Exception as e:
                total_errors += len(batch_objects)
                print(f"   Batch {batch_num + 1}/{total_batches}: ❌ {e}")
        
        return total_uploaded, total_errors, para_33a_count
    
    def test_33a_after_upload(self):
        """Test § 33A search after upload"""
        print("\n🧪 TESTING § 33A AFTER UPLOAD")
        print("-" * 30)
        
        query = {
            "query": """
            {
              Get {
                LegalDocument(
                  bm25: {query: "§ 33A"}
                  where: {
                    path: ["is_current_version"]
                    operator: Equal
                    valueBoolean: true
                  }
                  limit: 5
                ) {
                  title
                  paragraph
                  document_class
                }
              }
            }
            """
        }
        
        try:
            response = requests.post(f"{self.hetzner_url}/v1/graphql", 
                                   headers=self.headers, 
                                   json=query, 
                                   timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                docs = data.get('data', {}).get('Get', {}).get('LegalDocument', [])
                print(f"   § 33A search results: {len(docs)}")
                
                if docs:
                    print("   Found documents:")
                    for i, doc in enumerate(docs):
                        title = doc.get('title', 'No title')[:50]
                        paragraph = doc.get('paragraph', 'No paragraph')
                        doc_class = doc.get('document_class', 'Unknown')
                        print(f"     {i+1}. [{doc_class}] §{paragraph}: {title}...")
                        
                    return len(docs)
                else:
                    print("   ❌ Still no § 33A documents found")
                    return 0
            else:
                print(f"   ❌ Search failed: {response.status_code}")
                return -1
                
        except Exception as e:
            print(f"   ❌ Search error: {e}")
            return -1
    
    def run_upload(self):
        """Run complete upload process"""
        print("🚀 STARTING LBKG UPLOAD TO HETZNER")
        print("=" * 50)
        
        # Find chunk files
        chunk_files = self.find_lbkg_chunk_files()
        
        if not chunk_files:
            print("❌ No LBKG chunk files found!")
            print("   Searched in:")
            print("   - chunker/lbkg/output")
            print("   - embeding-import/lbkg/input")
            print("   - embeding-import/lbkg/allerede uploadet")
            return False
        
        print(f"✅ Found {len(chunk_files)} LBKG chunk files:")
        for file in chunk_files:
            print(f"   - {file}")
        
        # Test connection
        try:
            response = requests.get(f"{self.hetzner_url}/v1/.well-known/ready", timeout=5)
            if response.status_code != 200:
                print(f"❌ Hetzner not ready: {response.status_code}")
                return False
            print("✅ Hetzner connection OK")
        except Exception as e:
            print(f"❌ Connection failed: {e}")
            return False
        
        # Confirm upload
        print(f"\n⚠️  READY TO UPLOAD LBKG DOCUMENTS")
        print(f"   Will upload chunks from {len(chunk_files)} files to Hetzner")
        print(f"   This will add § 33A documents to LegalDocument class")
        
        proceed = input("\n   Proceed with upload? (yes/no): ").lower().strip()
        if proceed != 'yes':
            print("   ✋ Cancelled")
            return False
        
        # Upload each file
        total_uploaded = 0
        total_errors = 0
        total_33a = 0
        
        for file_path in chunk_files:
            print(f"\n📤 UPLOADING: {os.path.basename(file_path)}")
            print("-" * 50)
            
            chunks = self.load_chunks_from_file(file_path)
            if not chunks:
                continue
                
            uploaded, errors, count_33a = self.upload_chunks_batch(chunks)
            total_uploaded += uploaded
            total_errors += errors
            total_33a += count_33a
            
            print(f"   📊 File Result: {uploaded} uploaded, {errors} errors, {count_33a} § 33A")
        
        # Final test
        search_results = self.test_33a_after_upload()
        
        # Summary
        print(f"\n🎉 UPLOAD COMPLETED!")
        print(f"   📊 Total Uploaded: {total_uploaded:,}")
        print(f"   📊 Total Errors: {total_errors:,}")
        print(f"   📊 § 33A Documents: {total_33a}")
        print(f"   🔍 § 33A Search Results: {search_results}")
        
        if search_results > 0:
            print(f"\n✅ SUCCESS! § 33A documents now available on Hetzner!")
            print(f"   JAILA should now work with: /search § 33A")
        else:
            print(f"\n⚠️ § 33A search still not working - investigate further")
        
        return search_results > 0

def main():
    """Main execution"""
    uploader = LBKGUploaderToHetzner()
    success = uploader.run_upload()
    
    if success:
        print("\n✅ LBKG UPLOAD SUCCESSFUL - JAILA READY!")
    else:
        print("\n❌ UPLOAD FAILED OR INCOMPLETE")

if __name__ == "__main__":
    main() 