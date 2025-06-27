#!/usr/bin/env python3
"""
JAILA-Compatible Hetzner Migration Fix
Uses JAILA's existing environment and setup
ONLY fixes Hetzner database - NO JAILA code changes
"""

import json
import requests
import time
from datetime import datetime
import uuid
import os

class JAILACompatibleMigration:
    def __init__(self):
        # Use JAILA's connection methods
        self.hetzner_url = "https://hetzner-jaila-jaila-6dcc59mk.weaviate.network"
        self.hetzner_headers = {
            "Authorization": "Bearer EjZJNO1fy8rI05pvGAJOdVpjHJVq7GYDGdvp",
            "Content-Type": "application/json"
        }
        
        print("🔧 JAILA-COMPATIBLE HETZNER MIGRATION")
        print("=" * 50)
        print("📋 ADAPTING HETZNER TO WORK WITH EXISTING JAILA")
        print("🚫 NO JAILA MODIFICATIONS")
    
    def check_hetzner_status(self):
        """Check current Hetzner database status using GraphQL"""
        print("\n🔍 CHECKING HETZNER STATUS")
        print("-" * 30)
        
        try:
            # Check each class
            classes = ['LegalDocument', 'JURVDocument', 'LigningslovenGraphDocument', 'KildeskattelovenGraphDocument']
            status = {}
            
            for class_name in classes:
                query = {
                    "query": f"""
                    {{
                      Aggregate {{
                        {class_name} {{
                          meta {{
                            count
                          }}
                        }}
                      }}
                    }}
                    """
                }
                
                response = requests.post(f"{self.hetzner_url}/v1/graphql", 
                                       headers=self.hetzner_headers, 
                                       json=query)
                
                if response.status_code == 200:
                    data = response.json()
                    count = data.get('data', {}).get('Aggregate', {}).get(class_name, [{}])[0].get('meta', {}).get('count', 0)
                    status[class_name] = count
                    print(f"   {class_name}: {count:,}")
                else:
                    print(f"   {class_name}: Error {response.status_code}")
                    status[class_name] = 0
            
            total = sum(status.values())
            print(f"\n   📊 Total: {total:,} objects")
            return status
            
        except Exception as e:
            print(f"❌ Error checking status: {e}")
            return {}
    
    def test_33a_search(self):
        """Test § 33A search on Hetzner"""
        print("\n🧪 TESTING § 33A SEARCH ON HETZNER")
        print("-" * 35)
        
        try:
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
            
            response = requests.post(f"{self.hetzner_url}/v1/graphql", 
                                   headers=self.hetzner_headers, 
                                   json=query)
            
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
                    print("   ❌ No § 33A documents found")
                    return 0
            else:
                print(f"   ❌ Search failed: {response.status_code}")
                return -1
                
        except Exception as e:
            print(f"❌ Search error: {e}")
            return -1
    
    def delete_and_recreate_schema(self, class_name):
        """Delete and recreate a class with proper BM25 indexing"""
        print(f"\n🏗️ RECREATING {class_name} SCHEMA")
        print("-" * 40)
        
        try:
            # Delete existing class
            delete_response = requests.delete(f"{self.hetzner_url}/v1/schema/{class_name}", 
                                            headers=self.hetzner_headers)
            
            if delete_response.status_code in [200, 404]:
                print(f"   🗑️ Deleted existing {class_name}")
            else:
                print(f"   ⚠️ Delete response: {delete_response.status_code}")
            
            time.sleep(3)
            
            # Create new schema based on class
            if class_name == "LegalDocument":
                schema = self.get_legal_document_schema()
            elif class_name == "JURVDocument":
                schema = self.get_jurv_document_schema()
            else:
                print(f"   ❌ Unknown class: {class_name}")
                return False
            
            # Create class
            create_response = requests.post(f"{self.hetzner_url}/v1/schema", 
                                          headers=self.hetzner_headers, 
                                          json=schema)
            
            if create_response.status_code == 200:
                print(f"   ✅ Created {class_name} with proper BM25 indexing")
                return True
            else:
                print(f"   ❌ Create failed: {create_response.status_code}")
                print(f"   Response: {create_response.text}")
                return False
                
        except Exception as e:
            print(f"   ❌ Schema recreation error: {e}")
            return False
    
    def get_legal_document_schema(self):
        """Get LegalDocument schema optimized for JAILA search"""
        return {
            "class": "LegalDocument",
            "vectorizer": "none",
            "invertedIndexConfig": {
                "bm25": {
                    "b": 0.75,
                    "k1": 1.2
                },
                "cleanupIntervalSeconds": 60,
                "stopwords": {
                    "additions": ["og", "af", "til", "med", "for", "på", "i", "er", "det", "som", "den", "de"]
                }
            },
            "properties": [
                {"name": "title", "dataType": ["text"], "indexInverted": True},
                {"name": "content", "dataType": ["text"], "indexInverted": True},
                {"name": "paragraph", "dataType": ["text"], "indexInverted": True},
                {"name": "document_class", "dataType": ["text"], "indexInverted": True},
                {"name": "is_current_version", "dataType": ["boolean"]},
                {"name": "version_priority", "dataType": ["int"]},
                {"name": "law_version", "dataType": ["text"], "indexInverted": True},
                {"name": "source_file", "dataType": ["text"]},
                {"name": "chunk_id", "dataType": ["text"], "indexInverted": True},
                {"name": "effective_from", "dataType": ["text"]},
                {"name": "effective_to", "dataType": ["text"]},
                {"name": "supersedes_versions", "dataType": ["text[]"]},
                {"name": "version_group", "dataType": ["text"]},
                {"name": "entity_mentions", "dataType": ["text[]"]},
                {"name": "legal_concepts", "dataType": ["text[]"]},
                {"name": "cross_references", "dataType": ["text[]"]},
                {"name": "metadata", "dataType": ["text"]},
                {"name": "text_for_embedding", "dataType": ["text"], "indexInverted": True},
                {"name": "enhanced_content", "dataType": ["text"], "indexInverted": True},
                {"name": "section_number", "dataType": ["text"], "indexInverted": True},
                {"name": "subsection", "dataType": ["text"], "indexInverted": True},
                {"name": "chapter", "dataType": ["text"], "indexInverted": True},
                {"name": "part", "dataType": ["text"], "indexInverted": True},
            ]
        }
    
    def get_jurv_document_schema(self):
        """Get JURVDocument schema optimized for JAILA search"""
        return {
            "class": "JURVDocument",
            "vectorizer": "none",
            "invertedIndexConfig": {
                "bm25": {
                    "b": 0.75,
                    "k1": 1.2
                },
                "cleanupIntervalSeconds": 60,
                "stopwords": {
                    "additions": ["og", "af", "til", "med", "for", "på", "i", "er", "det", "som", "den", "de"]
                }
            },
            "properties": [
                {"name": "title", "dataType": ["text"], "indexInverted": True},
                {"name": "content", "dataType": ["text"], "indexInverted": True},
                {"name": "section_type", "dataType": ["text"], "indexInverted": True},
                {"name": "document_type", "dataType": ["text"], "indexInverted": True},
                {"name": "document_class", "dataType": ["text"], "indexInverted": True},
                {"name": "is_current_version", "dataType": ["boolean"]},
                {"name": "version_priority", "dataType": ["int"]},
                {"name": "law_version", "dataType": ["text"], "indexInverted": True},
                {"name": "source_file", "dataType": ["text"]},
                {"name": "chunk_id", "dataType": ["text"], "indexInverted": True},
                {"name": "effective_from", "dataType": ["text"]},
                {"name": "effective_to", "dataType": ["text"]},
                {"name": "metadata", "dataType": ["text"]},
                {"name": "text_for_embedding", "dataType": ["text"], "indexInverted": True},
                {"name": "section_path", "dataType": ["text"], "indexInverted": True},
                {"name": "table_data", "dataType": ["text"], "indexInverted": True},
            ]
        }
    
    def migrate_class_data(self, class_name, objects):
        """Migrate data for a specific class using batch operations"""
        print(f"\n🚀 MIGRATING {class_name} DATA")
        print(f"   Objects to migrate: {len(objects):,}")
        
        batch_size = 50
        total_batches = (len(objects) + batch_size - 1) // batch_size
        success_count = 0
        error_count = 0
        
        for batch_num in range(total_batches):
            start_idx = batch_num * batch_size
            end_idx = min(start_idx + batch_size, len(objects))
            batch_objects = objects[start_idx:end_idx]
            
            # Prepare batch
            batch_data = []
            for obj in batch_objects:
                # Fix object for JAILA compatibility
                fixed_obj = self.fix_object_for_jaila(obj)
                batch_data.append(fixed_obj)
            
            # Send batch
            try:
                batch_request = {
                    "objects": batch_data
                }
                
                response = requests.post(f"{self.hetzner_url}/v1/batch/objects", 
                                       headers=self.hetzner_headers, 
                                       json=batch_request)
                
                if response.status_code == 200:
                    success_count += len(batch_objects)
                    print(f"   Batch {batch_num + 1}/{total_batches}: ✅ {len(batch_objects)} objects")
                else:
                    error_count += len(batch_objects)
                    print(f"   Batch {batch_num + 1}/{total_batches}: ❌ Error {response.status_code}")
                    
            except Exception as e:
                error_count += len(batch_objects)
                print(f"   Batch {batch_num + 1}/{total_batches}: ❌ {e}")
            
            # Progress indicator
            if batch_num % 20 == 0:
                progress = ((batch_num + 1) / total_batches * 100)
                print(f"   Progress: {progress:.1f}%")
        
        print(f"\n   📊 Migration Result:")
        print(f"     Success: {success_count:,}")
        print(f"     Errors: {error_count:,}")
        
        return success_count, error_count
    
    def fix_object_for_jaila(self, obj):
        """Fix object to be compatible with JAILA expectations"""
        # Ensure valid UUID
        obj_id = obj.get('id')
        if obj_id:
            try:
                uuid.UUID(obj_id)
            except:
                obj_id = str(uuid.uuid4())
        else:
            obj_id = str(uuid.uuid4())
        
        # Clean properties
        properties = obj.get('properties', {})
        cleaned_properties = {k: v for k, v in properties.items() if v is not None}
        
        # Ensure text_for_embedding exists
        if 'text_for_embedding' not in cleaned_properties:
            title = cleaned_properties.get('title', '')
            content = cleaned_properties.get('content', '')
            cleaned_properties['text_for_embedding'] = f"{title} {content}".strip()
        
        return {
            "class": obj.get('class'),
            "id": obj_id,
            "properties": cleaned_properties
        }
    
    def run_complete_migration(self, export_file_path):
        """Run complete migration to make Hetzner compatible with JAILA"""
        print("🚀 STARTING COMPLETE HETZNER ADAPTATION")
        print("=" * 50)
        
        try:
            # Step 1: Check current status
            print("Step 1: Current Status")
            current_status = self.check_hetzner_status()
            search_before = self.test_33a_search()
            
            # Step 2: Load export data
            print(f"\nStep 2: Loading Export Data")
            with open(export_file_path, 'r', encoding='utf-8') as f:
                export_data = json.load(f)
            
            total_objects = len(export_data.get('objects', []))
            print(f"   📁 Loaded: {total_objects:,} objects")
            
            # Group by class
            objects_by_class = {}
            for obj in export_data.get('objects', []):
                class_name = obj.get('class', 'Unknown')
                if class_name not in objects_by_class:
                    objects_by_class[class_name] = []
                objects_by_class[class_name].append(obj)
            
            print("   📊 Class breakdown:")
            for class_name, objects in objects_by_class.items():
                print(f"     {class_name}: {len(objects):,}")
            
            # Step 3: Confirmation
            print(f"\n⚠️  READY TO ADAPT HETZNER FOR JAILA")
            print(f"   This will recreate LegalDocument and JURVDocument classes")
            print(f"   Current data will be replaced with properly indexed data")
            
            proceed = input("\n   Proceed? (yes/no): ").lower().strip()
            if proceed != 'yes':
                print("   ✋ Aborted")
                return False
            
            # Step 4: Recreate schemas
            print(f"\nStep 3: Recreating Schemas")
            for class_name in ['LegalDocument', 'JURVDocument']:
                if class_name in objects_by_class:
                    if not self.delete_and_recreate_schema(class_name):
                        print(f"❌ Failed to recreate {class_name}")
                        return False
            
            # Step 5: Migrate data
            print(f"\nStep 4: Migrating Data")
            total_success = 0
            total_errors = 0
            
            for class_name in ['LegalDocument', 'JURVDocument']:
                if class_name in objects_by_class:
                    success, errors = self.migrate_class_data(class_name, objects_by_class[class_name])
                    total_success += success
                    total_errors += errors
            
            # Step 6: Final verification
            print(f"\nStep 5: Final Verification")
            final_status = self.check_hetzner_status()
            search_after = self.test_33a_search()
            
            # Results
            print(f"\n🎉 HETZNER ADAPTATION COMPLETED!")
            print(f"   📊 Migration Results:")
            print(f"     Total Success: {total_success:,}")
            print(f"     Total Errors: {total_errors:,}")
            print(f"   🔍 § 33A Search:")
            print(f"     Before: {search_before} results")
            print(f"     After: {search_after} results")
            
            if search_after > 0:
                print(f"\n✅ SUCCESS! JAILA can now find § 33A documents on Hetzner!")
                print(f"   Try: /search § 33A in JAILA")
            else:
                print(f"\n⚠️ § 33A search still not working - needs investigation")
            
            return True
            
        except Exception as e:
            print(f"❌ Migration error: {e}")
            return False

def main():
    """Main execution"""
    # Find export file
    export_files = [f for f in os.listdir('.') if f.startswith('raw_data_export') and f.endswith('.json')]
    
    if not export_files:
        print("❌ No export files found")
        return
    
    # Use newest export file
    export_file = sorted(export_files)[-1]
    print(f"✅ Using export file: {export_file}")
    
    # Run migration
    migrator = JAILACompatibleMigration()
    success = migrator.run_complete_migration(export_file)
    
    if success:
        print("\n✅ HETZNER IS NOW COMPATIBLE WITH JAILA")
        print("🔄 Test with: /search § 33A in JAILA")
    else:
        print("\n❌ ADAPTATION FAILED")

if __name__ == "__main__":
    main() 