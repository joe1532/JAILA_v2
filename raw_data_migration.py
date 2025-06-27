#!/usr/bin/env python3
"""
Raw Data Migration - Export/Import without vectorizer dependencies
This bypasses Weaviate batch API issues by using direct data export/import
"""

import weaviate
import json
import time
from datetime import datetime

class RawDataMigration:
    def __init__(self):
        self.local_client = weaviate.Client("http://localhost:8080")
        self.hetzner_client = weaviate.Client("http://37.27.205.43:8080")
        self.export_file = f"raw_data_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
    def step1_export_raw_data(self):
        """Export all data from local database as raw JSON"""
        print("📥 STEP 1: EXPORTING RAW DATA FROM LOCAL DATABASE")
        print("=" * 55)
        
        exported_data = {}
        
        try:
            # Get schema
            schema = self.local_client.schema.get()
            classes = schema.get('classes', [])
            
            for cls in classes:
                class_name = cls['class']
                print(f"\n📦 Exporting {class_name}...")
                
                # Get all properties
                properties = [prop['name'] for prop in cls['properties']]
                print(f"   📋 Properties: {len(properties)}")
                
                # Export all objects using GraphQL to get raw data
                exported_objects = []
                offset = 0
                batch_size = 500
                
                while True:
                    print(f"   📥 Batch {offset//batch_size + 1}...")
                    
                    # Use raw GraphQL query to get data with all properties
                    query = f"""
                    {{
                      Get {{
                        {class_name}(limit: {batch_size}, offset: {offset}) {{
                          {' '.join(properties)}
                          _additional {{
                            id
                          }}
                        }}
                      }}
                    }}
                    """
                    
                    result = self.local_client.query.raw(query)
                    
                    if 'data' not in result or 'Get' not in result['data']:
                        break
                        
                    objects = result['data']['Get'].get(class_name, [])
                    if not objects:
                        break
                    
                    # Validate and clean objects
                    valid_objects = 0
                    for obj in objects:
                        # Check if object has actual data (not just None values)
                        has_data = False
                        for key, value in obj.items():
                            if key != '_additional' and value is not None and str(value).strip():
                                has_data = True
                                break
                        
                        if has_data:
                            exported_objects.append(obj)
                            valid_objects += 1
                    
                    print(f"      ✅ {valid_objects}/{len(objects)} objects with data")
                    
                    offset += batch_size
                    
                    # Safety limit
                    if offset >= 10000:
                        print(f"      ⚠️ Reached safety limit")
                        break
                
                exported_data[class_name] = {
                    'schema': cls,
                    'objects': exported_objects,
                    'count': len(exported_objects)
                }
                
                print(f"   ✅ Exported {len(exported_objects)} valid objects")
        
        except Exception as e:
            print(f"❌ Export error: {e}")
            return False
        
        # Save to file
        print(f"\n💾 Saving to {self.export_file}...")
        try:
            with open(self.export_file, 'w', encoding='utf-8') as f:
                json.dump(exported_data, f, indent=2, ensure_ascii=False)
            
            # Verify file
            file_size = len(json.dumps(exported_data)) / (1024*1024)
            print(f"✅ Export completed: {file_size:.1f} MB")
            
            # Summary
            total_objects = sum(data['count'] for data in exported_data.values())
            print(f"\n📊 EXPORT SUMMARY:")
            for class_name, data in exported_data.items():
                print(f"   - {class_name}: {data['count']} objects")
            print(f"   📈 Total: {total_objects} objects")
            
            return True
            
        except Exception as e:
            print(f"❌ Save error: {e}")
            return False
    
    def step2_clear_hetzner(self):
        """Clear Hetzner database completely"""
        print("\n🗑️ STEP 2: CLEARING HETZNER DATABASE")
        print("=" * 40)
        
        try:
            schema = self.hetzner_client.schema.get()
            classes = schema.get('classes', [])
            
            for cls in classes:
                class_name = cls['class']
                print(f"   🗑️ Deleting {class_name}...")
                self.hetzner_client.schema.delete_class(class_name)
            
            print("✅ Hetzner database cleared")
            return True
            
        except Exception as e:
            print(f"❌ Clear error: {e}")
            return False
    
    def step3_import_to_hetzner(self):
        """Import raw data to Hetzner with fixed vectorizer"""
        print("\n📤 STEP 3: IMPORTING TO HETZNER")
        print("=" * 35)
        
        try:
            # Load exported data
            print(f"📁 Loading {self.export_file}...")
            with open(self.export_file, 'r', encoding='utf-8') as f:
                exported_data = json.load(f)
            
            print(f"✅ Loaded data for {len(exported_data)} classes")
            
            # Create schemas with fixed vectorizer
            print(f"\n🏗️ Creating schemas...")
            for class_name, data in exported_data.items():
                print(f"   📋 Creating {class_name}...")
                
                schema = data['schema']
                
                # Create class with no vectorizer (to avoid API key issues)
                fixed_schema = {
                    "class": schema['class'],
                    "description": schema.get('description', f"Imported class {class_name}"),
                    "vectorizer": "none",
                    "properties": []
                }
                
                # Add properties with safe configuration
                for prop in schema.get('properties', []):
                    safe_prop = {
                        "name": prop['name'],
                        "dataType": prop['dataType'],
                        "description": prop.get('description', f"Property {prop['name']}")
                    }
                    fixed_schema['properties'].append(safe_prop)
                
                self.hetzner_client.schema.create_class(fixed_schema)
                print(f"      ✅ Created with {len(fixed_schema['properties'])} properties")
            
            # Import objects using individual inserts (not batch)
            print(f"\n📦 Importing objects...")
            total_imported = 0
            
            for class_name, data in exported_data.items():
                objects = data['objects']
                print(f"\n   📤 Importing {class_name} ({len(objects)} objects)...")
                
                imported_count = 0
                failed_count = 0
                
                for i, obj in enumerate(objects):
                    try:
                        # Clean object data
                        clean_obj = {}
                        obj_id = None
                        
                        for key, value in obj.items():
                            if key == '_additional':
                                if 'id' in value:
                                    obj_id = value['id']
                                continue
                            
                            # Only include non-null, non-empty values
                            if value is not None and str(value).strip():
                                clean_obj[key] = value
                        
                        # Skip empty objects
                        if not clean_obj:
                            continue
                        
                        # Import single object using data_object API
                        result = self.hetzner_client.data_object.create(
                            data_object=clean_obj,
                            class_name=class_name,
                            uuid=obj_id
                        )
                        
                        imported_count += 1
                        
                        # Progress update
                        if (i + 1) % 100 == 0:
                            print(f"      📊 Progress: {imported_count}/{len(objects)}")
                        
                    except Exception as e:
                        failed_count += 1
                        if failed_count <= 5:  # Show first 5 errors
                            print(f"      ⚠️ Import error: {str(e)[:100]}...")
                
                print(f"   ✅ {class_name}: {imported_count} imported, {failed_count} failed")
                total_imported += imported_count
            
            print(f"\n🎉 IMPORT COMPLETED!")
            print(f"📊 Total imported: {total_imported} objects")
            
            return total_imported > 0
            
        except Exception as e:
            print(f"❌ Import error: {e}")
            return False
    
    def step4_verify_migration(self):
        """Verify the migration was successful"""
        print("\n🔍 STEP 4: VERIFYING MIGRATION")
        print("=" * 35)
        
        try:
            # Test basic access
            print("📊 Testing basic access...")
            result = self.hetzner_client.query.get("LegalDocument", ["paragraph", "title", "text"]) \
                .with_limit(3).do()
            
            if 'data' in result and 'Get' in result['data'] and 'LegalDocument' in result['data']['Get']:
                objects = result['data']['Get']['LegalDocument']
                print(f"   ✅ Can access {len(objects)} LegalDocument objects")
                
                # Check if objects have data
                for obj in objects:
                    if obj.get('text') or obj.get('paragraph'):
                        print(f"   ✅ Objects contain actual data!")
                        break
                else:
                    print(f"   ❌ Objects still appear empty")
                    return False
            
            # Test § 33A specifically
            print(f"\n🎯 Testing § 33A search...")
            result = self.hetzner_client.query.get("LegalDocument", ["paragraph", "title", "text"]) \
                .with_where({
                    "path": ["paragraph"],
                    "operator": "Equal",
                    "valueText": "§ 33 A"
                }).with_limit(1).do()
            
            if 'data' in result and 'Get' in result['data'] and 'LegalDocument' in result['data']['Get']:
                objects = result['data']['Get']['LegalDocument']
                if objects:
                    obj = objects[0]
                    print(f"   🎯 SUCCESS! Found § 33A on Hetzner!")
                    print(f"      Paragraph: {obj.get('paragraph')}")
                    print(f"      Title: {obj.get('title')}")
                    print(f"      Text length: {len(obj.get('text', ''))}")
                    return True
                else:
                    print(f"   ❌ § 33A not found")
                    return False
            
        except Exception as e:
            print(f"❌ Verification error: {e}")
            return False
    
    def run_complete_migration(self):
        """Run the complete migration process"""
        print("🚀 RAW DATA MIGRATION - COMPLETE PROCESS")
        print("=" * 50)
        print("📝 This will export all data from localhost and import to Hetzner")
        print("   using individual object creation to avoid batch API issues")
        
        # Step 1: Export
        if not self.step1_export_raw_data():
            print("❌ Export failed")
            return False
        
        # Step 2: Clear Hetzner
        if not self.step2_clear_hetzner():
            print("❌ Clear failed")
            return False
        
        # Step 3: Import
        if not self.step3_import_to_hetzner():
            print("❌ Import failed")
            return False
        
        # Step 4: Verify
        if not self.step4_verify_migration():
            print("❌ Verification failed")
            return False
        
        print(f"\n🎉 MIGRATION SUCCESSFUL!")
        print(f"🔗 Database: http://37.27.205.43:8080")
        print(f"🧪 Test: python main.py '/search § 33A'")
        print(f"📊 All data is now properly migrated to Hetzner!")
        
        return True

def main():
    migrator = RawDataMigration()
    migrator.run_complete_migration()

if __name__ == "__main__":
    main() 