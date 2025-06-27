#!/usr/bin/env python3
"""
Investigate Migration Filtering - Find out why § 33 A data was lost
"""

import weaviate
import json

def compare_schemas_detailed():
    """Compare schemas in detail to see what properties were lost"""
    print("🔍 DETAILED SCHEMA COMPARISON")
    print("=" * 35)
    
    local_client = weaviate.Client("http://localhost:8080")
    hetzner_client = weaviate.Client("http://37.27.205.43:8080")
    
    try:
        local_schema = local_client.schema.get()
        hetzner_schema = hetzner_client.schema.get()
        
        for local_cls in local_schema['classes']:
            class_name = local_cls['class']
            
            # Find corresponding Hetzner class
            hetzner_cls = next((cls for cls in hetzner_schema['classes'] if cls['class'] == class_name), None)
            
            if hetzner_cls:
                local_props = {prop['name'] for prop in local_cls['properties']}
                hetzner_props = {prop['name'] for prop in hetzner_cls['properties']}
                
                missing_props = local_props - hetzner_props
                
                print(f"\n📋 {class_name}:")
                print(f"   Local: {len(local_props)} properties")
                print(f"   Hetzner: {len(hetzner_props)} properties") 
                print(f"   Missing: {len(missing_props)} properties")
                
                if missing_props:
                    print(f"   Lost properties: {sorted(missing_props)}")
            else:
                print(f"\n❌ {class_name}: Missing entirely on Hetzner")
    
    except Exception as e:
        print(f"❌ Schema comparison error: {e}")

def check_migration_export_file():
    """Check what was actually in the migration export file"""
    print(f"\n📁 CHECKING MIGRATION EXPORT FILE")
    print("=" * 40)
    
    try:
        # Find latest export file
        import os
        export_files = [f for f in os.listdir('.') if f.startswith('raw_data_export_') and f.endswith('.json')]
        
        if not export_files:
            print("❌ No export files found")
            return
        
        latest_file = max(export_files, key=os.path.getctime)
        print(f"📄 Analyzing: {latest_file}")
        
        with open(latest_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        legal_data = data.get('LegalDocument', {})
        objects = legal_data.get('objects', [])
        
        print(f"📊 LegalDocument objects in export: {len(objects)}")
        
        # Count § 33 A in export
        count_33a = 0
        found_33a = []
        
        for obj in objects:
            if obj.get('paragraph') == '§ 33 A':
                count_33a += 1
                found_33a.append(obj)
        
        print(f"🎯 § 33 A objects in export: {count_33a}")
        
        if found_33a:
            print(f"✅ § 33 A data WAS exported:")
            for obj in found_33a[:5]:
                title = obj.get('title', 'No title')
                text_preview = obj.get('text', '')[:50] + "..." if obj.get('text') else "No text"
                print(f"   - {title}: {text_preview}")
        else:
            print(f"❌ § 33 A data was NOT exported")
            
            # Check what paragraphs were exported
            sample_paras = set()
            for obj in objects[:100]:
                para = obj.get('paragraph')
                if para and '33' in para:
                    sample_paras.add(para)
            
            print(f"📋 Sample § 33 paragraphs that WERE exported:")
            for para in sorted(sample_paras):
                print(f"   - {para}")
    
    except Exception as e:
        print(f"❌ Export file analysis error: {e}")

def test_direct_33a_import():
    """Test if we can manually import a § 33 A object"""
    print(f"\n🧪 TESTING DIRECT § 33 A IMPORT")
    print("=" * 35)
    
    hetzner_client = weaviate.Client("http://37.27.205.43:8080")
    
    # Create a test § 33 A object
    test_object = {
        "chunk_id": "test-33a-001",
        "paragraph": "§ 33 A",
        "title": "Ligningsloven",
        "text": "TEST: Har en person, der er skattepligtig efter kildeskattelovens § 1, under ophold uden for riget...",
        "type": "paragraf",
        "law_number": "TEST",
        "document_name": "Test Ligningsloven"
    }
    
    try:
        # Try to create the object
        result = hetzner_client.data_object.create(
            data_object=test_object,
            class_name="LegalDocument"
        )
        
        print(f"✅ Successfully created test § 33 A object: {result}")
        
        # Try to retrieve it
        search_result = hetzner_client.query.get("LegalDocument", ["paragraph", "title"]) \
            .with_where({
                "path": ["chunk_id"],
                "operator": "Equal",
                "valueText": "test-33a-001"
            }).with_limit(1).do()
        
        objects = search_result.get('data', {}).get('Get', {}).get('LegalDocument', [])
        
        if objects:
            print(f"✅ Successfully retrieved test § 33 A object")
            print(f"   Paragraph: {objects[0].get('paragraph')}")
        else:
            print(f"❌ Could not retrieve test § 33 A object")
    
    except Exception as e:
        print(f"❌ Test import error: {e}")

def check_property_validation():
    """Check if certain properties cause validation failures"""
    print(f"\n🔧 CHECKING PROPERTY VALIDATION")
    print("=" * 35)
    
    # The issue might be that some properties in the export don't match Hetzner schema
    # Let's check what properties the export has vs what Hetzner expects
    
    hetzner_client = weaviate.Client("http://37.27.205.43:8080")
    
    try:
        schema = hetzner_client.schema.get()
        legal_class = next((cls for cls in schema['classes'] if cls['class'] == 'LegalDocument'), None)
        
        if legal_class:
            expected_props = {prop['name'] for prop in legal_class['properties']}
            print(f"📋 Hetzner LegalDocument expects these properties:")
            for prop in sorted(expected_props):
                print(f"   - {prop}")
        
        print(f"\n💡 HYPOTHESIS:")
        print("If export contains properties not in Hetzner schema,")
        print("objects might be rejected during import")
    
    except Exception as e:
        print(f"❌ Property validation error: {e}")

def main():
    print("🕵️ INVESTIGATING MIGRATION FILTERING")
    print("=" * 40)
    print("📝 This will determine why § 33 A data was lost:")
    print("   1. Compare schemas in detail")
    print("   2. Check migration export file content")  
    print("   3. Test direct § 33 A import")
    print("   4. Check property validation issues")
    
    compare_schemas_detailed()
    check_migration_export_file()
    test_direct_33a_import()
    check_property_validation()
    
    print(f"\n💡 NEXT STEPS:")
    print("Based on findings, we'll either:")
    print("1. Fix schema mismatch and re-import")
    print("2. Modify export logic to preserve all data")
    print("3. Use different import strategy")

if __name__ == "__main__":
    main() 