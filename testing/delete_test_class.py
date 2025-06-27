#!/usr/bin/env python3
"""
Script to delete the EnhancedLegalDocument test class with 6 objects
"""

import weaviate
import requests

def delete_enhanced_legal_document_class():
    """Delete the test class with 6 objects"""
    
    print("🗑️ Deleting EnhancedLegalDocument test class...")
    
    try:
        # Method 1: Using weaviate client
        client = weaviate.Client('http://localhost:8080')
        
        # Check if class exists first
        schema = client.schema.get()
        classes = [cls['class'] for cls in schema['classes']]
        
        if 'EnhancedLegalDocument' in classes:
            print("🔍 Found EnhancedLegalDocument class")
            
            # Count objects before deletion
            count = client.query.aggregate('EnhancedLegalDocument').with_meta_count().do()
            obj_count = count['data']['Aggregate']['EnhancedLegalDocument'][0]['meta']['count']
            print(f"📊 Class contains {obj_count} objects")
            
            # Delete the class
            client.schema.delete_class('EnhancedLegalDocument')
            print("✅ EnhancedLegalDocument class deleted successfully!")
            
            # Verify deletion
            schema_after = client.schema.get()
            classes_after = [cls['class'] for cls in schema_after['classes']]
            
            if 'EnhancedLegalDocument' not in classes_after:
                print("✅ Deletion verified - class no longer exists")
            else:
                print("⚠️ Class still exists after deletion attempt")
                
        else:
            print("ℹ️ EnhancedLegalDocument class not found (maybe already deleted)")
        
        # Show remaining classes
        print(f"\n📋 Remaining classes: {classes_after}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error with weaviate client: {e}")
        
        # Method 2: Direct HTTP request as fallback
        try:
            print("🔄 Trying direct HTTP request...")
            response = requests.delete('http://localhost:8080/v1/schema/EnhancedLegalDocument')
            
            if response.status_code == 200:
                print("✅ Class deleted via HTTP request!")
                return True
            elif response.status_code == 404:
                print("ℹ️ Class not found (already deleted)")
                return True
            else:
                print(f"❌ HTTP request failed: {response.status_code}")
                return False
                
        except Exception as e2:
            print(f"❌ HTTP request also failed: {e2}")
            return False

if __name__ == "__main__":
    success = delete_enhanced_legal_document_class()
    
    if success:
        print("\n🎉 SUCCESS: Test class cleaned up!")
    else:
        print("\n⚠️ MANUAL ACTION NEEDED: Use browser method or check Weaviate console") 