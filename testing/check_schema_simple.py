#!/usr/bin/env python3
"""
Check existing Weaviate schema - simple version
"""
import os
os.environ["OPENAI_API_KEY"] = "dummy_key_for_connection_test"

from core.search.weaviate_client import WeaviateClient

def main():
    try:
        print("🔍 Checking Weaviate schema...")
        client = WeaviateClient(verbose=True)
        schema = client.get_client().schema.get()
        
        print("\n📊 EXISTING WEAVIATE SCHEMA:")
        print("=" * 40)
        
        classes = schema.get('classes', [])
        if not classes:
            print("❌ No classes found")
            return
        
        for cls in classes:
            class_name = cls.get('class', 'Unknown')
            description = cls.get('description', 'No description')
            properties = cls.get('properties', [])
            
            print(f"\n🏷️ Class: {class_name}")
            print(f"📝 Description: {description}")
            print(f"🔢 Properties: {len(properties)}")
            
            for prop in properties[:5]:  # Show first 5 properties
                prop_name = prop.get('name', 'unknown')
                prop_type = prop.get('dataType', ['unknown'])[0]
                print(f"   • {prop_name}: {prop_type}")
            
            if len(properties) > 5:
                print(f"   ... og {len(properties) - 5} flere")
            
            # Check vectorizer
            vectorizer = cls.get('vectorizer', 'none')
            print(f"🔍 Vectorizer: {vectorizer}")
        
        # Get stats
        print(f"\n📈 DATABASE STATS:")
        stats = client.get_database_stats()
        for key, value in stats.items():
            print(f"   • {key}: {value}")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main() 