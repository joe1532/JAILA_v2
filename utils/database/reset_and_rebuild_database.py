#!/usr/bin/env python3
"""
RESET AND REBUILD DATABASE

Slet LegalDocument tabellen og genopbyg med korrekt Current tier logic
"""

import weaviate
import os
import time
from pathlib import Path

def create_weaviate_client():
    """Opret Weaviate klient"""
    try:
        client = weaviate.Client(url="http://localhost:8080")
        print("✅ Connected to Weaviate")
        return client
    except Exception as e:
        print(f"❌ Connection error: {e}")
        return None

def backup_schema_info(client):
    """Backup schema information før sletning"""
    try:
        schema = client.schema.get()
        print("\n📋 CURRENT SCHEMA BACKUP:")
        
        for cls in schema.get('classes', []):
            if cls['class'] == 'LegalDocument':
                print(f"   Class: {cls['class']}")
                print(f"   Properties: {len(cls.get('properties', []))}")
                print(f"   Vectorizer: {cls.get('vectorizer', 'unknown')}")
                
                # Check if it has 1024 dimensions
                module_config = cls.get('moduleConfig', {}).get('text2vec-openai', {})
                dimensions = module_config.get('dimensions', 'default')
                print(f"   Dimensions: {dimensions}")
                
                return True
        
        print("   ⚠️  LegalDocument class not found")
        return False
        
    except Exception as e:
        print(f"   ❌ Schema backup error: {e}")
        return False

def get_current_data_stats(client):
    """Få statistik over nuværende data"""
    try:
        print("\n📊 CURRENT DATA STATISTICS:")
        
        # Total count
        result = client.query.aggregate("LegalDocument").with_meta_count().do()
        total_count = result.get('data', {}).get('Aggregate', {}).get('LegalDocument', [{}])[0].get('meta', {}).get('count', 0)
        print(f"   Total documents: {total_count}")
        
        # By title
        result = client.query.get("LegalDocument", ['title']).with_limit(10000).do()
        docs = result.get('data', {}).get('Get', {}).get('LegalDocument', [])
        
        title_counts = {}
        for doc in docs:
            title = doc.get('title', 'Unknown')
            title_counts[title] = title_counts.get(title, 0) + 1
        
        print(f"   By law:")
        for title, count in title_counts.items():
            print(f"      {title}: {count} chunks")
        
        return title_counts
        
    except Exception as e:
        print(f"   ❌ Stats error: {e}")
        return {}

def delete_legal_document_class(client):
    """Slet LegalDocument klassen"""
    try:
        print("\n🗑️ DELETING LegalDocument CLASS...")
        
        # Check if class exists
        schema = client.schema.get()
        class_exists = any(cls['class'] == 'LegalDocument' for cls in schema.get('classes', []))
        
        if not class_exists:
            print("   ℹ️  LegalDocument class doesn't exist")
            return True
        
        # Delete the class
        client.schema.delete_class("LegalDocument")
        print("   ✅ LegalDocument class deleted successfully")
        
        # Verify deletion
        time.sleep(2)
        schema = client.schema.get()
        class_exists = any(cls['class'] == 'LegalDocument' for cls in schema.get('classes', []))
        
        if class_exists:
            print("   ⚠️  Class still exists after deletion")
            return False
        else:
            print("   ✅ Deletion verified")
            return True
        
    except Exception as e:
        print(f"   ❌ Deletion error: {e}")
        return False

def check_input_files():
    """Check hvilke input filer vi har"""
    input_dir = Path("embeding-import/input")
    
    print(f"\n📁 CHECKING INPUT FILES:")
    
    if not input_dir.exists():
        print(f"   ❌ Input directory not found: {input_dir}")
        return []
    
    jsonl_files = list(input_dir.glob("*.jsonl"))
    
    if not jsonl_files:
        print(f"   ❌ No JSONL files found in {input_dir}")
        return []
    
    print(f"   📄 Found {len(jsonl_files)} files:")
    for file in jsonl_files:
        print(f"      - {file.name}")
    
    return jsonl_files

def suggest_upload_plan(jsonl_files):
    """Foreslå upload plan"""
    print(f"\n📋 SUGGESTED UPLOAD PLAN:")
    print("   1. Delete LegalDocument class ✓")
    print("   2. Upload all JSONL files using upload_to_hybrid_db.py")
    print("   3. Verify Complete tier has all data")
    print("   4. Populate Current tiers with fixed logic")
    print("   5. Verify Current tier counts match Complete tier")
    
    print(f"\n💡 COMMANDS TO RUN:")
    print("   # Step 1: Already done by this script")
    print("   # Step 2: Upload all data")
    print("   python embeding-import/upload_to_hybrid_db.py --force-recreate")
    print("   # Step 3: Check status")
    print("   python check_hybrid_status.py")
    print("   # Step 4: Populate Current tiers (fixed)")
    print("   python populate_current_tiers_final.py")
    print("   # Step 5: Verify")
    print("   python debug_current_tier.py")

def main():
    """Main reset function"""
    
    print("🔄 RESET AND REBUILD DATABASE")
    print("=" * 40)
    print("⚠️  WARNING: This will delete ALL data in LegalDocument class")
    print("   Make sure you have backup JSONL files in embeding-import/input/")
    
    # Get user confirmation
    confirm = input("\n❓ Continue with database reset? (yes/no): ").lower().strip()
    
    if confirm not in ['yes', 'y']:
        print("❌ Operation cancelled")
        return
    
    # Connect to Weaviate
    client = create_weaviate_client()
    if not client:
        return
    
    # Backup current info
    backup_schema_info(client)
    current_stats = get_current_data_stats(client)
    
    # Check input files
    jsonl_files = check_input_files()
    if not jsonl_files:
        print("\n❌ No input files found. Cannot proceed with reset.")
        print("   Add your JSONL files to embeding-import/input/ first")
        return
    
    # Delete LegalDocument class
    if delete_legal_document_class(client):
        print("\n✅ DATABASE RESET COMPLETE")
        print("   LegalDocument class has been deleted")
        print("   All data has been cleared")
        
        # Show next steps
        suggest_upload_plan(jsonl_files)
        
        print(f"\n🎯 EXPECTED RESULTS AFTER REBUILD:")
        print("   Complete tier should have:")
        for file in jsonl_files:
            if "ligningsloven" in file.name.lower():
                print("      Ligningsloven: ~1,517 chunks")
            elif "statsskatteloven" in file.name.lower():
                print("      Statsskatteloven: ~87 chunks")
        
        print("   Current tier should match Complete tier 1:1")
        print("   No duplicates, proper domain mapping")
        
    else:
        print("\n❌ DATABASE RESET FAILED")
        print("   Check the errors above and try again")

if __name__ == "__main__":
    main() 