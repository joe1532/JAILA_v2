#!/usr/bin/env python3
"""
Create JURV Document Schemas for Hybrid Database
Adds dedicated JURV2025Document, JURVCurrent, and JURVGraph classes
"""

import os
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from core.database.hybrid_database_architecture import HybridDatabaseManager

def main():
    print("🚀 CREATING JURV SCHEMAS FOR HYBRID DATABASE")
    print("=" * 50)
    
    # Initialize hybrid manager
    openai_key = os.getenv('OPENAI_API_KEY')
    if not openai_key:
        print("❌ OPENAI_API_KEY environment variable not set!")
        return
    
    manager = HybridDatabaseManager(openai_api_key=openai_key)
    
    if manager.connect_to_database():
        print('🔗 Connected to Weaviate successfully')
        
        # Check existing classes
        schema = manager.client.schema.get()
        existing_classes = [cls["class"] for cls in schema.get("classes", [])]
        
        print(f"📊 Found {len(existing_classes)} existing classes")
        
        # Create JURV schemas if they don't exist
        jurv_classes = ["JURV2025Document", "JURVCurrent", "JURVGraph"]
        
        for jurv_class in jurv_classes:
            if jurv_class in existing_classes:
                print(f"ℹ️  {jurv_class} already exists")
            else:
                print(f"🔧 Creating {jurv_class}...")
        
        # Create all tier schemas (will skip existing ones)
        success = manager.create_tier_schemas()
        
        if success:
            print('✅ JURV schemas created/verified successfully!')
            
            # Verify creation
            new_schema = manager.client.schema.get()
            new_classes = [cls["class"] for cls in new_schema.get("classes", [])]
            
            jurv_found = [cls for cls in new_classes if "JURV" in cls]
            print(f"📋 JURV classes found: {jurv_found}")
            
        else:
            print('❌ Failed to create JURV schemas')
    else:
        print('❌ Failed to connect to database')

if __name__ == "__main__":
    main() 