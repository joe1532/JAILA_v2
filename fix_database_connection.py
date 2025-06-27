#!/usr/bin/env python3
"""
FIX: Database Connection til Hetzner Server
Problem: Scripts bruger hardcoded localhost:8080
Løsning: Opdaterer til at bruge Hetzner server URL
"""

import os

def fix_database_connections():
    """Fix hardcoded localhost connections"""
    
    print("🔧 FIXING Database Connections til Hetzner...")
    
    # Files to fix
    files_to_fix = [
        "utils/database/simple_33a_check.py"
    ]
    
    hetzner_url = "http://37.27.205.43:8080"
    
    for file_path in files_to_fix:
        if os.path.exists(file_path):
            print(f"   🔧 Fixing {file_path}...")
            
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Replace hardcoded localhost with Hetzner URL
            old_line = 'client = weaviate.Client("http://localhost:8080")'
            new_line = f'client = weaviate.Client("{hetzner_url}")'
            
            if old_line in content:
                content = content.replace(old_line, new_line)
                
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(content)
                
                print(f"      ✅ Fixed: localhost -> {hetzner_url}")
            else:
                print(f"      ⚠️ No localhost URL found in {file_path}")
        else:
            print(f"      ❌ File not found: {file_path}")
    
    print("✅ Database connections fixed!")

if __name__ == "__main__":
    fix_database_connections() 