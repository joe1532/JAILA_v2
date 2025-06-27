#!/usr/bin/env python3
"""
Setup DBO Upload System
Creates necessary directories and copies DBO chunks for upload to hybrid database
"""

import os
import shutil
import sys
from pathlib import Path

def setup_dbo_upload():
    """Set up DBO upload directory structure"""
    print("🏛️ SETTING UP DBO UPLOAD SYSTEM")
    print("=" * 50)
    
    # Create dbo directory structure
    dbo_dir = Path("embeding-import/dbo")
    dbo_dir.mkdir(exist_ok=True)
    
    input_dir = dbo_dir / "input"
    input_dir.mkdir(exist_ok=True)
    
    mapped_dir = dbo_dir / "mapped"
    mapped_dir.mkdir(exist_ok=True)
    
    print(f"✅ Created directory structure: {dbo_dir}")
    
    # Copy DBO chunks from chunker output
    source_file = Path("chunker/dbo/output/Den nordiske dobbeltbeskatningsoverenskomst_dbo_chunks.jsonl")
    target_file = input_dir / "Den nordiske dobbeltbeskatningsoverenskomst_dbo_chunks.jsonl"
    
    if source_file.exists():
        shutil.copy2(source_file, target_file)
        print(f"✅ Copied DBO chunks: {target_file}")
        
        # Check file size
        size_mb = target_file.stat().st_size / (1024 * 1024)
        print(f"   📊 File size: {size_mb:.1f} MB")
        
        # Count chunks
        with open(target_file, 'r', encoding='utf-8') as f:
            chunk_count = sum(1 for line in f if line.strip())
        print(f"   📦 Estimated chunks: {chunk_count}")
        
    else:
        print(f"❌ Source file not found: {source_file}")
        return False
    
    # Create upload script
    upload_script = dbo_dir / "upload_dbo.py"
    upload_script_content = '''#!/usr/bin/env python3
"""
Upload DBO chunks to hybrid database
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))

from embeding-import.upload_to_hybrid_db import main

if __name__ == "__main__":
    # Upload DBO chunks
    input_dir = "embeding-import/dbo/input"
    print(f"🏛️ Uploading DBO chunks from: {input_dir}")
    
    # Use the main upload function
    sys.argv = ["upload_dbo.py", "--input-dir", input_dir, "--force-recreate"]
    main()
'''
    
    with open(upload_script, 'w', encoding='utf-8') as f:
        f.write(upload_script_content)
    
    print(f"✅ Created upload script: {upload_script}")
    
    # Create batch file for Windows
    batch_file = dbo_dir / "upload_dbo.bat"
    batch_content = '''@echo off
echo 🏛️ UPLOADING DBO CHUNKS TO HYBRID DATABASE
echo ===============================================

cd /d "%~dp0"
cd ..\\..

python embeding-import\\dbo\\upload_dbo.py

echo.
echo Upload completed!
pause
'''
    
    with open(batch_file, 'w', encoding='utf-8') as f:
        f.write(batch_content)
        
    print(f"✅ Created batch file: {batch_file}")
    
    print("\n🎯 NEXT STEPS:")
    print("1. Run: cd embeding-import/dbo")
    print("2. Run: python upload_dbo.py")
    print("   OR")
    print("2. Run: upload_dbo.bat")
    
    return True

if __name__ == "__main__":
    success = setup_dbo_upload()
    if success:
        print("\n✅ DBO upload system ready!")
    else:
        print("\n❌ Setup failed!")
        sys.exit(1) 