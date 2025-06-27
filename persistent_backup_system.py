#!/usr/bin/env python3
"""
JAILA RAG Persistent Backup System
Beskytter mod datatab ved cold restart, system crashes, etc.
"""
import os
import shutil
import datetime
import json
import subprocess
import schedule
import time
from pathlib import Path

class JailaPersistentBackup:
    def __init__(self):
        self.backup_base = Path("persistent_backups")
        self.cloud_server = "37.27.205.43"
        self.max_local_backups = 10  # Behold max 10 lokale backups
        self.max_cloud_backups = 5   # Behold max 5 cloud backups
        
        # Opret backup directories
        self.backup_base.mkdir(exist_ok=True)
        (self.backup_base / "local").mkdir(exist_ok=True)
        (self.backup_base / "cloud").mkdir(exist_ok=True)
        (self.backup_base / "incremental").mkdir(exist_ok=True)
        
    def create_full_local_backup(self):
        """Lav komplet lokal backup"""
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_name = f"jaila_full_backup_{timestamp}"
        backup_path = self.backup_base / "local" / backup_name
        
        print("💾 CREATING FULL LOCAL BACKUP")
        print("=" * 40)
        
        try:
            # Create backup structure
            backup_path.mkdir(exist_ok=True)
            
            # 1. Backup Weaviate database
            print("📦 Backing up Weaviate database...")
            weaviate_paths = ["backup/weaviate_data", "data/weaviate"]
            
            for path in weaviate_paths:
                if os.path.exists(path):
                    shutil.copytree(path, backup_path / "weaviate_data")
                    db_size = self.get_folder_size(path)
                    print(f"  ✅ Database backed up: {db_size:.1f} MB")
                    break
            else:
                print("  ⚠️ No local Weaviate database found")
            
            # 2. Backup source files
            print("📁 Backing up source files...")
            source_dirs = ["chunker", "config", "core", "scripts", "utils"]
            
            for src_dir in source_dirs:
                if os.path.exists(src_dir):
                    shutil.copytree(src_dir, backup_path / src_dir)
                    print(f"  ✅ {src_dir}")
            
            # 3. Backup important files
            print("📄 Backing up important files...")
            important_files = [
                "main.py", 
                "requirements_complete.txt",
                "requirements.txt"
            ]
            
            for file in important_files:
                if os.path.exists(file):
                    shutil.copy2(file, backup_path / file)
                    print(f"  ✅ {file}")
            
            # 4. Create backup metadata
            metadata = {
                "timestamp": timestamp,
                "type": "full_local_backup",
                "size_mb": self.get_folder_size(backup_path),
                "contains": {
                    "weaviate_database": os.path.exists(backup_path / "weaviate_data"),
                    "source_code": True,
                    "configuration": True
                },
                "created_by": "persistent_backup_system",
                "backup_location": str(backup_path)
            }
            
            with open(backup_path / "backup_metadata.json", "w") as f:
                json.dump(metadata, f, indent=2)
            
            # 5. Compress backup
            print("🗜️ Compressing backup...")
            compressed_path = f"{backup_path}.tar.gz"
            
            import tarfile
            with tarfile.open(compressed_path, "w:gz", compresslevel=6) as tar:
                tar.add(backup_path, arcname=backup_name)
            
            # Remove uncompressed version
            shutil.rmtree(backup_path)
            
            compressed_size = os.path.getsize(compressed_path) / (1024*1024)
            
            print(f"\n✅ FULL BACKUP COMPLETED!")
            print(f"📁 Location: {compressed_path}")
            print(f"💾 Size: {compressed_size:.1f} MB")
            print(f"🕒 Timestamp: {timestamp}")
            
            return compressed_path
            
        except Exception as e:
            print(f"❌ Backup failed: {e}")
            return None
    
    def create_cloud_backup(self):
        """Backup cloud database til lokal"""
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_name = f"cloud_backup_{timestamp}.tar.gz"
        backup_path = self.backup_base / "cloud" / backup_name
        
        print("☁️ BACKING UP CLOUD DATABASE")
        print("=" * 40)
        
        try:
            # Download cloud database
            print("📥 Downloading cloud database...")
            
            # Create temporary backup on server
            temp_backup = f"temp_cloud_backup_{timestamp}.tar.gz"
            
            commands = [
                f"cd /opt/jaila-rag && tar -czf /root/{temp_backup} data/weaviate",
                f"ls -lh /root/{temp_backup}"
            ]
            
            for cmd in commands:
                result = subprocess.run(['ssh', f'root@{self.cloud_server}', cmd], 
                                      capture_output=True, text=True)
                if result.returncode != 0:
                    print(f"  ❌ Server command failed: {cmd}")
                    return None
            
            # Download backup
            print("  📤 Downloading backup...")
            scp_cmd = ['scp', f'root@{self.cloud_server}:/root/{temp_backup}', str(backup_path)]
            result = subprocess.run(scp_cmd, capture_output=True, text=True)
            
            if result.returncode == 0:
                # Cleanup server
                subprocess.run(['ssh', f'root@{self.cloud_server}', f'rm /root/{temp_backup}'])
                
                backup_size = os.path.getsize(backup_path) / (1024*1024)
                print(f"  ✅ Cloud backup downloaded: {backup_size:.1f} MB")
                
                return str(backup_path)
            else:
                print(f"  ❌ Download failed: {result.stderr}")
                return None
                
        except Exception as e:
            print(f"❌ Cloud backup failed: {e}")
            return None
    
    def create_incremental_backup(self):
        """Lav incremental backup af ændrede filer"""
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_name = f"incremental_{timestamp}"
        backup_path = self.backup_base / "incremental" / backup_name
        
        print("📈 CREATING INCREMENTAL BACKUP")
        print("=" * 40)
        
        try:
            backup_path.mkdir(exist_ok=True)
            
            # Find files changed in last 24 hours
            changed_files = []
            
            search_dirs = ["chunker", "config", "core", "scripts", "embeding-import"]
            
            for search_dir in search_dirs:
                if os.path.exists(search_dir):
                    for root, dirs, files in os.walk(search_dir):
                        for file in files:
                            file_path = os.path.join(root, file)
                            
                            # Check if file was modified in last 24 hours
                            mtime = os.path.getmtime(file_path)
                            age_hours = (time.time() - mtime) / 3600
                            
                            if age_hours < 24:
                                changed_files.append(file_path)
            
            if not changed_files:
                print("  ℹ️ No files changed in last 24 hours")
                return None
            
            # Copy changed files
            for file_path in changed_files:
                dest_path = backup_path / file_path
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(file_path, dest_path)
                print(f"  ✅ {file_path}")
            
            # Create metadata
            metadata = {
                "timestamp": timestamp,
                "type": "incremental_backup",
                "files_count": len(changed_files),
                "files": changed_files
            }
            
            with open(backup_path / "incremental_metadata.json", "w") as f:
                json.dump(metadata, f, indent=2)
            
            print(f"\n✅ INCREMENTAL BACKUP COMPLETED!")
            print(f"📁 Location: {backup_path}")
            print(f"📄 Files backed up: {len(changed_files)}")
            
            return str(backup_path)
            
        except Exception as e:
            print(f"❌ Incremental backup failed: {e}")
            return None
    
    def cleanup_old_backups(self):
        """Ryd op i gamle backups"""
        print("🧹 CLEANING UP OLD BACKUPS")
        print("=" * 30)
        
        # Cleanup local backups
        local_backups = sorted(self.backup_base.glob("local/*.tar.gz"))
        if len(local_backups) > self.max_local_backups:
            for backup in local_backups[:-self.max_local_backups]:
                backup.unlink()
                print(f"  🗑️ Removed old local backup: {backup.name}")
        
        # Cleanup cloud backups
        cloud_backups = sorted(self.backup_base.glob("cloud/*.tar.gz"))
        if len(cloud_backups) > self.max_cloud_backups:
            for backup in cloud_backups[:-self.max_cloud_backups]:
                backup.unlink()
                print(f"  🗑️ Removed old cloud backup: {backup.name}")
        
        # Cleanup incremental (keep last 20)
        incremental_backups = sorted(self.backup_base.glob("incremental/*"))
        if len(incremental_backups) > 20:
            for backup in incremental_backups[:-20]:
                shutil.rmtree(backup)
                print(f"  🗑️ Removed old incremental: {backup.name}")
    
    def restore_from_backup(self, backup_path):
        """Restore fra backup"""
        print(f"🔄 RESTORING FROM BACKUP: {backup_path}")
        print("=" * 50)
        
        try:
            if backup_path.endswith('.tar.gz'):
                # Extract backup
                import tarfile
                with tarfile.open(backup_path, 'r:gz') as tar:
                    tar.extractall("temp_restore")
                
                restore_path = "temp_restore"
            else:
                restore_path = backup_path
            
            # Find the actual backup folder
            backup_folders = [f for f in os.listdir(restore_path) if f.startswith('jaila_')]
            if not backup_folders:
                print("❌ No backup folder found!")
                return False
            
            backup_folder = os.path.join(restore_path, backup_folders[0])
            
            # Restore database
            if os.path.exists(os.path.join(backup_folder, "weaviate_data")):
                print("💾 Restoring database...")
                if os.path.exists("backup/weaviate_data"):
                    shutil.rmtree("backup/weaviate_data_old")
                    shutil.move("backup/weaviate_data", "backup/weaviate_data_old")
                
                shutil.copytree(os.path.join(backup_folder, "weaviate_data"), "backup/weaviate_data")
                print("  ✅ Database restored")
            
            # Restore source files
            for item in ["chunker", "config", "core", "scripts", "utils"]:
                item_path = os.path.join(backup_folder, item)
                if os.path.exists(item_path):
                    if os.path.exists(item):
                        shutil.rmtree(f"{item}_old", ignore_errors=True)
                        shutil.move(item, f"{item}_old")
                    
                    shutil.copytree(item_path, item)
                    print(f"  ✅ Restored {item}")
            
            # Cleanup
            if backup_path.endswith('.tar.gz'):
                shutil.rmtree("temp_restore")
            
            print("🎉 RESTORE COMPLETED!")
            return True
            
        except Exception as e:
            print(f"❌ Restore failed: {e}")
            return False
    
    def get_folder_size(self, folder):
        """Get folder size in MB"""
        total = 0
        for dirpath, dirnames, filenames in os.walk(folder):
            for f in filenames:
                fp = os.path.join(dirpath, f)
                if os.path.exists(fp):
                    total += os.path.getsize(fp)
        return total / (1024*1024)
    
    def list_backups(self):
        """List alle backups"""
        print("📋 AVAILABLE BACKUPS")
        print("=" * 30)
        
        # Local backups
        print("💾 Local Full Backups:")
        local_backups = sorted(self.backup_base.glob("local/*.tar.gz"))
        for backup in local_backups:
            size = os.path.getsize(backup) / (1024*1024)
            mtime = datetime.datetime.fromtimestamp(backup.stat().st_mtime)
            print(f"  📁 {backup.name} ({size:.1f} MB) - {mtime.strftime('%Y-%m-%d %H:%M')}")
        
        # Cloud backups
        print("\n☁️ Cloud Backups:")
        cloud_backups = sorted(self.backup_base.glob("cloud/*.tar.gz"))
        for backup in cloud_backups:
            size = os.path.getsize(backup) / (1024*1024)
            mtime = datetime.datetime.fromtimestamp(backup.stat().st_mtime)
            print(f"  📁 {backup.name} ({size:.1f} MB) - {mtime.strftime('%Y-%m-%d %H:%M')}")
        
        # Incremental backups
        print("\n📈 Recent Incremental Backups:")
        incremental_backups = sorted(self.backup_base.glob("incremental/*"))[-5:]
        for backup in incremental_backups:
            mtime = datetime.datetime.fromtimestamp(backup.stat().st_mtime)
            print(f"  📁 {backup.name} - {mtime.strftime('%Y-%m-%d %H:%M')}")
    
    def setup_automatic_backups(self):
        """Setup automatiske backups"""
        print("⏰ SETTING UP AUTOMATIC BACKUPS")
        print("=" * 40)
        
        # Schedule backups
        schedule.every().day.at("02:00").do(self.create_full_local_backup)
        schedule.every().day.at("14:00").do(self.create_cloud_backup)
        schedule.every(4).hours.do(self.create_incremental_backup)
        schedule.every().week.do(self.cleanup_old_backups)
        
        print("✅ Automatic backup schedule configured:")
        print("  📅 Full local backup: Daily at 02:00")
        print("  ☁️ Cloud backup: Daily at 14:00")
        print("  📈 Incremental backup: Every 4 hours")
        print("  🧹 Cleanup: Weekly")
        
        return True

def main():
    backup_system = JailaPersistentBackup()
    
    print("💾 JAILA RAG PERSISTENT BACKUP SYSTEM")
    print("=" * 50)
    print()
    print("Options:")
    print("1. Create full local backup")
    print("2. Backup cloud database")
    print("3. Create incremental backup")
    print("4. List all backups")
    print("5. Restore from backup")
    print("6. Setup automatic backups")
    print("7. Cleanup old backups")
    print()
    
    choice = input("Select option (1-7): ").strip()
    
    if choice == "1":
        backup_system.create_full_local_backup()
    elif choice == "2":
        backup_system.create_cloud_backup()
    elif choice == "3":
        backup_system.create_incremental_backup()
    elif choice == "4":
        backup_system.list_backups()
    elif choice == "5":
        backup_system.list_backups()
        backup_path = input("\nEnter backup path to restore: ").strip()
        if backup_path:
            backup_system.restore_from_backup(backup_path)
    elif choice == "6":
        backup_system.setup_automatic_backups()
        print("\n🔄 Running backup scheduler...")
        print("Press Ctrl+C to stop")
        try:
            while True:
                schedule.run_pending()
                time.sleep(60)
        except KeyboardInterrupt:
            print("\n⏹️ Backup scheduler stopped")
    elif choice == "7":
        backup_system.cleanup_old_backups()
    else:
        print("❌ Invalid option")

if __name__ == "__main__":
    main() 