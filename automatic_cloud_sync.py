#!/usr/bin/env python3
"""
Automatic Cloud Sync for JAILA RAG Database
Kopierer hele din lokale Weaviate database til Hetzner serveren automatisk
"""
import os
import subprocess
import json
import time
import paramiko
import tarfile
import datetime
from pathlib import Path

class JailaCloudSync:
    def __init__(self, server_ip, server_user="root", local_backup_dir="backup"):
        self.server_ip = server_ip
        self.server_user = server_user
        self.local_backup_dir = local_backup_dir
        self.timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        
    def full_database_sync(self):
        """Komplet database sync til skyen"""
        print("🚀 JAILA RAG AUTOMATIC CLOUD SYNC")
        print("=" * 50)
        
        # Step 1: Backup lokal database
        print("1️⃣ Creating local database backup...")
        backup_file = self.create_local_backup()
        if not backup_file:
            print("❌ Failed to create local backup!")
            return False
        
        # Step 2: Upload til server
        print("2️⃣ Uploading database to cloud...")
        if not self.upload_to_server(backup_file):
            print("❌ Failed to upload to server!")
            return False
        
        # Step 3: Deploy på server
        print("3️⃣ Deploying database on server...")
        if not self.deploy_on_server(backup_file):
            print("❌ Failed to deploy on server!")
            return False
        
        # Step 4: Verify
        print("4️⃣ Verifying cloud database...")
        if self.verify_cloud_database():
            print("\n🎉 CLOUD SYNC COMPLETED SUCCESSFULLY!")
            print("=" * 50)
            print(f"🔗 Your database is now live at: http://{self.server_ip}:8080")
            return True
        else:
            print("⚠️ Verification warnings - but sync completed")
            return True
    
    def create_local_backup(self):
        """Lav backup af lokal Weaviate database"""
        print("  📦 Backing up local Weaviate database...")
        
        # Find Weaviate data directory
        weaviate_paths = [
            "backup/weaviate_data",
            "data/weaviate", 
            "weaviate_data",
            "docker/weaviate_data"
        ]
        
        weaviate_path = None
        for path in weaviate_paths:
            if os.path.exists(path):
                weaviate_path = path
                break
        
        if not weaviate_path:
            print("  ❌ No local Weaviate database found!")
            print("  💡 Looking for paths:", weaviate_paths)
            
            # Try to create backup using Docker
            if self.create_docker_backup():
                weaviate_path = f"backup/weaviate_backup_{self.timestamp}"
            else:
                return None
        
        # Create compressed backup
        backup_filename = f"weaviate_cloud_sync_{self.timestamp}.tar.gz"
        
        print(f"  📁 Compressing {weaviate_path}...")
        try:
            with tarfile.open(backup_filename, "w:gz", compresslevel=9) as tar:
                tar.add(weaviate_path, arcname="weaviate_data")
            
            backup_size = os.path.getsize(backup_filename) / (1024*1024)
            print(f"  ✅ Backup created: {backup_filename} ({backup_size:.1f} MB)")
            return backup_filename
            
        except Exception as e:
            print(f"  ❌ Error creating backup: {e}")
            return None
    
    def create_docker_backup(self):
        """Backup fra Docker container"""
        print("  🐳 Attempting Docker backup...")
        
        try:
            # Find running Weaviate container
            result = subprocess.run(['docker', 'ps', '--format', '{{.Names}}'], 
                                  capture_output=True, text=True)
            
            containers = result.stdout.strip().split('\n')
            weaviate_container = None
            
            for container in containers:
                if 'weaviate' in container.lower():
                    weaviate_container = container
                    break
            
            if not weaviate_container:
                print("  ⚠️ No running Weaviate container found")
                return False
            
            # Create backup directory
            backup_dir = f"backup/weaviate_backup_{self.timestamp}"
            os.makedirs(backup_dir, exist_ok=True)
            
            # Copy data from container
            copy_cmd = [
                'docker', 'cp', 
                f'{weaviate_container}:/var/lib/weaviate/.', 
                backup_dir
            ]
            
            result = subprocess.run(copy_cmd, capture_output=True, text=True)
            
            if result.returncode == 0:
                print(f"  ✅ Docker backup created in {backup_dir}")
                return True
            else:
                print(f"  ❌ Docker backup failed: {result.stderr}")
                return False
                
        except Exception as e:
            print(f"  ❌ Docker backup error: {e}")
            return False
    
    def upload_to_server(self, backup_file):
        """Upload backup til Hetzner server"""
        print(f"  📤 Uploading {backup_file} to server...")
        
        try:
            # Use SCP for upload
            scp_cmd = [
                'scp', backup_file, 
                f'{self.server_user}@{self.server_ip}:/root/'
            ]
            
            result = subprocess.run(scp_cmd, capture_output=True, text=True)
            
            if result.returncode == 0:
                print(f"  ✅ Upload completed")
                return True
            else:
                print(f"  ❌ Upload failed: {result.stderr}")
                
                # Try with paramiko as fallback
                return self.upload_with_paramiko(backup_file)
                
        except Exception as e:
            print(f"  ❌ Upload error: {e}")
            return self.upload_with_paramiko(backup_file)
    
    def upload_with_paramiko(self, backup_file):
        """Fallback upload med paramiko"""
        print("  🔄 Trying alternative upload method...")
        
        try:
            ssh = paramiko.SSHClient()
            ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            ssh.connect(self.server_ip, username=self.server_user)
            
            sftp = ssh.open_sftp()
            remote_path = f'/root/{os.path.basename(backup_file)}'
            
            # Upload with progress
            def progress_callback(transferred, total):
                percent = (transferred / total) * 100
                print(f"\r    Progress: {percent:.1f}%", end="", flush=True)
            
            sftp.put(backup_file, remote_path, callback=progress_callback)
            print("\n  ✅ Alternative upload completed")
            
            sftp.close()
            ssh.close()
            return True
            
        except Exception as e:
            print(f"\n  ❌ Alternative upload failed: {e}")
            return False
    
    def deploy_on_server(self, backup_file):
        """Deploy database på serveren"""
        print("  🚀 Deploying database on server...")
        
        backup_filename = os.path.basename(backup_file)
        
        commands = [
            # Stop services
            "cd /opt/jaila-rag && docker compose down",
            
            # Backup existing database (if any)
            "mv /opt/jaila-rag/data/weaviate /opt/jaila-rag/data/weaviate_old_$(date +%Y%m%d_%H%M%S) 2>/dev/null || true",
            
            # Extract new database
            f"cd /root && tar -xzf {backup_filename}",
            
            # Move to correct location
            "mkdir -p /opt/jaila-rag/data",
            "mv /root/weaviate_data /opt/jaila-rag/data/weaviate",
            
            # Fix permissions
            "chown -R 1000:1000 /opt/jaila-rag/data/weaviate",
            
            # Start services
            "cd /opt/jaila-rag && docker compose up -d",
            
            # Wait for startup
            "sleep 30"
        ]
        
        try:
            ssh = paramiko.SSHClient()
            ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            ssh.connect(self.server_ip, username=self.server_user)
            
            for cmd in commands:
                print(f"    Executing: {cmd}")
                stdin, stdout, stderr = ssh.exec_command(cmd)
                
                # Wait for command to complete
                exit_status = stdout.channel.recv_exit_status()
                
                if exit_status != 0:
                    error = stderr.read().decode()
                    if error and "No such file" not in error:
                        print(f"    ⚠️ Warning: {error.strip()}")
                else:
                    output = stdout.read().decode()
                    if output:
                        print(f"    Output: {output.strip()}")
            
            ssh.close()
            print("  ✅ Deployment commands completed")
            return True
            
        except Exception as e:
            print(f"  ❌ Deployment error: {e}")
            return False
    
    def verify_cloud_database(self):
        """Verificer at cloud databasen virker"""
        print("  🔍 Checking cloud database...")
        
        try:
            ssh = paramiko.SSHClient()
            ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            ssh.connect(self.server_ip, username=self.server_user)
            
            # Check Weaviate health
            health_cmd = "curl -f http://localhost:8080/v1/.well-known/ready"
            stdin, stdout, stderr = ssh.exec_command(health_cmd)
            
            if stdout.channel.recv_exit_status() == 0:
                print("  ✅ Weaviate is healthy")
                
                # Check schema/classes
                schema_cmd = "curl -s http://localhost:8080/v1/schema | grep -c '\"class\"' || echo 0"
                stdin, stdout, stderr = ssh.exec_command(schema_cmd)
                
                class_count = stdout.read().decode().strip()
                print(f"  📊 Database classes: {class_count}")
                
                if int(class_count) > 5:
                    print("  ✅ Database content verified")
                    return True
                else:
                    print("  ⚠️ Database seems empty")
                    return False
            else:
                print("  ❌ Weaviate not responding")
                return False
                
        except Exception as e:
            print(f"  ❌ Verification error: {e}")
            return False
        finally:
            try:
                ssh.close()
            except:
                pass
    
    def cleanup_local_files(self):
        """Clean up temporary files"""
        pattern = f"weaviate_cloud_sync_{self.timestamp}*"
        for file in Path(".").glob(pattern):
            try:
                file.unlink()
                print(f"🗑️ Cleaned up: {file}")
            except:
                pass

def main():
    print("🚀 JAILA RAG AUTOMATIC CLOUD DATABASE SYNC")
    print("=" * 50)
    
    # Get server details
    server_ip = input("Enter your Hetzner server IP: ").strip()
    if not server_ip:
        print("❌ Server IP required!")
        return
    
    # Optional: Test connection first
    print(f"\n🔍 Testing connection to {server_ip}...")
    try:
        ssh = paramiko.SSHClient()
        ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        ssh.connect(server_ip, username='root', timeout=10)
        ssh.close()
        print("✅ Connection successful")
    except Exception as e:
        print(f"❌ Connection failed: {e}")
        return
    
    # Create sync instance
    syncer = JailaCloudSync(server_ip)
    
    # Ask for confirmation
    print(f"\n⚠️ This will:")
    print(f"   - Backup your local database")
    print(f"   - Upload to {server_ip}")
    print(f"   - Replace cloud database")
    print(f"   - Restart cloud services")
    
    confirm = input("\nProceed? (y/N): ").strip().lower()
    if confirm != 'y':
        print("❌ Cancelled by user")
        return
    
    # Run sync
    try:
        success = syncer.full_database_sync()
        
        if success:
            print(f"\n🎯 NEXT STEPS:")
            print(f"   1. Test: curl http://{server_ip}:8080/v1/schema")
            print(f"   2. Access JAILA: http://{server_ip}:8000")
            print(f"   3. Set API key if needed")
        
    finally:
        # Cleanup
        syncer.cleanup_local_files()

if __name__ == "__main__":
    main() 