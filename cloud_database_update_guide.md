# 🚀 JAILA RAG Cloud Database Update Guide

## Situation
Du har migreret JAILA RAG til din Hetzner server, men databasen er enten tom eller skal opdateres med nye data.

## 🎯 Option 1: Upload fra Local Backup (ANBEFALET)

### Step 1: Check Current Database Status
```bash
# SSH til din server
ssh root@DIN-SERVER-IP

# Check Weaviate status
curl http://localhost:8080/v1/schema

# Count classes
curl -s http://localhost:8080/v1/schema | grep -c '"class"'
```

### Step 2: Upload Local Database Backup
```bash
# Fra din lokale maskine - upload din seneste backup
scp -r backup/weaviate_data root@DIN-SERVER-IP:/opt/jaila-rag/data/

# Eller hvis du har en compressed backup
scp backup/weaviate_backup_LATEST.tar.gz root@DIN-SERVER-IP:/root/
```

### Step 3: Restore på Serveren
```bash
# SSH til serveren
ssh root@DIN-SERVER-IP

# Stop services
cd /opt/jaila-rag
docker compose down

# Backup current (hvis der er noget)
mv data/weaviate data/weaviate_old

# Restore fra backup
cd /root
tar -xzf weaviate_backup_LATEST.tar.gz
mv weaviate_data /opt/jaila-rag/data/weaviate
chown -R 1000:1000 /opt/jaila-rag/data/weaviate

# Restart services
cd /opt/jaila-rag
docker compose up -d

# Wait og test
sleep 30
curl http://localhost:8080/v1/schema
```

## 🎯 Option 2: Fresh Upload fra Source Files

### Step 1: Upload Source Files
```bash
# Upload chunked data files til serveren
scp -r embeding-import root@DIN-SERVER-IP:/opt/jaila-rag/
scp -r chunker/lbkg/output root@DIN-SERVER-IP:/opt/jaila-rag/chunker_output/
```

### Step 2: Setup Upload Environment på Serveren
```bash
# SSH til serveren
ssh root@DIN-SERVER-IP
cd /opt/jaila-rag

# Install upload dependencies
pip3 install weaviate-client

# Create upload script
cat > cloud_upload.py << 'EOF'
#!/usr/bin/env python3
import os
import json
import weaviate
from datetime import datetime

def upload_to_cloud():
    print("🚀 JAILA RAG CLOUD DATABASE UPLOAD")
    print("=" * 50)
    
    # Connect to Weaviate
    client = weaviate.Client("http://localhost:8080")
    
    # Check connection
    if not client.is_ready():
        print("❌ Weaviate not ready!")
        return False
    
    print("✅ Connected to Weaviate")
    
    # Find upload files
    upload_dirs = [
        "embeding-import/lbkg/input",
        "chunker_output",
        "embeding-import/djv/input"
    ]
    
    total_uploaded = 0
    
    for upload_dir in upload_dirs:
        if os.path.exists(upload_dir):
            print(f"\n📁 Processing {upload_dir}...")
            
            for file in os.listdir(upload_dir):
                if file.endswith('.jsonl'):
                    filepath = os.path.join(upload_dir, file)
                    count = upload_jsonl_file(client, filepath)
                    total_uploaded += count
                    print(f"  ✅ {file}: {count} chunks")
    
    print(f"\n🎉 UPLOAD COMPLETED!")
    print(f"📊 Total uploaded: {total_uploaded} chunks")
    
    # Verify
    schema = client.schema.get()
    classes = len(schema.get('classes', []))
    print(f"📋 Database classes: {classes}")
    
    return True

def upload_jsonl_file(client, filepath):
    """Upload a JSONL file to Weaviate"""
    count = 0
    
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                chunk = json.loads(line.strip())
                
                # Determine class based on content
                class_name = determine_class_name(chunk)
                
                # Upload chunk
                client.data_object.create(
                    data_object=chunk,
                    class_name=class_name
                )
                count += 1
                
                if count % 100 == 0:
                    print(f"    Uploaded {count} chunks...")
                    
            except Exception as e:
                print(f"    ⚠️ Error uploading chunk: {e}")
    
    return count

def determine_class_name(chunk):
    """Determine Weaviate class name from chunk content"""
    content = str(chunk).lower()
    
    if 'ligningsloven' in content:
        return 'LigningslovenCurrent'
    elif 'statsskatteloven' in content:
        return 'StatsskattelovenCurrent' 
    elif 'kildeskatteloven' in content:
        return 'KildeskattelovenCurrent'
    elif 'personskatteloven' in content:
        return 'PersonskattelovenCurrent'
    elif 'jurv' in content or 'juridisk vejledning' in content:
        return 'JURVDocument'
    else:
        return 'LegalDocument'

if __name__ == "__main__":
    upload_to_cloud()
EOF

chmod +x cloud_upload.py
```

### Step 3: Run Upload
```bash
# Ensure Weaviate is running
docker compose up -d
sleep 30

# Run upload
python3 cloud_upload.py
```

## 🎯 Option 3: Incremental Updates

### Setup Incremental Update System
```bash
# På serveren - create update script
cat > incremental_update.py << 'EOF'
#!/usr/bin/env python3
import weaviate
import json
import os
from datetime import datetime

def incremental_update():
    print("🔄 INCREMENTAL DATABASE UPDATE")
    print("=" * 40)
    
    client = weaviate.Client("http://localhost:8080")
    
    if not client.is_ready():
        print("❌ Weaviate not ready!")
        return
    
    # Check for new files in uploads directory
    upload_dir = "/opt/jaila-rag/uploads"
    os.makedirs(upload_dir, exist_ok=True)
    
    for file in os.listdir(upload_dir):
        if file.endswith('.jsonl'):
            print(f"📄 Processing new file: {file}")
            filepath = os.path.join(upload_dir, file)
            
            # Upload file
            count = upload_file(client, filepath)
            print(f"✅ Uploaded {count} chunks from {file}")
            
            # Move to processed
            processed_dir = "/opt/jaila-rag/uploads/processed"
            os.makedirs(processed_dir, exist_ok=True)
            os.rename(filepath, os.path.join(processed_dir, file))
            
    print("🎉 Incremental update completed!")

def upload_file(client, filepath):
    count = 0
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                chunk = json.loads(line.strip())
                
                # Auto-detect class
                class_name = auto_detect_class(chunk)
                
                client.data_object.create(
                    data_object=chunk,
                    class_name=class_name
                )
                count += 1
            except Exception as e:
                print(f"Error: {e}")
    return count

def auto_detect_class(chunk):
    """Auto-detect appropriate Weaviate class"""
    content = str(chunk).lower()
    
    # Enhanced class detection
    if any(term in content for term in ['ligningsloven', 'ligning']):
        return 'LigningslovenCurrent'
    elif any(term in content for term in ['statsskat', 'statsskatte']):
        return 'StatsskattelovenCurrent'
    elif any(term in content for term in ['kildeskat', 'kildeskatte']):
        return 'KildeskattelovenCurrent'
    elif any(term in content for term in ['personskat', 'personskatte']):
        return 'PersonskattelovenCurrent'
    elif any(term in content for term in ['jurv', 'juridisk vejledning']):
        return 'JURVDocument'
    elif any(term in content for term in ['kursgevinst', 'kursgevinstloven']):
        return 'KursgevinstlovenCurrent'
    elif any(term in content for term in ['aktieavance', 'aktieavancebeskatning']):
        return 'AktieavancebeskatningslovenCurrent'
    else:
        return 'LegalDocument'

if __name__ == "__main__":
    incremental_update()
EOF

chmod +x incremental_update.py

# Setup cron for automatic updates
crontab -e
# Add: 0 2 * * * /opt/jaila-rag/incremental_update.py
```

## 🎯 Option 4: Remote Upload fra Windows

### Setup Remote Upload Tool
```python
# På din Windows maskine - create remote_upload.py
import paramiko
import os

def upload_to_hetzner(server_ip, local_files, remote_path="/opt/jaila-rag/uploads/"):
    """Upload files directly to Hetzner server"""
    
    print("🚀 REMOTE UPLOAD TO HETZNER")
    print("=" * 40)
    
    # SSH connection
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(server_ip, username='root')
    
    # SFTP for file transfer
    sftp = ssh.open_sftp()
    
    for local_file in local_files:
        if os.path.exists(local_file):
            filename = os.path.basename(local_file)
            remote_file = f"{remote_path}{filename}"
            
            print(f"📤 Uploading {filename}...")
            sftp.put(local_file, remote_file)
            print(f"✅ Uploaded to {remote_file}")
    
    # Trigger incremental update on server
    print("🔄 Triggering database update...")
    stdin, stdout, stderr = ssh.exec_command('cd /opt/jaila-rag && python3 incremental_update.py')
    
    # Show results
    output = stdout.read().decode()
    print("📊 Update Results:")
    print(output)
    
    sftp.close()
    ssh.close()
    
    print("🎉 Remote upload completed!")

# Usage
if __name__ == "__main__":
    server_ip = "YOUR-HETZNER-IP"
    files_to_upload = [
        "chunker/lbkg/output/new_law.jsonl",
        "chunker/DJV/output/new_jurv.jsonl"
    ]
    
    upload_to_hetzner(server_ip, files_to_upload)
```

## 🔍 Monitoring & Verification

### Database Health Check Script
```bash
# På serveren - create health_check.py
cat > health_check.py << 'EOF'
#!/usr/bin/env python3
import weaviate
import json

def health_check():
    print("🔍 DATABASE HEALTH CHECK")
    print("=" * 30)
    
    client = weaviate.Client("http://localhost:8080")
    
    if not client.is_ready():
        print("❌ Weaviate not responding!")
        return
    
    print("✅ Weaviate is healthy")
    
    # Get schema
    schema = client.schema.get()
    classes = schema.get('classes', [])
    
    print(f"\n📊 DATABASE STATS:")
    print(f"   Classes: {len(classes)}")
    
    for cls in classes:
        class_name = cls['class']
        
        # Count objects in class
        try:
            result = client.query.aggregate(class_name).with_meta_count().do()
            count = result['data']['Aggregate'][class_name][0]['meta']['count']
            print(f"   {class_name}: {count:,} documents")
        except Exception as e:
            print(f"   {class_name}: Error counting - {e}")
    
    print(f"\n🎯 SYSTEM STATUS: HEALTHY")

if __name__ == "__main__":
    health_check()
EOF

chmod +x health_check.py
```

## 🎯 ANBEFALING

**For første migration:** Brug **Option 1** (Upload Local Backup)
**For løbende opdateringer:** Brug **Option 3** (Incremental Updates)
**For ad-hoc uploads:** Brug **Option 4** (Remote Upload)

### Quick Commands:
```bash
# Health check
python3 health_check.py

# Manual upload
python3 cloud_upload.py

# Incremental update
python3 incremental_update.py

# Database stats
curl -s http://localhost:8080/v1/schema | jq '.classes[].class'
```

Din database vil være fuldt opdateret og klar til brug! 🚀 