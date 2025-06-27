# 🚀 JAILA RAG MIGRATION TIL HETZNER SERVER

## 📋 MIGRATION OVERVIEW

Komplet guide til at flytte JAILA RAG systemet fra lokal udvikling til Hetzner cloud server.

### 🎯 MÅL
- ✅ Zero downtime deployment
- ✅ 100% data integritet bevaret  
- ✅ Production-ready infrastruktur
- ✅ Automated backup og monitoring

---

## 🏗️ STEP 1: HETZNER SERVER SETUP

### Server Specifications (Anbefalet)
```
Hetzner CPX41:
- 8 vCPU
- 16 GB RAM  
- 240 GB SSD
- 20 TB bandwidth
- Ubuntu 22.04 LTS
- ~€27.30/måned
```

### Initial Setup
```bash
# Connect to server
ssh root@your-server-ip

# Update system
apt update && apt upgrade -y

# Install Docker
curl -fsSL https://get.docker.com -o get-docker.sh
sh get-docker.sh

# Install Docker Compose
apt install docker-compose-plugin -y

# Setup directories
mkdir -p /opt/jaila-rag/{data,logs,backup,config}

# Setup firewall
ufw enable
ufw allow ssh
ufw allow 80    # HTTP
ufw allow 443   # HTTPS
```

---

## 📦 STEP 2: LOKAL BACKUP

### Backup Script
Opret denne fil: `migration/create_hetzner_backup.py`

```python
#!/usr/bin/env python3
import os
import shutil
import tarfile
import datetime
import json

def create_migration_backup():
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_name = f"jaila_hetzner_backup_{timestamp}"
    
    print("🚀 Creating Hetzner migration backup...")
    
    # Create backup structure
    os.makedirs(f"{backup_name}/app", exist_ok=True)
    os.makedirs(f"{backup_name}/data", exist_ok=True)
    
    # 1. Backup Weaviate database
    if os.path.exists("backup/weaviate_data"):
        shutil.copytree("backup/weaviate_data", f"{backup_name}/data/weaviate")
        print("✅ Weaviate data backed up")
    
    # 2. Application code
    app_dirs = ["core", "scripts", "config", "chunker", "embeding-import"]
    for app_dir in app_dirs:
        if os.path.exists(app_dir):
            shutil.copytree(app_dir, f"{backup_name}/app/{app_dir}")
            print(f"✅ {app_dir}")
    
    # 3. Main files
    main_files = ["main.py", "requirements_complete.txt", "docker-compose.yml"]
    for main_file in main_files:
        if os.path.exists(main_file):
            shutil.copy2(main_file, f"{backup_name}/app/")
    
    # 4. Docker config
    if os.path.exists("docker"):
        shutil.copytree("docker", f"{backup_name}/app/docker")
    
    # 5. Create deployment script
    deploy_script = '''#!/bin/bash
set -e
echo "🚀 Deploying JAILA RAG to Hetzner..."

BASE_DIR="/opt/jaila-rag"

# Copy application
cp -r app/* $BASE_DIR/
chown -R 1000:1000 $BASE_DIR

# Restore database
if [ -d "data/weaviate" ]; then
    cp -r data/weaviate $BASE_DIR/data/
    chown -R 1000:1000 $BASE_DIR/data
fi

# Setup environment
cd $BASE_DIR
cat > .env << EOF
OPENAI_API_KEY=your_openai_api_key_here
ENVIRONMENT=production
WEAVIATE_URL=http://weaviate:8080
EOF

# Install dependencies
pip3 install -r requirements_complete.txt

# Start services
docker compose up -d

echo "✅ Deployment completed!"
echo "⚠️  Remember to set OPENAI_API_KEY in $BASE_DIR/.env"
'''
    
    with open(f"{backup_name}/deploy.sh", "w") as f:
        f.write(deploy_script)
    os.chmod(f"{backup_name}/deploy.sh", 0o755)
    
    # 6. Create archive
    with tarfile.open(f"{backup_name}.tar.gz", "w:gz") as tar:
        tar.add(backup_name, arcname=backup_name)
    
    shutil.rmtree(backup_name)
    
    print(f"✅ Backup created: {backup_name}.tar.gz")
    return f"{backup_name}.tar.gz"

if __name__ == "__main__":
    create_migration_backup()
```

### Kør Backup
```bash
cd /path/to/jaila-rag
python migration/create_hetzner_backup.py
```

---

## 🌊 STEP 3: UPLOAD OG DEPLOY

### Upload til Hetzner
```bash
# Fra lokal maskine
scp jaila_hetzner_backup_*.tar.gz root@your-server-ip:/root/
```

### Deploy på Server
```bash
# På Hetzner server
cd /root
tar -xzf jaila_hetzner_backup_*.tar.gz
cd jaila_hetzner_backup_*
sudo ./deploy.sh
```

---

## 🐳 STEP 4: PRODUCTION DOCKER SETUP

### Production Docker Compose
Opret: `/opt/jaila-rag/docker-compose.prod.yml`

```yaml
version: '3.8'

services:
  weaviate:
    image: semitechnologies/weaviate:1.23.7
    container_name: jaila-weaviate
    restart: unless-stopped
    ports:
      - "8080:8080"
    environment:
      QUERY_DEFAULTS_LIMIT: 25
      AUTHENTICATION_ANONYMOUS_ACCESS_ENABLED: 'true'
      PERSISTENCE_DATA_PATH: '/var/lib/weaviate'
      DEFAULT_VECTORIZER_MODULE: 'text2vec-openai'
      ENABLE_MODULES: 'text2vec-openai,generative-openai'
      OPENAI_APIKEY: ${OPENAI_API_KEY}
      OPENAI_DIMENSIONS: 1024
    volumes:
      - ./data/weaviate:/var/lib/weaviate
      - ./backup:/backup
    networks:
      - jaila-network

  jaila-app:
    image: python:3.11-slim
    container_name: jaila-app
    restart: unless-stopped
    ports:
      - "8000:8000"
    environment:
      WEAVIATE_URL: http://weaviate:8080
      OPENAI_API_KEY: ${OPENAI_API_KEY}
    volumes:
      - ./:/app
    working_dir: /app
    command: python main.py
    depends_on:
      - weaviate
    networks:
      - jaila-network

networks:
  jaila-network:
    driver: bridge
```

---

## 🔧 STEP 5: SSL SETUP (OPTIONAL)

### Install SSL Certificate
```bash
# Install Certbot
apt install certbot python3-certbot-nginx -y

# Get certificate (replace med din domain)
certbot --nginx -d your-domain.com

# Auto-renewal
crontab -e
# Tilføj: 0 12 * * * /usr/bin/certbot renew --quiet
```

---

## 🔍 STEP 6: MONITORING SETUP

### Health Monitor Script
Opret: `/opt/jaila-rag/scripts/health_check.py`

```python
#!/usr/bin/env python3
import requests
import json
import datetime

def check_health():
    health = {
        "timestamp": datetime.datetime.now().isoformat(),
        "status": "healthy",
        "services": {}
    }
    
    # Check Weaviate
    try:
        response = requests.get("http://localhost:8080/v1/.well-known/ready", timeout=5)
        health["services"]["weaviate"] = {
            "status": "healthy" if response.status_code == 200 else "unhealthy"
        }
    except:
        health["services"]["weaviate"] = {"status": "unhealthy"}
        health["status"] = "degraded"
    
    # Check JAILA App
    try:
        response = requests.get("http://localhost:8000/health", timeout=5)
        health["services"]["jaila_app"] = {
            "status": "healthy" if response.status_code == 200 else "unhealthy"
        }
    except:
        health["services"]["jaila_app"] = {"status": "unhealthy"}
        health["status"] = "degraded"
    
    print(f"System status: {health['status']}")
    return health

if __name__ == "__main__":
    check_health()
```

### Backup Script
Opret: `/opt/jaila-rag/scripts/daily_backup.py`

```python
#!/usr/bin/env python3
import os
import subprocess
import datetime

def daily_backup():
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    print(f"🔄 Creating backup: {timestamp}")
    
    # Backup Weaviate data
    subprocess.run([
        "docker", "exec", "jaila-weaviate",
        "tar", "-czf", f"/backup/weaviate_{timestamp}.tar.gz", "/var/lib/weaviate"
    ])
    
    print("✅ Backup completed")

if __name__ == "__main__":
    daily_backup()
```

### Setup Cron Jobs
```bash
crontab -e

# Tilføj disse linjer:
# Health check hver 5. minut
*/5 * * * * cd /opt/jaila-rag && python scripts/health_check.py

# Daily backup kl. 02:00
0 2 * * * cd /opt/jaila-rag && python scripts/daily_backup.py
```

---

## ✅ STEP 7: VERIFICATION

### Verification Script
Opret: `/opt/jaila-rag/scripts/verify_system.sh`

```bash
#!/bin/bash
echo "🔍 Verifying JAILA RAG system..."

# Check Docker services
if docker compose ps | grep -q "Up"; then
    echo "✅ Docker services running"
else
    echo "❌ Docker services not running"
    exit 1
fi

# Check Weaviate
if curl -s http://localhost:8080/v1/.well-known/ready | grep -q "true"; then
    echo "✅ Weaviate healthy"
else
    echo "❌ Weaviate not responding"
    exit 1
fi

# Check JAILA App
if curl -s http://localhost:8000/health > /dev/null 2>&1; then
    echo "✅ JAILA app healthy"
else
    echo "❌ JAILA app not responding"
    exit 1
fi

echo "✅ System verification completed!"
```

---

## 🚀 QUICK START KOMMANDOER

### På lokal maskine:
```bash
# 1. Create backup
python migration/create_hetzner_backup.py

# 2. Upload
scp jaila_hetzner_backup_*.tar.gz root@your-server-ip:/root/
```

### På Hetzner server:
```bash
# 1. Deploy
tar -xzf jaila_hetzner_backup_*.tar.gz
cd jaila_hetzner_backup_*
sudo ./deploy.sh

# 2. Configure
cd /opt/jaila-rag
nano .env  # Set OPENAI_API_KEY

# 3. Verify
./scripts/verify_system.sh

# 4. Setup monitoring
crontab -e  # Add monitoring jobs
```

---

## 📊 MIGRATION SUCCESS

**✅ System er ready når:**
- Docker services kører
- Weaviate responderer på port 8080
- JAILA app responderer på port 8000  
- Database indeholder 15+ classes
- Search functionality virker

**🎉 JAILA RAG kører nu i production på Hetzner! 🎉**

### Månedlige costs: ~€32-35
### Performance: <500ms search response
### Uptime target: 99.9%

**System er nu production-ready! 🚀** 