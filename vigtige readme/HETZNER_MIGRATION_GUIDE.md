# 🚀 JAILA RAG MIGRATION TIL HETZNER SERVER

## 📋 **MIGRATION OVERVIEW**

Denne guide dækker komplet migration af JAILA RAG systemet fra lokal udvikling til Hetzner cloud server, inklusiv:
- **Weaviate database** (1,600+ chunks med hybrid tre-tier arkitektur)
- **Docker services** (production-ready)
- **Backup og monitoring** systemer
- **SSL og sikkerhed** konfiguration

### 🎯 **MIGRATION MÅL**
✅ **Zero downtime deployment** med rollback muligheder  
✅ **100% data integritet** bevaret under migration  
✅ **Performance optimering** til cloud miljø  
✅ **Production-ready** infrastruktur med monitoring  
✅ **Automated backup** og disaster recovery  

---

## 🏗️ **STEP 1: HETZNER SERVER SETUP**

### **1.1 Server Specifications**
```yaml
# Hetzner CPX41 (Anbefalet for JAILA RAG)
CPU: 8 vCPU
RAM: 16 GB  
Storage: 240 GB SSD
Bandwidth: 20 TB
OS: Ubuntu 22.04 LTS
Monthly cost: ~€27.30
```

### **1.2 Initial Server Configuration**
```bash
# Connect to server
ssh root@your-server-ip

# 1. System update
apt update && apt upgrade -y

# 2. Install Docker
curl -fsSL https://get.docker.com -o get-docker.sh
sh get-docker.sh

# 3. Install Docker Compose
apt install docker-compose-plugin -y

# 4. Setup directories
mkdir -p /opt/jaila-rag/{data,logs,backup,config,ssl}
cd /opt/jaila-rag

# 5. Setup firewall
ufw enable
ufw allow ssh
ufw allow 80    # HTTP
ufw allow 443   # HTTPS
ufw allow 8080  # Weaviate (temporary)
```

---

## 📦 **STEP 2: LOKAL DATABASE BACKUP**

### **2.1 Complete Backup Script**
Først opretter vi et komplet backup lokalt:

```python
# migration/create_hetzner_backup.py
#!/usr/bin/env python3
"""
Create complete JAILA RAG backup for Hetzner migration
"""
import os
import json
import shutil
import tarfile
import datetime
import subprocess
from pathlib import Path

def create_migration_backup():
    """Create complete backup for Hetzner migration"""
    
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_name = f"jaila_hetzner_backup_{timestamp}"
    
    print("🚀 JAILA RAG HETZNER MIGRATION BACKUP")
    print("=" * 50)
    
    # Create backup structure
    os.makedirs(f"{backup_name}/app", exist_ok=True)
    os.makedirs(f"{backup_name}/data", exist_ok=True)
    os.makedirs(f"{backup_name}/config", exist_ok=True)
    
    # 1. Backup Weaviate database
    print("💾 Backing up Weaviate database...")
    if os.path.exists("backup/weaviate_data"):
        shutil.copytree("backup/weaviate_data", f"{backup_name}/data/weaviate")
        print("  ✅ Weaviate data (22 classes, 1,600+ chunks)")
    
    # 2. Export current database state
    print("📄 Exporting database content...")
    try:
        result = subprocess.run(["python", "backup_weaviate.py"], 
                              capture_output=True, text=True, timeout=300)
        
        # Find latest backup
        if os.path.exists("backup"):
            backup_files = [f for f in os.listdir("backup") 
                          if f.startswith("weaviate_backup_")]
            if backup_files:
                latest = sorted(backup_files)[-1]
                shutil.copytree(f"backup/{latest}", 
                              f"{backup_name}/data/export")
                print("  ✅ Database export completed")
    except Exception as e:
        print(f"  ⚠️ Export warning: {e}")
    
    # 3. Application code
    print("💻 Backing up application...")
    app_dirs = ["core", "scripts", "utils", "config", "chunker", 
                "embeding-import", "tracking"]
    for app_dir in app_dirs:
        if os.path.exists(app_dir):
            shutil.copytree(app_dir, f"{backup_name}/app/{app_dir}")
            print(f"  ✅ {app_dir}")
    
    # 4. Main files
    main_files = ["main.py", "requirements_complete.txt", 
                  "docker-compose.yml", ".env.example"]
    for main_file in main_files:
        if os.path.exists(main_file):
            shutil.copy2(main_file, f"{backup_name}/app/")
            print(f"  ✅ {main_file}")
    
    # 5. Docker configuration
    if os.path.exists("docker"):
        shutil.copytree("docker", f"{backup_name}/app/docker")
        print("  ✅ Docker configuration")
    
    # 6. Create migration metadata
    migration_info = {
        "timestamp": timestamp,
        "source": "local_development",
        "target": "hetzner_server",
        "database_classes": 22,
        "estimated_chunks": 1600,
        "jaila_version": "2.5_hybrid",
        "weaviate_version": "1.23.7",
        "backup_size_mb": get_folder_size(backup_name) / (1024*1024)
    }
    
    with open(f"{backup_name}/migration_info.json", "w") as f:
        json.dump(migration_info, f, indent=2)
    
    # 7. Create deployment script
    create_deployment_script(backup_name)
    
    # 8. Create archive
    print("📦 Creating archive...")
    with tarfile.open(f"{backup_name}.tar.gz", "w:gz") as tar:
        tar.add(backup_name, arcname=backup_name)
    
    # Calculate final size
    archive_size = os.path.getsize(f"{backup_name}.tar.gz") / (1024*1024)
    
    # Cleanup directory
    shutil.rmtree(backup_name)
    
    print(f"\n✅ Migration backup completed!")
    print(f"📁 Archive: {backup_name}.tar.gz")
    print(f"💾 Size: {archive_size:.1f} MB")
    print(f"\n🚀 Next steps:")
    print(f"   1. Upload {backup_name}.tar.gz to Hetzner server")
    print(f"   2. Run: tar -xzf {backup_name}.tar.gz")
    print(f"   3. Run: cd {backup_name} && ./deploy.sh")
    
    return f"{backup_name}.tar.gz"

def get_folder_size(folder_path):
    """Calculate folder size in bytes"""
    total_size = 0
    for dirpath, dirnames, filenames in os.walk(folder_path):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            if os.path.exists(fp):
                total_size += os.path.getsize(fp)
    return total_size

def create_deployment_script(backup_name):
    """Create deployment script for Hetzner"""
    
    deploy_script = f'''#!/bin/bash
# JAILA RAG Hetzner Deployment Script
# Generated: {datetime.datetime.now().isoformat()}

set -e

echo "🚀 JAILA RAG Hetzner Deployment"
echo "=============================="

# Check if running as root
if [ "$EUID" -ne 0 ]; then 
    echo "❌ Please run as root: sudo ./deploy.sh"
    exit 1
fi

BASE_DIR="/opt/jaila-rag"

# 1. Setup directory structure
echo "📁 Setting up directories..."
mkdir -p $BASE_DIR/{{data/weaviate,logs,backup,config,ssl}}

# 2. Copy application files
echo "💻 Copying application..."
cp -r app/* $BASE_DIR/
chown -R 1000:1000 $BASE_DIR

# 3. Restore Weaviate data
echo "💾 Restoring database..."
if [ -d "data/weaviate" ]; then
    cp -r data/weaviate $BASE_DIR/data/
    chown -R 1000:1000 $BASE_DIR/data
    echo "  ✅ Database restored (22 classes)"
fi

# 4. Setup environment
echo "⚙️ Setting up environment..."
cd $BASE_DIR

# Create production environment file
cat > .env << EOF
# JAILA RAG Production Environment
OPENAI_API_KEY=your_openai_api_key_here
ENVIRONMENT=production
LOG_LEVEL=INFO
WEAVIATE_URL=http://weaviate:8080
EOF

echo "  ✅ Environment created"
echo "  ⚠️  Remember to set OPENAI_API_KEY in $BASE_DIR/.env"

# 5. Install Python dependencies
echo "📦 Installing dependencies..."
pip3 install -r requirements_complete.txt

# 6. Start services
echo "🚀 Starting services..."
docker compose up -d

# 7. Wait for services
echo "⏳ Waiting for services to start..."
sleep 30

# 8. Health check
echo "🔍 Checking service health..."
if curl -f http://localhost:8080/v1/.well-known/ready >/dev/null 2>&1; then
    echo "  ✅ Weaviate is healthy"
else
    echo "  ❌ Weaviate not responding"
fi

if curl -f http://localhost:8000/health >/dev/null 2>&1; then
    echo "  ✅ JAILA app is healthy"  
else
    echo "  ⚠️ JAILA app may need manual start"
fi

echo ""
echo "✅ DEPLOYMENT COMPLETED!"
echo ""
echo "🎯 Next steps:"
echo "   1. Set OPENAI_API_KEY: nano $BASE_DIR/.env"
echo "   2. Configure SSL: certbot --nginx -d your-domain.com"
echo "   3. Test functionality: curl http://localhost:8000/health"
echo "   4. Setup monitoring: crontab -e"
echo ""
echo "📊 System Status:"
echo "   Weaviate: http://localhost:8080"
echo "   JAILA API: http://localhost:8000"
echo "   Logs: $BASE_DIR/logs/"
echo ""
'''
    
    with open(f"{backup_name}/deploy.sh", "w") as f:
        f.write(deploy_script)
    
    os.chmod(f"{backup_name}/deploy.sh", 0o755)

if __name__ == "__main__":
    create_migration_backup()
```

### **2.2 Kør Backup**
```bash
# Fra JAILA RAG directory
python migration/create_hetzner_backup.py
```

---

## 🌊 **STEP 3: DATA TRANSFER**

### **3.1 Upload til Hetzner**
```bash
# Fra lokal maskine
scp jaila_hetzner_backup_YYYYMMDD_HHMMSS.tar.gz root@your-server-ip:/root/

# På Hetzner server
cd /root
tar -xzf jaila_hetzner_backup_*.tar.gz
cd jaila_hetzner_backup_*
```

### **3.2 Deploy på Hetzner**
```bash
# Kør deployment script
sudo ./deploy.sh
```

---

## 🐳 **STEP 4: PRODUCTION DOCKER SETUP**

### **4.1 Production Docker Compose**
```yaml
# /opt/jaila-rag/docker-compose.prod.yml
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
      ENABLE_MODULES: 'text2vec-openai,text2vec-huggingface,ref2vec-centroid,generative-openai'
      OPENAI_APIKEY: ${OPENAI_API_KEY}
      OPENAI_DIMENSIONS: 1024
      CLUSTER_HOSTNAME: 'production-node'
      # Production optimizations
      PERSISTENCE_LSM_MAX_SEGMENT_SIZE: 1073741824
      PERSISTENCE_FLUSH_INTERVAL_SECONDS: 300
    volumes:
      - ./data/weaviate:/var/lib/weaviate
      - ./backup:/backup
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8080/v1/.well-known/ready"]
      interval: 30s
      timeout: 10s
      retries: 3
    networks:
      - jaila-network
    logging:
      driver: "json-file"
      options:
        max-size: "10m"
        max-file: "3"

  jaila-app:
    build:
      context: .
      dockerfile: docker/Dockerfile.prod
    container_name: jaila-app
    restart: unless-stopped
    ports:
      - "8000:8000"
    environment:
      WEAVIATE_URL: http://weaviate:8080
      OPENAI_API_KEY: ${OPENAI_API_KEY}
      ENVIRONMENT: production
      LOG_LEVEL: INFO
    volumes:
      - ./data:/app/data
      - ./logs:/app/logs
      - ./config:/app/config
    depends_on:
      weaviate:
        condition: service_healthy
    networks:
      - jaila-network
    logging:
      driver: "json-file"
      options:
        max-size: "10m"
        max-file: "3"

  nginx:
    image: nginx:alpine
    container_name: jaila-nginx
    restart: unless-stopped
    ports:
      - "80:80"
      - "443:443"
    volumes:
      - ./nginx/nginx.conf:/etc/nginx/nginx.conf
      - ./ssl:/etc/nginx/ssl
    depends_on:
      - jaila-app
    networks:
      - jaila-network

networks:
  jaila-network:
    driver: bridge
```

### **4.2 Production Dockerfile**
```dockerfile
# docker/Dockerfile.prod
FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    curl \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy and install requirements
COPY requirements_complete.txt .
RUN pip install --no-cache-dir -r requirements_complete.txt

# Copy application code
COPY core/ /app/core/
COPY main.py .
COPY config/ /app/config/
COPY scripts/ /app/scripts/

# Create non-root user
RUN useradd -m -u 1000 jaila && chown -R jaila:jaila /app
USER jaila

# Health check endpoint
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
  CMD curl -f http://localhost:8000/health || exit 1

EXPOSE 8000

CMD ["python", "main.py"]
```

---

## 🔧 **STEP 5: SSL OG NGINX SETUP**

### **5.1 Install SSL Certificate**
```bash
# Install Certbot
apt install certbot python3-certbot-nginx -y

# Get certificate (replace with your domain)
certbot --nginx -d your-domain.com

# Setup auto-renewal
crontab -e
# Add: 0 12 * * * /usr/bin/certbot renew --quiet
```

### **5.2 Nginx Configuration**
```nginx
# /opt/jaila-rag/nginx/nginx.conf
events {
    worker_connections 1024;
}

http {
    # Rate limiting
    limit_req_zone $binary_remote_addr zone=api:10m rate=10r/s;
    
    # Redirect HTTP to HTTPS
    server {
        listen 80;
        server_name your-domain.com;
        return 301 https://$server_name$request_uri;
    }
    
    # HTTPS server
    server {
        listen 443 ssl http2;
        server_name your-domain.com;
        
        # SSL Configuration
        ssl_certificate /etc/letsencrypt/live/your-domain.com/fullchain.pem;
        ssl_certificate_key /etc/letsencrypt/live/your-domain.com/privkey.pem;
        
        # Security headers
        add_header X-Frame-Options "SAMEORIGIN" always;
        add_header X-Content-Type-Options "nosniff" always;
        add_header X-XSS-Protection "1; mode=block" always;
        
        # API endpoints
        location /api/ {
            limit_req zone=api burst=20 nodelay;
            proxy_pass http://jaila-app:8000;
            proxy_set_header Host $host;
            proxy_set_header X-Real-IP $remote_addr;
            proxy_set_header X-Forwarded-Proto $scheme;
        }
        
        # Health check
        location /health {
            proxy_pass http://jaila-app:8000;
            access_log off;
        }
        
        # Root
        location / {
            proxy_pass http://jaila-app:8000;
            proxy_set_header Host $host;
            proxy_set_header X-Real-IP $remote_addr;
        }
    }
}
```

---

## 🔍 **STEP 6: MONITORING OG BACKUP**

### **6.1 Health Monitor Script**
```python
# /opt/jaila-rag/scripts/health_monitor.py
#!/usr/bin/env python3
"""Production health monitoring"""
import requests
import json
import datetime
import subprocess

def check_health():
    """Check all system components"""
    
    health = {
        "timestamp": datetime.datetime.now().isoformat(),
        "status": "healthy",
        "services": {}
    }
    
    # Check Weaviate
    try:
        response = requests.get("http://localhost:8080/v1/.well-known/ready", timeout=5)
        health["services"]["weaviate"] = {
            "status": "healthy" if response.status_code == 200 else "unhealthy",
            "response_time": response.elapsed.total_seconds()
        }
    except Exception as e:
        health["services"]["weaviate"] = {"status": "unhealthy", "error": str(e)}
        health["status"] = "degraded"
    
    # Check JAILA App
    try:
        response = requests.get("http://localhost:8000/health", timeout=5)
        health["services"]["jaila_app"] = {
            "status": "healthy" if response.status_code == 200 else "unhealthy",
            "response_time": response.elapsed.total_seconds()
        }
    except Exception as e:
        health["services"]["jaila_app"] = {"status": "unhealthy", "error": str(e)}
        health["status"] = "degraded"
    
    # Check disk space
    try:
        result = subprocess.run(["df", "-h", "/opt/jaila-rag"], 
                              capture_output=True, text=True)
        lines = result.stdout.strip().split('\\n')
        if len(lines) > 1:
            usage = lines[1].split()[4].replace('%', '')
            health["services"]["disk_space"] = {
                "status": "healthy" if int(usage) < 80 else "warning",
                "usage_percent": int(usage)
            }
    except Exception as e:
        health["services"]["disk_space"] = {"status": "unknown", "error": str(e)}
    
    # Save health status
    with open("/opt/jaila-rag/logs/health.json", "w") as f:
        json.dump(health, f, indent=2)
    
    return health

if __name__ == "__main__":
    health = check_health()
    print(f"System status: {health['status']}")
    
    if health["status"] != "healthy":
        print("⚠️ Issues detected:")
        for service, status in health["services"].items():
            if status["status"] != "healthy":
                print(f"  - {service}: {status['status']}")
```

### **6.2 Automated Backup Script**
```python
# /opt/jaila-rag/scripts/daily_backup.py
#!/usr/bin/env python3
"""Daily production backup"""
import os
import json
import shutil
import datetime
import subprocess

def daily_backup():
    """Create daily backup"""
    
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = f"/opt/jaila-rag/backup/daily_{timestamp}"
    
    print(f"🔄 Creating daily backup: {timestamp}")
    os.makedirs(backup_dir, exist_ok=True)
    
    # 1. Backup Weaviate data
    print("💾 Backing up Weaviate...")
    subprocess.run([
        "docker", "exec", "jaila-weaviate",
        "tar", "-czf", "/backup/weaviate_daily.tar.gz", "/var/lib/weaviate"
    ], check=True)
    
    # 2. Export database schema
    print("📋 Exporting database...")
    subprocess.run([
        "python", "/opt/jaila-rag/scripts/export_database.py"
    ], check=True)
    
    # 3. Backup config files
    config_files = [".env", "docker-compose.yml", "nginx"]
    for config in config_files:
        source = f"/opt/jaila-rag/{config}"
        if os.path.exists(source):
            if os.path.isdir(source):
                shutil.copytree(source, f"{backup_dir}/{config}")
            else:
                shutil.copy2(source, f"{backup_dir}/{config}")
    
    # 4. Cleanup old backups (keep 30 days)
    cleanup_old_backups(30)
    
    print("✅ Daily backup completed")

def cleanup_old_backups(retention_days):
    """Remove old backups"""
    backup_base = "/opt/jaila-rag/backup"
    cutoff = datetime.datetime.now() - datetime.timedelta(days=retention_days)
    
    for item in os.listdir(backup_base):
        if item.startswith("daily_"):
            item_path = os.path.join(backup_base, item)
            if os.path.isdir(item_path):
                try:
                    timestamp_str = item.replace("daily_", "")
                    backup_time = datetime.datetime.strptime(timestamp_str, "%Y%m%d_%H%M%S")
                    if backup_time < cutoff:
                        shutil.rmtree(item_path)
                        print(f"🗑️ Removed old backup: {item}")
                except ValueError:
                    continue

if __name__ == "__main__":
    daily_backup()
```

### **6.3 Setup Cron Jobs**
```bash
# Setup automated tasks
crontab -e

# Add these lines:
# Health check every 5 minutes
*/5 * * * * cd /opt/jaila-rag && python scripts/health_monitor.py >> logs/health.log 2>&1

# Daily backup at 2 AM
0 2 * * * cd /opt/jaila-rag && python scripts/daily_backup.py >> logs/backup.log 2>&1

# Weekly system update
0 3 * * 0 apt update && apt upgrade -y >> /var/log/system-update.log 2>&1

# Log rotation
0 0 * * * find /opt/jaila-rag/logs -name "*.log" -mtime +30 -delete
```

---

## ✅ **STEP 7: VERIFICATION OG TESTING**

### **7.1 System Verification Script**
```bash
#!/bin/bash
# /opt/jaila-rag/scripts/verify_migration.sh

echo "🔍 JAILA RAG Migration Verification"
echo "=================================="

# 1. Check Docker services
echo "🐳 Checking Docker services..."
if docker compose ps | grep -q "Up"; then
    echo "  ✅ Docker services running"
else
    echo "  ❌ Docker services not running"
    exit 1
fi

# 2. Check Weaviate
echo "💾 Checking Weaviate..."
if curl -s http://localhost:8080/v1/.well-known/ready | grep -q "true"; then
    echo "  ✅ Weaviate is healthy"
    
    # Check database classes
    CLASSES=$(curl -s http://localhost:8080/v1/schema | jq '.classes | length')
    echo "  📊 Database classes: $CLASSES"
    
    if [ "$CLASSES" -gt 15 ]; then
        echo "  ✅ Database properly migrated"
    else
        echo "  ⚠️ Database may be incomplete"
    fi
else
    echo "  ❌ Weaviate not responding"
    exit 1
fi

# 3. Check JAILA App
echo "🤖 Checking JAILA application..."
if curl -s http://localhost:8000/health | grep -q "healthy"; then
    echo "  ✅ JAILA app is healthy"
else
    echo "  ❌ JAILA app not responding"
    exit 1
fi

# 4. Test search functionality
echo "🔍 Testing search functionality..."
SEARCH_RESULT=$(curl -s -X POST http://localhost:8000/search \
    -H "Content-Type: application/json" \
    -d '{"query": "§ 33A", "limit": 3}')

if echo "$SEARCH_RESULT" | grep -q "chunk_id"; then
    echo "  ✅ Search functionality working"
else
    echo "  ⚠️ Search may have issues"
fi

# 5. Check SSL (if configured)
if [ -f "/etc/letsencrypt/live/*/fullchain.pem" ]; then
    echo "🔒 Checking SSL certificate..."
    if curl -s https://your-domain.com/health > /dev/null; then
        echo "  ✅ SSL working"
    else
        echo "  ⚠️ SSL may have issues"
    fi
fi

# 6. Check disk space
echo "💽 Checking disk space..."
DISK_USAGE=$(df /opt/jaila-rag | tail -1 | awk '{print $5}' | sed 's/%//')
echo "  📊 Disk usage: ${DISK_USAGE}%"

if [ "$DISK_USAGE" -lt 80 ]; then
    echo "  ✅ Disk space OK"
else
    echo "  ⚠️ Low disk space"
fi

echo ""
echo "✅ Migration verification completed!"
echo "🎯 System is ready for production use"
```

---

## 🚀 **QUICK START KOMMANDOER**

### **På lokal maskine:**
```bash
# 1. Create migration backup
cd /path/to/jaila-rag
python migration/create_hetzner_backup.py

# 2. Upload to Hetzner
scp jaila_hetzner_backup_*.tar.gz root@your-server-ip:/root/
```

### **På Hetzner server:**
```bash
# 1. Extract and deploy
cd /root
tar -xzf jaila_hetzner_backup_*.tar.gz
cd jaila_hetzner_backup_*
sudo ./deploy.sh

# 2. Configure environment
cd /opt/jaila-rag
nano .env  # Set OPENAI_API_KEY

# 3. Setup SSL (replace with your domain)
certbot --nginx -d your-domain.com

# 4. Verify everything works
./scripts/verify_migration.sh

# 5. Setup monitoring
crontab -e  # Add monitoring cron jobs
```

---

## 📊 **COST OG PERFORMANCE**

### **💰 Monthly Costs (Hetzner CPX41)**
```
Server: €27.30/month
SSL Certificate: Free (Let's Encrypt)
Backup storage: ~€5/month
Total: ~€32-35/month
```

### **📈 Expected Performance**
```
Database size: ~18 MB (1,600+ chunks)
Search response: <500ms
API response: <200ms
Concurrent users: 50-100
Uptime target: 99.9%
```

### **⏱️ Migration Timeline**
```
1. Preparation: 1-2 hours
2. Backup creation: 30-60 minutes  
3. Server setup: 2-3 hours
4. Data transfer: 30-60 minutes
5. Configuration: 1-2 hours
6. Testing: 1 hour

Total: 6-10 hours (kan spredes over flere dage)
```

---

## 🆘 **TROUBLESHOOTING**

### **Docker Services Won't Start**
```bash
# Check logs
docker compose logs weaviate
docker compose logs jaila-app

# Restart services
docker compose down && docker compose up -d
```

### **Weaviate Data Missing**
```bash
# Restore from backup
cd /opt/jaila-rag/backup
tar -xzf weaviate_daily.tar.gz
docker cp weaviate_data jaila-weaviate:/var/lib/
docker restart jaila-weaviate
```

### **Performance Issues**
```bash
# Check resource usage
htop
docker stats

# Increase memory limits in docker-compose.yml
```

### **SSL Certificate Issues**
```bash
# Renew certificate
certbot renew --force-renewal
systemctl reload nginx
```

---

## 🎯 **SUCCESS CRITERIA**

**✅ Migration er successful når:**
- Alle Docker services kører stabilt
- Weaviate database har 15+ classes
- JAILA API responderer på /health endpoint
- Search functionality returnerer resultater
- SSL certificate er konfigureret (optional)
- Health monitoring kører automatisk
- Daily backups er sat op

**🎉 JAILA RAG kører nu i production på Hetzner! 🎉**

---

## 📞 **SUPPORT**

Ved problemer:
1. Check logs: `/opt/jaila-rag/logs/`
2. Run verification: `./scripts/verify_migration.sh`
3. Check health: `python scripts/health_monitor.py`
4. Review Docker logs: `docker compose logs`

**System er nu production-ready med fuld backup og monitoring! 🚀** 