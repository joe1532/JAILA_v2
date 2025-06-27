# 🚀 JAILA RAG MIGRATION TIL HETZNER SERVER

## 📋 **MIGRATION OVERVIEW**

Denne guide dækker komplet migration af JAILA RAG systemet fra lokal udvikling til Hetzner cloud server, inklusiv Weaviate database, Docker services, og produktionskonfiguration.

### 🎯 **MIGRATION MÅL**
- **100% funktionalitet bevaret** på Hetzner server
- **Zero downtime deployment** med proper backup
- **Skalerbar infrastruktur** til production workloads
- **Sikker data migration** med rollback muligheder
- **Optimeret performance** til cloud miljø

---

## 🏗️ **INFRASTRUKTUR SETUP**

### **Step 1: Hetzner Server Setup**

#### **1.1 Server Specifications (Anbefaling)**
```yaml
# Hetzner CPX41 (Anbefalet)
CPU: 8 vCPU
RAM: 16 GB
Storage: 240 GB SSD
Bandwidth: 20 TB
OS: Ubuntu 22.04 LTS
```

#### **1.2 Initial Server Configuration**
```bash
# 1. Opdater system
sudo apt update && sudo apt upgrade -y

# 2. Installer Docker
curl -fsSL https://get.docker.com -o get-docker.sh
sudo sh get-docker.sh
sudo usermod -aG docker $USER

# 3. Installer Docker Compose
sudo apt install docker-compose-plugin -y

# 4. Setup firewall
sudo ufw enable
sudo ufw allow ssh
sudo ufw allow 8080  # Weaviate
sudo ufw allow 8000  # API
sudo ufw allow 8501  # Streamlit
sudo ufw allow 80    # HTTP
sudo ufw allow 443   # HTTPS

# 5. Opret directories
mkdir -p /opt/jaila-rag/{data,logs,backup,config}
cd /opt/jaila-rag
```

### **Step 2: Docker Production Setup**

#### **2.1 Production Docker Compose**
```yaml
# docker-compose.prod.yml
version: '3.8'

services:
  # Weaviate vector database
  weaviate:
    image: semitechnologies/weaviate:1.23.7
    container_name: jaila-weaviate
    ports:
      - "8080:8080"
    restart: unless-stopped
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
      - weaviate_data:/var/lib/weaviate
      - ./backup:/backup
      - /etc/localtime:/etc/localtime:ro
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8080/v1/.well-known/ready"]
      interval: 30s
      timeout: 10s
      retries: 3
      start_period: 40s
    networks:
      - jaila-network
    logging:
      driver: "json-file"
      options:
        max-size: "10m"
        max-file: "3"

  # JAILA RAG Application
  jaila-app:
    build:
      context: .
      dockerfile: docker/Dockerfile.prod
    container_name: jaila-app
    ports:
      - "8000:8000"
    restart: unless-stopped
    environment:
      WEAVIATE_URL: http://weaviate:8080
      OPENAI_API_KEY: ${OPENAI_API_KEY}
      ENVIRONMENT: production
      LOG_LEVEL: INFO
    volumes:
      - ./data:/app/data
      - ./logs:/app/logs
      - ./config:/app/config
      - /etc/localtime:/etc/localtime:ro
    depends_on:
      weaviate:
        condition: service_healthy
    networks:
      - jaila-network
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 3
    logging:
      driver: "json-file"
      options:
        max-size: "10m"
        max-file: "3"

  # Nginx Reverse Proxy
  nginx:
    image: nginx:alpine
    container_name: jaila-nginx
    ports:
      - "80:80"
      - "443:443"
    restart: unless-stopped
    volumes:
      - ./nginx/nginx.conf:/etc/nginx/nginx.conf
      - ./nginx/ssl:/etc/nginx/ssl
      - /etc/localtime:/etc/localtime:ro
    depends_on:
      - jaila-app
    networks:
      - jaila-network
    logging:
      driver: "json-file"
      options:
        max-size: "5m"
        max-file: "3"

  # Backup service
  backup:
    build:
      context: .
      dockerfile: docker/Dockerfile.backup
    container_name: jaila-backup
    restart: unless-stopped
    environment:
      WEAVIATE_URL: http://weaviate:8080
      BACKUP_SCHEDULE: "0 2 * * *"  # Daily at 2 AM
      BACKUP_RETENTION_DAYS: 30
    volumes:
      - ./backup:/backup
      - weaviate_data:/data:ro
      - /etc/localtime:/etc/localtime:ro
    depends_on:
      - weaviate
    networks:
      - jaila-network

volumes:
  weaviate_data:
    driver: local
    driver_opts:
      type: none
      o: bind
      device: /opt/jaila-rag/data/weaviate

networks:
  jaila-network:
    driver: bridge
    ipam:
      config:
        - subnet: 172.20.0.0/16
```

#### **2.2 Production Dockerfile**
```dockerfile
# docker/Dockerfile.prod
FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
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

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
  CMD curl -f http://localhost:8000/health || exit 1

# Expose port
EXPOSE 8000

# Run application
CMD ["python", "main.py"]
```

---

## 📦 **DATA MIGRATION STRATEGI**

### **Step 3: Lokal Database Backup**

#### **3.1 Komplet Backup Script**
```python
# migration/backup_for_hetzner.py
#!/usr/bin/env python3
"""
Complete JAILA RAG backup for Hetzner migration
"""
import os
import json
import shutil
import datetime
import subprocess
from pathlib import Path

def create_migration_backup():
    """Create complete backup for Hetzner migration"""
    
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = f"hetzner_migration_backup_{timestamp}"
    
    print("🚀 Creating Hetzner Migration Backup...")
    print("=" * 50)
    
    # Create backup structure
    os.makedirs(f"{backup_dir}/weaviate", exist_ok=True)
    os.makedirs(f"{backup_dir}/config", exist_ok=True)
    os.makedirs(f"{backup_dir}/data", exist_ok=True)
    os.makedirs(f"{backup_dir}/logs", exist_ok=True)
    
    # 1. Backup Weaviate database
    print("📄 Backing up Weaviate database...")
    if os.path.exists("backup/weaviate_data"):
        shutil.copytree("backup/weaviate_data", f"{backup_dir}/weaviate/data")
        print("  ✅ Weaviate data backed up")
    
    # 2. Export database schema and documents
    print("🗂️ Exporting database content...")
    try:
        subprocess.run([
            "python", "backup_weaviate.py"
        ], check=True)
        
        # Find latest backup
        backup_files = [f for f in os.listdir("backup") if f.startswith("weaviate_backup_")]
        if backup_files:
            latest_backup = sorted(backup_files)[-1]
            shutil.copytree(f"backup/{latest_backup}", f"{backup_dir}/weaviate/export")
            print("  ✅ Database content exported")
        
    except subprocess.CalledProcessError as e:
        print(f"  ⚠️ Database export failed: {e}")
    
    # 3. Backup configuration files
    print("⚙️ Backing up configuration...")
    config_files = ["config", "docker", ".env.example"]
    for config_file in config_files:
        if os.path.exists(config_file):
            if os.path.isdir(config_file):
                shutil.copytree(config_file, f"{backup_dir}/{config_file}")
            else:
                shutil.copy2(config_file, f"{backup_dir}/")
            print(f"  ✅ {config_file} backed up")
    
    # 4. Backup application code
    print("💻 Backing up application code...")
    code_dirs = ["core", "scripts", "utils", "embeding-import", "chunker"]
    for code_dir in code_dirs:
        if os.path.exists(code_dir):
            shutil.copytree(code_dir, f"{backup_dir}/{code_dir}")
            print(f"  ✅ {code_dir} backed up")
    
    # 5. Backup main files
    main_files = ["main.py", "requirements_complete.txt", "docker-compose.yml"]
    for main_file in main_files:
        if os.path.exists(main_file):
            shutil.copy2(main_file, f"{backup_dir}/")
            print(f"  ✅ {main_file} backed up")
    
    # 6. Create migration info
    migration_info = {
        "timestamp": timestamp,
        "source": "local_development",
        "target": "hetzner_server",
        "backup_size_mb": get_folder_size(backup_dir) / (1024*1024),
        "instructions": "Use deploy_to_hetzner.py to deploy this backup"
    }
    
    with open(f"{backup_dir}/migration_info.json", "w") as f:
        json.dump(migration_info, f, indent=2)
    
    # 7. Create archive
    print("📦 Creating archive...")
    shutil.make_archive(backup_dir, 'tar', backup_dir)
    
    print(f"\n✅ Migration backup complete!")
    print(f"📁 Archive: {backup_dir}.tar")
    print(f"💾 Size: {migration_info['backup_size_mb']:.1f} MB")
    print(f"\n🚀 Next steps:")
    print(f"   1. Upload {backup_dir}.tar to Hetzner server")
    print(f"   2. Run deploy_to_hetzner.py on server")
    
    return f"{backup_dir}.tar"

def get_folder_size(folder_path):
    """Calculate folder size in bytes"""
    total_size = 0
    for dirpath, dirnames, filenames in os.walk(folder_path):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            total_size += os.path.getsize(fp)
    return total_size

if __name__ == "__main__":
    create_migration_backup()
```

### **Step 4: Server Migration Script**

#### **4.1 Hetzner Deployment Script**
```python
# migration/deploy_to_hetzner.py
#!/usr/bin/env python3
"""
Deploy JAILA RAG from migration backup to Hetzner server
"""
import os
import sys
import json
import shutil
import tarfile
import subprocess
from pathlib import Path

def deploy_to_hetzner(backup_archive):
    """Deploy JAILA RAG system from backup archive"""
    
    print("🚀 JAILA RAG Hetzner Deployment")
    print("=" * 50)
    
    # Extract backup
    print("📦 Extracting backup archive...")
    with tarfile.open(backup_archive, 'r') as tar:
        tar.extractall()
    
    backup_dir = backup_archive.replace('.tar', '')
    
    # Read migration info
    with open(f"{backup_dir}/migration_info.json", "r") as f:
        migration_info = json.load(f)
    
    print(f"📋 Migration Info:")
    print(f"   Source: {migration_info['source']}")
    print(f"   Timestamp: {migration_info['timestamp']}")
    print(f"   Size: {migration_info['backup_size_mb']:.1f} MB")
    
    # Setup directory structure
    print("\n🏗️ Setting up directory structure...")
    base_dir = "/opt/jaila-rag"
    os.makedirs(f"{base_dir}/data/weaviate", exist_ok=True)
    os.makedirs(f"{base_dir}/logs", exist_ok=True)
    os.makedirs(f"{base_dir}/backup", exist_ok=True)
    os.makedirs(f"{base_dir}/config", exist_ok=True)
    
    # Copy application files
    print("📁 Copying application files...")
    app_dirs = ["core", "scripts", "utils", "embeding-import", "chunker", "config"]
    for app_dir in app_dirs:
        if os.path.exists(f"{backup_dir}/{app_dir}"):
            target_dir = f"{base_dir}/{app_dir}"
            if os.path.exists(target_dir):
                shutil.rmtree(target_dir)
            shutil.copytree(f"{backup_dir}/{app_dir}", target_dir)
            print(f"  ✅ {app_dir} deployed")
    
    # Copy main files
    main_files = ["main.py", "requirements_complete.txt"]
    for main_file in main_files:
        if os.path.exists(f"{backup_dir}/{main_file}"):
            shutil.copy2(f"{backup_dir}/{main_file}", f"{base_dir}/")
            print(f"  ✅ {main_file} deployed")
    
    # Setup Docker configuration
    print("🐳 Setting up Docker configuration...")
    docker_configs = ["docker-compose.prod.yml", "docker", "nginx"]
    for config in docker_configs:
        if os.path.exists(f"{backup_dir}/{config}"):
            target_path = f"{base_dir}/{config}"
            if os.path.isdir(f"{backup_dir}/{config}"):
                if os.path.exists(target_path):
                    shutil.rmtree(target_path)
                shutil.copytree(f"{backup_dir}/{config}", target_path)
            else:
                shutil.copy2(f"{backup_dir}/{config}", target_path)
            print(f"  ✅ {config} configured")
    
    # Restore Weaviate data
    print("💾 Restoring Weaviate data...")
    if os.path.exists(f"{backup_dir}/weaviate/data"):
        target_weaviate = f"{base_dir}/data/weaviate"
        if os.path.exists(target_weaviate):
            shutil.rmtree(target_weaviate)
        shutil.copytree(f"{backup_dir}/weaviate/data", target_weaviate)
        print("  ✅ Weaviate data restored")
    
    # Setup environment
    print("⚙️ Setting up environment...")
    env_content = f"""# JAILA RAG Production Environment
OPENAI_API_KEY=your_openai_api_key_here
ENVIRONMENT=production
LOG_LEVEL=INFO
WEAVIATE_URL=http://weaviate:8080
BACKUP_RETENTION_DAYS=30
"""
    
    with open(f"{base_dir}/.env", "w") as f:
        f.write(env_content)
    
    print("  ✅ Environment file created")
    print("  ⚠️  Remember to set OPENAI_API_KEY in .env")
    
    # Set permissions
    print("🔐 Setting permissions...")
    os.system(f"sudo chown -R 1000:1000 {base_dir}")
    os.system(f"chmod +x {base_dir}/scripts/*.py")
    
    # Install Python dependencies
    print("📦 Installing dependencies...")
    os.chdir(base_dir)
    subprocess.run([
        sys.executable, "-m", "pip", "install", "-r", "requirements_complete.txt"
    ], check=True)
    
    # Start services
    print("🚀 Starting services...")
    subprocess.run([
        "docker", "compose", "-f", "docker-compose.prod.yml", "up", "-d"
    ], check=True)
    
    print("\n✅ Deployment completed successfully!")
    print("\n🎯 Next steps:")
    print("   1. Set OPENAI_API_KEY in .env file")
    print("   2. Configure domain/SSL in nginx")
    print("   3. Test system functionality")
    print("   4. Setup monitoring and backups")
    
    # Cleanup
    print("\n🧹 Cleaning up...")
    shutil.rmtree(backup_dir)
    os.remove(backup_archive)
    
    return True

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python deploy_to_hetzner.py <backup_archive.tar>")
        sys.exit(1)
    
    backup_archive = sys.argv[1]
    if not os.path.exists(backup_archive):
        print(f"❌ Backup archive not found: {backup_archive}")
        sys.exit(1)
    
    deploy_to_hetzner(backup_archive)
```

---

## 🔧 **PRODUCTION KONFIGURATION**

### **Step 5: Nginx Reverse Proxy**

#### **5.1 Nginx Configuration**
```nginx
# nginx/nginx.conf
events {
    worker_connections 1024;
}

http {
    upstream jaila-app {
        server jaila-app:8000;
    }
    
    # Rate limiting
    limit_req_zone $binary_remote_addr zone=api:10m rate=10r/s;
    
    server {
        listen 80;
        server_name your-domain.com;
        
        # Redirect HTTP to HTTPS
        return 301 https://$server_name$request_uri;
    }
    
    server {
        listen 443 ssl http2;
        server_name your-domain.com;
        
        # SSL Configuration
        ssl_certificate /etc/nginx/ssl/cert.pem;
        ssl_certificate_key /etc/nginx/ssl/key.pem;
        
        # Security headers
        add_header X-Frame-Options "SAMEORIGIN" always;
        add_header X-Content-Type-Options "nosniff" always;
        add_header X-XSS-Protection "1; mode=block" always;
        
        # API endpoints
        location /api/ {
            limit_req zone=api burst=20 nodelay;
            proxy_pass http://jaila-app;
            proxy_set_header Host $host;
            proxy_set_header X-Real-IP $remote_addr;
            proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
            proxy_set_header X-Forwarded-Proto $scheme;
        }
        
        # Health check
        location /health {
            proxy_pass http://jaila-app;
            access_log off;
        }
        
        # Static files
        location /static/ {
            alias /app/static/;
            expires 1y;
            add_header Cache-Control "public, immutable";
        }
    }
}
```

### **Step 6: Monitoring og Backup**

#### **6.1 Automated Backup Script**
```python
# scripts/production_backup.py
#!/usr/bin/env python3
"""
Production backup script for JAILA RAG on Hetzner
"""
import os
import json
import shutil
import datetime
import subprocess

def production_backup():
    """Create production backup"""
    
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = f"/opt/jaila-rag/backup/prod_backup_{timestamp}"
    
    print(f"🔄 Creating production backup: {timestamp}")
    
    # Create backup directory
    os.makedirs(backup_dir, exist_ok=True)
    
    # 1. Backup Weaviate data
    print("💾 Backing up Weaviate data...")
    subprocess.run([
        "docker", "exec", "jaila-weaviate", 
        "tar", "-czf", "/backup/weaviate_data.tar.gz", "/var/lib/weaviate"
    ], check=True)
    
    # 2. Backup database content
    print("📄 Exporting database content...")
    subprocess.run([
        "python", "/opt/jaila-rag/backup_weaviate.py"
    ], check=True)
    
    # 3. Backup configuration
    print("⚙️ Backing up configuration...")
    config_files = [".env", "docker-compose.prod.yml", "nginx"]
    for config_file in config_files:
        source = f"/opt/jaila-rag/{config_file}"
        if os.path.exists(source):
            if os.path.isdir(source):
                shutil.copytree(source, f"{backup_dir}/{config_file}")
            else:
                shutil.copy2(source, f"{backup_dir}/{config_file}")
    
    # 4. Create backup info
    backup_info = {
        "timestamp": timestamp,
        "type": "production_backup",
        "server": "hetzner",
        "retention_days": 30
    }
    
    with open(f"{backup_dir}/backup_info.json", "w") as f:
        json.dump(backup_info, f, indent=2)
    
    # 5. Cleanup old backups
    cleanup_old_backups()
    
    print("✅ Production backup completed")

def cleanup_old_backups(retention_days=30):
    """Remove backups older than retention period"""
    backup_base = "/opt/jaila-rag/backup"
    cutoff = datetime.datetime.now() - datetime.timedelta(days=retention_days)
    
    for backup_dir in os.listdir(backup_base):
        if backup_dir.startswith("prod_backup_"):
            backup_path = os.path.join(backup_base, backup_dir)
            if os.path.isdir(backup_path):
                # Extract timestamp from directory name
                try:
                    timestamp_str = backup_dir.split("_")[-2] + "_" + backup_dir.split("_")[-1]
                    backup_time = datetime.datetime.strptime(timestamp_str, "%Y%m%d_%H%M%S")
                    
                    if backup_time < cutoff:
                        shutil.rmtree(backup_path)
                        print(f"🗑️ Removed old backup: {backup_dir}")
                        
                except ValueError:
                    continue

if __name__ == "__main__":
    production_backup()
```

#### **6.2 Cron Job Setup**
```bash
# Setup automated backups
sudo crontab -e

# Add these lines:
# Daily backup at 2 AM
0 2 * * * cd /opt/jaila-rag && python scripts/production_backup.py >> logs/backup.log 2>&1

# Weekly system update
0 3 * * 0 apt update && apt upgrade -y >> /var/log/system-update.log 2>&1

# Disk usage check
0 */6 * * * df -h | grep -E '^/dev' | awk '{print $5 " " $1}' | while read output; do echo $output | awk '{print $1}' | sed 's/%//g' | while read usage; do if [ $usage -ge 80 ]; then echo "WARNING: Disk usage is at $usage%" | mail -s "Disk Space Alert" admin@your-domain.com; fi; done; done
```

---

## 🔒 **SIKKERHED OG MONITORING**

### **Step 7: Security Setup**

#### **7.1 Firewall Konfiguration**
```bash
# Enhanced firewall setup
sudo ufw --force reset
sudo ufw default deny incoming
sudo ufw default allow outgoing

# SSH (restrict to your IP if possible)
sudo ufw allow from YOUR_IP_ADDRESS to any port 22

# HTTP/HTTPS
sudo ufw allow 80
sudo ufw allow 443

# Internal services (only from localhost)
sudo ufw allow from 127.0.0.1 to any port 8080  # Weaviate
sudo ufw allow from 172.20.0.0/16 to any port 8080  # Docker network

sudo ufw enable
```

#### **7.2 SSL Certificate Setup**
```bash
# Install Certbot
sudo apt install certbot python3-certbot-nginx -y

# Get SSL certificate
sudo certbot --nginx -d your-domain.com

# Auto-renewal
sudo crontab -e
# Add: 0 12 * * * /usr/bin/certbot renew --quiet
```

### **Step 8: Health Monitoring**

#### **8.1 Health Check Script**
```python
# scripts/health_monitor.py
#!/usr/bin/env python3
"""
Production health monitoring for JAILA RAG
"""
import requests
import subprocess
import json
import datetime
import smtplib
from email.mime.text import MIMEText

def check_system_health():
    """Check all system components"""
    
    health_status = {
        "timestamp": datetime.datetime.now().isoformat(),
        "status": "healthy",
        "checks": {}
    }
    
    # 1. Check Weaviate
    try:
        response = requests.get("http://localhost:8080/v1/.well-known/ready", timeout=10)
        health_status["checks"]["weaviate"] = {
            "status": "healthy" if response.status_code == 200 else "unhealthy",
            "response_time": response.elapsed.total_seconds()
        }
    except Exception as e:
        health_status["checks"]["weaviate"] = {
            "status": "unhealthy",
            "error": str(e)
        }
        health_status["status"] = "degraded"
    
    # 2. Check JAILA App
    try:
        response = requests.get("http://localhost:8000/health", timeout=10)
        health_status["checks"]["jaila_app"] = {
            "status": "healthy" if response.status_code == 200 else "unhealthy",
            "response_time": response.elapsed.total_seconds()
        }
    except Exception as e:
        health_status["checks"]["jaila_app"] = {
            "status": "unhealthy",
            "error": str(e)
        }
        health_status["status"] = "degraded"
    
    # 3. Check Docker services
    try:
        result = subprocess.run(
            ["docker", "compose", "-f", "/opt/jaila-rag/docker-compose.prod.yml", "ps"],
            capture_output=True, text=True, check=True
        )
        running_services = len([line for line in result.stdout.split('\n') if 'Up' in line])
        health_status["checks"]["docker_services"] = {
            "status": "healthy" if running_services >= 3 else "unhealthy",
            "running_services": running_services
        }
    except Exception as e:
        health_status["checks"]["docker_services"] = {
            "status": "unhealthy",
            "error": str(e)
        }
        health_status["status"] = "degraded"
    
    # 4. Check disk space
    try:
        result = subprocess.run(["df", "/opt/jaila-rag"], capture_output=True, text=True)
        lines = result.stdout.strip().split('\n')
        if len(lines) > 1:
            usage_line = lines[1].split()
            usage_percent = int(usage_line[4].replace('%', ''))
            health_status["checks"]["disk_space"] = {
                "status": "healthy" if usage_percent < 80 else "warning" if usage_percent < 90 else "critical",
                "usage_percent": usage_percent
            }
            if usage_percent >= 90:
                health_status["status"] = "critical"
    except Exception as e:
        health_status["checks"]["disk_space"] = {
            "status": "unknown",
            "error": str(e)
        }
    
    # Save health status
    with open("/opt/jaila-rag/logs/health_status.json", "w") as f:
        json.dump(health_status, f, indent=2)
    
    # Alert if unhealthy
    if health_status["status"] in ["degraded", "critical"]:
        send_alert(health_status)
    
    return health_status

def send_alert(health_status):
    """Send alert email if configured"""
    # Implement email alerting if needed
    print(f"🚨 ALERT: System status is {health_status['status']}")

if __name__ == "__main__":
    check_system_health()
```

---

## 🚀 **MIGRATION EXECUTION PLAN**

### **Komplet Migration Checklist**

#### **🏠 LOKAL FORBEREDELSE**
- [ ] Test lokal system functionality
- [ ] Create migration backup med `backup_for_hetzner.py`
- [ ] Verify backup integrity
- [ ] Document current configuration

#### **☁️ HETZNER SERVER SETUP**
- [ ] Provisioner Hetzner server (CPX41 anbefalet)
- [ ] Install Docker og dependencies
- [ ] Configure firewall og security
- [ ] Upload migration backup

#### **📦 DEPLOYMENT**
- [ ] Run `deploy_to_hetzner.py` 
- [ ] Configure environment variables (.env)
- [ ] Setup SSL certificates
- [ ] Configure domain DNS

#### **✅ VERIFICATION**
- [ ] Test Weaviate connectivity
- [ ] Verify database content
- [ ] Test search functionality
- [ ] Validate API endpoints
- [ ] Check logs for errors

#### **🔧 PRODUCTION OPTIMIZATION**
- [ ] Setup monitoring og health checks
- [ ] Configure automated backups
- [ ] Setup alerting
- [ ] Performance tuning
- [ ] Documentation update

---

## 💰 **COST ESTIMATION**

### **Hetzner Server Costs (CPX41)**
```
Monthly costs:
- Server (CPX41): €27.30/month
- Storage: Included (240 GB SSD)
- Bandwidth: Included (20 TB)
- Backup storage: ~€5-10/month (estimated)

Total: ~€35-40/month
```

### **Migration Time Estimate**
```
Migration phases:
1. Backup creation: 30-60 minutes
2. Server setup: 2-3 hours
3. Data transfer: 1-2 hours
4. Configuration: 1-2 hours
5. Testing: 1-2 hours

Total: 6-10 hours (kan spredes over flere dage)
```

---

## 🆘 **TROUBLESHOOTING**

### **Common Issues og Solutions**

#### **Docker Services Won't Start**
```bash
# Check logs
docker compose -f docker-compose.prod.yml logs

# Restart services
docker compose -f docker-compose.prod.yml down
docker compose -f docker-compose.prod.yml up -d
```

#### **Weaviate Data Loss**
```bash
# Restore from backup
cd /opt/jaila-rag/backup
tar -xzf latest_weaviate_backup.tar.gz
docker cp weaviate_data jaila-weaviate:/var/lib/
docker restart jaila-weaviate
```

#### **SSL Certificate Issues**
```bash
# Renew certificate
sudo certbot renew --force-renewal
sudo nginx -s reload
```

#### **Performance Issues**
```bash
# Check resource usage
htop
docker stats

# Optimize Weaviate
# Edit docker-compose.prod.yml and increase memory limits
```

---

## 🎯 **POST-MIGRATION TASKS**

### **Ongoing Maintenance**
1. **Monitor system health** dagligt
2. **Review backup status** ugentligt
3. **Update system** månedligt
4. **Security audit** kvartalsvis
5. **Performance review** kvartalsvis

### **Scaling Considerations**
```yaml
# Future scaling options:
# 1. Upgrade to CPX51 (16 vCPU, 32 GB RAM)
# 2. Add load balancer for high availability
# 3. Implement database clustering
# 4. Setup CDN for static content
```

---

## ✅ **SUCCESS CRITERIA**

**Migration er succesfuld når:**
- ✅ Alle Docker services kører stabilt
- ✅ Weaviate database er tilgængelig og funktionel
- ✅ JAILA RAG API responderer korrekt
- ✅ Search functionality fungerer som forventet
- ✅ SSL certificates er konfigureret
- ✅ Automated backups kører
- ✅ Health monitoring er operationelt
- ✅ Performance er acceptable (< 2s response time)

**🎉 JAILA RAG kører nu succesfuldt i production på Hetzner! 🎉** 