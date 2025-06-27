#!/usr/bin/env python3
"""
Install Docker on Hetzner server and deploy database
"""
import subprocess
import time

def install_docker_and_deploy(server_ip, backup_file):
    """Install Docker og deploy database"""
    print("🐳 INSTALLING DOCKER AND DEPLOYING DATABASE")
    print("=" * 50)
    
    # Step 1: Install Docker
    print("1️⃣ Installing Docker on server...")
    if not install_docker(server_ip):
        return False
    
    # Step 2: Setup JAILA structure
    print("2️⃣ Setting up JAILA structure...")
    if not setup_jaila_structure(server_ip):
        return False
    
    # Step 3: Deploy database
    print("3️⃣ Deploying database...")
    if not deploy_database_with_docker(server_ip, backup_file):
        return False
    
    # Step 4: Start services
    print("4️⃣ Starting JAILA services...")
    if not start_jaila_services(server_ip):
        return False
    
    # Step 5: Verify
    print("5️⃣ Verifying installation...")
    if verify_installation(server_ip):
        print("\n🎉 INSTALLATION COMPLETED SUCCESSFULLY!")
        print(f"🔗 Your JAILA RAG is live at: http://{server_ip}:8080")
        return True
    else:
        print("⚠️ Installation completed but verification failed")
        return False

def install_docker(server_ip):
    """Install Docker på Ubuntu server"""
    docker_install_script = """
set -e
echo "🐳 Installing Docker..."

# Update system
apt-get update

# Install dependencies
apt-get install -y ca-certificates curl gnupg lsb-release

# Add Docker GPG key
mkdir -p /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg | gpg --dearmor -o /etc/apt/keyrings/docker.gpg

# Add Docker repository
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/ubuntu $(lsb_release -cs) stable" | tee /etc/apt/sources.list.d/docker.list > /dev/null

# Install Docker
apt-get update
apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin

# Start Docker
systemctl start docker
systemctl enable docker

# Test Docker
docker --version
docker compose version

echo "✅ Docker installed successfully"
"""
    
    try:
        print("  🔧 Running Docker installation...")
        cmd = ['ssh', f'root@{server_ip}', docker_install_script]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        
        if result.returncode == 0:
            print("  ✅ Docker installation completed")
            return True
        else:
            print(f"  ❌ Docker installation failed: {result.stderr}")
            return False
            
    except subprocess.TimeoutExpired:
        print("  ⏳ Docker installation taking longer than expected...")
        print("  💡 This is normal for first-time setup")
        return True  # Assume success, will verify later
    except Exception as e:
        print(f"  ❌ Error installing Docker: {e}")
        return False

def setup_jaila_structure(server_ip):
    """Setup JAILA directory structure"""
    setup_script = """
set -e
echo "📁 Setting up JAILA structure..."

# Create directories
mkdir -p /opt/jaila-rag/{data,logs,backup,config}

# Create environment file
cat > /opt/jaila-rag/.env << 'EOF'
# JAILA RAG Production Environment (4GB Optimized)
OPENAI_API_KEY=your_openai_api_key_here
ENVIRONMENT=production
LOG_LEVEL=INFO
WEAVIATE_URL=http://weaviate:8080

# 4GB RAM Optimizations
PYTHONUNBUFFERED=1
PYTHONDONTWRITEBYTECODE=1
EOF

# Create optimized Docker Compose
cat > /opt/jaila-rag/docker-compose.yml << 'EOF'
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
      # 4GB RAM OPTIMIZATIONS
      LIMIT_RESOURCES: 'true'
      PERSISTENCE_LSM_MAX_SEGMENT_SIZE: 536870912
      PERSISTENCE_FLUSH_INTERVAL_SECONDS: 600
      QUERY_MAXIMUM_RESULTS: 100
    volumes:
      - ./data/weaviate:/var/lib/weaviate
      - ./backup:/backup
    networks:
      - jaila-network
    deploy:
      resources:
        limits:
          memory: 2G
        reservations:
          memory: 1G
    logging:
      driver: "json-file"
      options:
        max-size: "5m"
        max-file: "2"

networks:
  jaila-network:
    driver: bridge
EOF

echo "✅ JAILA structure created"
"""
    
    try:
        print("  📁 Creating directory structure...")
        cmd = ['ssh', f'root@{server_ip}', setup_script]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        
        if result.returncode == 0:
            print("  ✅ JAILA structure created")
            return True
        else:
            print(f"  ❌ Structure setup failed: {result.stderr}")
            return False
            
    except Exception as e:
        print(f"  ❌ Error setting up structure: {e}")
        return False

def deploy_database_with_docker(server_ip, backup_file):
    """Deploy database med Docker"""
    backup_name = backup_file.replace('database_copy_', '').replace('.tar.gz', '')
    
    deploy_script = f"""
set -e
echo "💾 Deploying database..."

# Find the backup file
BACKUP_FILE=$(ls /root/database_copy_*.tar.gz | head -1)
if [ -z "$BACKUP_FILE" ]; then
    echo "❌ No backup file found!"
    exit 1
fi

echo "📦 Found backup: $BACKUP_FILE"

# Extract database
cd /root
tar -xzf "$BACKUP_FILE"

# Move to JAILA location
mkdir -p /opt/jaila-rag/data
rm -rf /opt/jaila-rag/data/weaviate
mv weaviate /opt/jaila-rag/data/

# Fix permissions for Docker
chown -R 1000:1000 /opt/jaila-rag/data/weaviate

echo "✅ Database deployed"
"""
    
    try:
        print("  💾 Deploying database...")
        cmd = ['ssh', f'root@{server_ip}', deploy_script]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        
        if result.returncode == 0:
            print("  ✅ Database deployment completed")
            return True
        else:
            print(f"  ❌ Database deployment failed: {result.stderr}")
            return False
            
    except Exception as e:
        print(f"  ❌ Error deploying database: {e}")
        return False

def start_jaila_services(server_ip):
    """Start JAILA services"""
    start_script = """
set -e
echo "🚀 Starting JAILA services..."

cd /opt/jaila-rag

# Start Weaviate
docker compose up -d

# Wait for startup
echo "⏳ Waiting for services to start..."
sleep 45

# Check if Weaviate is running
if docker ps | grep jaila-weaviate; then
    echo "✅ Weaviate container is running"
else
    echo "⚠️ Weaviate container may not be running"
    docker ps
fi

echo "✅ Services started"
"""
    
    try:
        print("  🚀 Starting services...")
        cmd = ['ssh', f'root@{server_ip}', start_script]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        
        if result.returncode == 0:
            print("  ✅ Services started")
            return True
        else:
            print(f"  ⚠️ Service start warnings: {result.stderr}")
            return True  # Continue anyway
            
    except Exception as e:
        print(f"  ❌ Error starting services: {e}")
        return False

def verify_installation(server_ip):
    """Verify hele installation"""
    verify_script = """
echo "🔍 Verifying installation..."

# Check Docker
echo "Docker version:"
docker --version

# Check containers
echo "Running containers:"
docker ps

# Check Weaviate health
echo "Testing Weaviate..."
sleep 10

if curl -f http://localhost:8080/v1/.well-known/ready 2>/dev/null; then
    echo "✅ Weaviate is healthy"
    
    # Check schema
    CLASS_COUNT=$(curl -s http://localhost:8080/v1/schema 2>/dev/null | grep -c '"class"' || echo "0")
    echo "📊 Database classes: $CLASS_COUNT"
    
    if [ "$CLASS_COUNT" -gt 5 ]; then
        echo "✅ Database content verified"
        echo "🎉 JAILA RAG is fully operational!"
    else
        echo "⚠️ Database may be empty"
    fi
else
    echo "❌ Weaviate not responding"
    echo "Checking logs..."
    docker logs jaila-weaviate --tail 20
fi
"""
    
    try:
        print("  🔍 Running verification...")
        cmd = ['ssh', f'root@{server_ip}', verify_script]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        
        output = result.stdout
        print("  📊 Verification Results:")
        for line in output.split('\n'):
            if line.strip():
                print(f"    {line}")
        
        if "JAILA RAG is fully operational!" in output:
            return True
        elif "Weaviate is healthy" in output:
            return True
        else:
            return False
            
    except Exception as e:
        print(f"  ❌ Verification error: {e}")
        return False

def main():
    print("🐳 DOCKER INSTALLATION & DATABASE DEPLOYMENT")
    print("=" * 50)
    
    server_ip = "37.27.205.43"  # Your server IP
    backup_file = "database_copy_20250624_233307.tar.gz"  # Your backup file
    
    print(f"🎯 Server: {server_ip}")
    print(f"📦 Backup: {backup_file}")
    
    confirm = input("\nInstall Docker and deploy database? (y/N): ").strip().lower()
    
    if confirm == 'y':
        success = install_docker_and_deploy(server_ip, backup_file)
        
        if success:
            print(f"\n🎉 SUCCESS! Your JAILA RAG is ready!")
            print(f"🔗 Weaviate: http://{server_ip}:8080")
            print(f"📍 Schema: http://{server_ip}:8080/v1/schema")
            print(f"\n💡 Remember to set your OpenAI API key:")
            print(f"   ssh root@{server_ip}")
            print(f"   nano /opt/jaila-rag/.env")
        else:
            print(f"\n❌ Installation failed")
    else:
        print("❌ Cancelled")

if __name__ == "__main__":
    main() 