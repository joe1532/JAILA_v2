@echo off
echo ========================================
echo    JAILA RAG MANUAL DEPLOYMENT
echo ========================================
echo.

set SERVER_IP=37.27.205.43

echo 🔧 Step 1: Installing Docker on server...
ssh root@%SERVER_IP% "curl -fsSL https://get.docker.com -o get-docker.sh"
ssh root@%SERVER_IP% "sh get-docker.sh"
ssh root@%SERVER_IP% "systemctl start docker"
ssh root@%SERVER_IP% "systemctl enable docker"
ssh root@%SERVER_IP% "docker --version"

echo.
echo ✅ Docker installed!
echo.

echo 📁 Step 2: Creating JAILA structure...
ssh root@%SERVER_IP% "mkdir -p /opt/jaila-rag/data"
ssh root@%SERVER_IP% "mkdir -p /opt/jaila-rag/logs"
ssh root@%SERVER_IP% "mkdir -p /opt/jaila-rag/backup"

echo.
echo 🐳 Step 3: Creating Docker Compose file...
ssh root@%SERVER_IP% "cat > /opt/jaila-rag/docker-compose.yml << 'EOF'
version: '3.8'
services:
  weaviate:
    image: semitechnologies/weaviate:1.23.7
    container_name: jaila-weaviate
    restart: unless-stopped
    ports:
      - ""8080:8080""
    environment:
      QUERY_DEFAULTS_LIMIT: 25
      AUTHENTICATION_ANONYMOUS_ACCESS_ENABLED: 'true'
      PERSISTENCE_DATA_PATH: '/var/lib/weaviate'
      DEFAULT_VECTORIZER_MODULE: 'text2vec-openai'
      ENABLE_MODULES: 'text2vec-openai,generative-openai'
      LIMIT_RESOURCES: 'true'
      PERSISTENCE_LSM_MAX_SEGMENT_SIZE: 536870912
    volumes:
      - ./data/weaviate:/var/lib/weaviate
    deploy:
      resources:
        limits:
          memory: 2G
EOF"

echo.
echo 💾 Step 4: Deploying your database...
ssh root@%SERVER_IP% "cd /root && tar -xzf database_copy_*.tar.gz"
ssh root@%SERVER_IP% "mv /root/weaviate /opt/jaila-rag/data/"
ssh root@%SERVER_IP% "chown -R 1000:1000 /opt/jaila-rag/data/weaviate"

echo.
echo 🚀 Step 5: Starting services...
ssh root@%SERVER_IP% "cd /opt/jaila-rag && docker compose up -d"

echo.
echo ⏳ Step 6: Waiting for services to start...
timeout /t 45 /nobreak > nul

echo.
echo 🔍 Step 7: Testing installation...
ssh root@%SERVER_IP% "curl -f http://localhost:8080/v1/.well-known/ready"
if %ERRORLEVEL% == 0 (
    echo ✅ Weaviate is healthy!
    ssh root@%SERVER_IP% "curl -s http://localhost:8080/v1/schema | grep -c '\"class\"'"
    echo.
    echo 🎉 DEPLOYMENT SUCCESSFUL!
    echo 🔗 Your JAILA RAG is live at: http://%SERVER_IP%:8080
    echo 📊 Schema: http://%SERVER_IP%:8080/v1/schema
) else (
    echo ❌ Weaviate health check failed
    echo 💡 Check logs: ssh root@%SERVER_IP% "docker logs jaila-weaviate"
)

echo.
echo ========================================
echo    DEPLOYMENT COMPLETED
echo ========================================
pause 