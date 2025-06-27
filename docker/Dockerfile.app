# Dockerfile.app
FROM python:3.11-slim

WORKDIR /app

# Installer systemafhængigheder
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Kopier requirements og installer Python-afhængigheder
COPY docker/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Kopier applikationskoden
COPY legal_rag/ /app/legal_rag/
COPY api.py .

# Opret data-mappen
RUN mkdir -p /app/data

# Eksponér API-porten
EXPOSE 8000

# Kør API-serveren
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
