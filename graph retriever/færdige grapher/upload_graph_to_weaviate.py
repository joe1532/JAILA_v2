import os
import json
import weaviate
from openai import OpenAI
import time
from tqdm import tqdm

# === KONFIGURATION ===
WEAVIATE_URL = os.environ.get("WEAVIATE_URL", "http://localhost:8080")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "sk-...")  # Sæt din OpenAI API-key her eller via env
BATCH_SIZE = 50

# === FILNAVNE OG KLASSER ===
FILES = [
    ("ligningsloven_UNIFIED_V8_FINAL_AFSNIT_COMPATIBLE.json", "LigningslovenGraphDocument"),
    ("kildeskatteloven_UNIFIED_V8_BIDIRECTIONAL.json", "KildeskattelovenGraphDocument")
]

# === OPENAI EMBEDDING ===
openai_client = OpenAI(api_key=OPENAI_API_KEY)
EMBED_MODEL = "text-embedding-3-large"
EMBED_DIM = 1024

def truncate_text(text, max_tokens=8000):
    """Truncate text to stay within token limits"""
    # Rough estimate: 1 token ≈ 4 characters for Danish text
    max_chars = max_tokens * 4
    if len(text) <= max_chars:
        return text
    
    # Truncate and add indicator
    truncated = text[:max_chars-50]  # Leave room for indicator
    return truncated + "\n\n[TEKST AFKORTET - FORTSÆTTES...]"

def get_embedding(text):
    # Truncate text if too long
    text = truncate_text(text)
    
    resp = openai_client.embeddings.create(
        input=text,
        model=EMBED_MODEL,
        dimensions=EMBED_DIM
    )
    emb = resp.data[0].embedding
    if len(emb) != EMBED_DIM:
        raise ValueError(f"Embedding har forkert dimension: {len(emb)}")
    return emb

# === WEAVIATE CLIENT ===
client = weaviate.Client(WEAVIATE_URL)

# === UPLOAD LOGIK ===
def upload_entities(filename, classname):
    print(f"\nUploader fra {filename} til {classname}...")
    with open(filename, "r", encoding="utf-8") as f:
        data = json.load(f)
    entities = data["entities"]
    # Find effective_from på startnoden
    effective_from = entities[0].get("effective_from")
    print(f"effective_from for denne graph: {effective_from}")
    # Tjek eksisterende chunk_ids for at undgå dubletter
    existing_ids = set()
    for obj in client.query.get(classname, ["chunk_id"]).do()["data"]["Get"].get(classname, []):
        if obj.get("chunk_id"):
            existing_ids.add(obj["chunk_id"])
    print(f"{len(existing_ids)} eksisterende chunk_ids fundet i {classname}")
    batch = []
    for entity in tqdm(entities):
        chunk_id = entity.get("chunk_id") or entity.get("id")
        if chunk_id in existing_ids:
            continue  # Undgå dubletter
        text = entity.get("text") or entity.get("content") or ""
        title = entity.get("title", "")
        fulltext = f"{title}\n{text}" if title else text
        try:
            embedding = get_embedding(fulltext)
        except Exception as e:
            print(f"FEJL ved embedding for {chunk_id}: {e}")
            continue
        
        # Håndter summary feltet korrekt
        summary = entity.get("summary")
        if isinstance(summary, dict):
            summary = json.dumps(summary, ensure_ascii=False)
        elif summary is None:
            summary = ""
        else:
            summary = str(summary)
        
        obj = {
            "text": text,
            "chunk_id": chunk_id,
            "entity_type": entity.get("type"),
            "title": title,
            "summary": summary,
            "domain": entity.get("domain"),
            "metadata": json.dumps(entity.get("metadata", {}), ensure_ascii=False),
            "relations": json.dumps(entity.get("relations", {}), ensure_ascii=False) if entity.get("relations") else None,
            "centrality_score": entity.get("centrality_score"),
            "is_structural": entity.get("metadata", {}).get("is_structural"),
            "embedding": embedding,
            "effective_from": effective_from if entity is entities[0] else None
        }
        batch.append(obj)
        if len(batch) >= BATCH_SIZE:
            with client.batch as batch_context:
                for o in batch:
                    batch_context.add_data_object(o, classname)
            batch = []
            time.sleep(0.5)
    if batch:
        with client.batch as batch_context:
            for o in batch:
                batch_context.add_data_object(o, classname)
    print(f"Upload færdig for {classname}.")

# === TEST RETRIEVAL ===
def test_retrieval(classname):
    print(f"\nTest retrieval for {classname}...")
    res = client.query.get(classname, ["chunk_id", "title", "text"]).with_limit(3).do()
    hits = res["data"]["Get"].get(classname, [])
    for hit in hits:
        print(f"chunk_id: {hit.get('chunk_id')}, title: {hit.get('title')}")
        print(f"text: {hit.get('text')[:100]}...")
    print(f"Antal resultater: {len(hits)}")

if __name__ == "__main__":
    for filename, classname in FILES:
        upload_entities(filename, classname)
        test_retrieval(classname)
    print("\nAlt uploadet og testet!") 