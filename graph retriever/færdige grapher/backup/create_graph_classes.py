import weaviate
import time

# Weaviate client setup (tilpas evt. URL og API-key)
client = weaviate.Client("http://localhost:8080")

# Schema for begge klasser
base_properties = [
    {"name": "text", "dataType": ["text"]},
    {"name": "chunk_id", "dataType": ["string"]},
    {"name": "entity_type", "dataType": ["string"]},
    {"name": "title", "dataType": ["string"]},
    {"name": "summary", "dataType": ["text"]},
    {"name": "domain", "dataType": ["string"]},
    {"name": "metadata", "dataType": ["text"]},
    {"name": "relations", "dataType": ["text"]},
    {"name": "centrality_score", "dataType": ["number"]},
    {"name": "is_structural", "dataType": ["boolean"]},
    {"name": "embedding", "dataType": ["number[]"], "vectorIndexType": "hnsw", "vectorIndexConfig": {"dimensions": 1024}},
    {"name": "effective_from", "dataType": ["string"]}  # Dato for bekendtgørelsens ikrafttræden
]

classes = [
    {
        "class": "LigningslovenGraphDocument",
        "vectorizer": "none",
        "properties": base_properties
    },
    {
        "class": "KildeskattelovenGraphDocument",
        "vectorizer": "none",
        "properties": base_properties
    }
]

def class_exists(class_name):
    schema = client.schema.get()
    for c in schema.get("classes", []):
        if c["class"] == class_name:
            return True
    return False

def create_class(cls):
    if class_exists(cls["class"]):
        print(f"Klassen {cls['class']} findes allerede.")
        return
    client.schema.create_class(cls)
    print(f"Oprettet klasse: {cls['class']}")

def test_class_exists(cls_name):
    schema = client.schema.get()
    for c in schema["classes"]:
        if c["class"] == cls_name:
            print(f"Test OK: {cls_name} findes i schema.")
            return True
    print(f"Test FEJL: {cls_name} findes IKKE i schema!")
    return False

if __name__ == "__main__":
    for cls in classes:
        create_class(cls)
        # Vent lidt for at sikre schema er opdateret
        time.sleep(1)
        assert test_class_exists(cls["class"]), f"Schema creation failed for {cls['class']}"
    print("Alle klasser oprettet og testet OK.") 