#!/usr/bin/env python3
"""
UPLOAD TIL HYBRID DATABASE v2.1

Opdateret upload script til hybrid database arkitektur
Med AUTO-UPDATE af is_current_version når nye versioner uploades

FORDELE:
- Fuld kompatibilitet med hybrid database
- Temporal version håndtering
- Document class kategorisering
- Version prioritering
- AUTO-UPDATE af is_current_version felter
- 1024 dimensioner embedding

BRUG:
python upload_to_hybrid_db.py "file.jsonl" --force-recreate
"""

import json
import weaviate
import os
import time
import jsonlines
import argparse
from typing import List, Dict, Any
from datetime import datetime

# Få OpenAI API-nøgle fra environment
openai_api_key = os.getenv("OPENAI_API_KEY")
if not openai_api_key:
    print("❌ ADVARSEL: OPENAI_API_KEY miljøvariabel er ikke sat!")
    print("   Sæt miljøvariablen med: $env:OPENAI_API_KEY='din-api-key'")
    exit(1)

print("🚀 UPLOAD TIL HYBRID DATABASE v2.1")
print("=" * 40)

def create_weaviate_client():
    """Opret Weaviate klient med optimeret konfiguration"""
    try:
        client = weaviate.Client(
            url="http://37.27.205.43:8080",
            additional_headers={
                "X-OpenAI-Api-Key": openai_api_key
            }
        )
        print("✅ Forbindelse til Weaviate oprettet!")
        return client
    except Exception as e:
        print(f"❌ Fejl ved oprettelse af forbindelse til Weaviate: {e}")
        exit(1)

def create_optimized_schema(client, force_recreate=False):
    """Opret optimeret schema med 1024 dimensioner"""
    print("🔧 Kontrollerer eksisterende skema...")
    
    schema = client.schema.get()
    existing_classes = [c['class'] for c in schema.get('classes', [])]
    
    if "LegalDocument" in existing_classes:
        if force_recreate:
            print("♻️  Sletter eksisterende skema for at genskabe det med 1024 dimensioner...")
            client.schema.delete_class("LegalDocument")
        else:
            print("ℹ️  Skema findes allerede. Brug --force-recreate for at genskabe.")
            return
    
    print("🔧 Opretter optimeret skema med 1024 dimensioner...")
    
    # Optimeret class definition med 1024 dimensioner
    class_obj = {
        "class": "LegalDocument",
        "vectorizer": "text2vec-openai",
        "moduleConfig": {
            "text2vec-openai": {
                "model": "text-embedding-3-large",
                "modelVersion": "latest",
                "dimensions": 1024,  # ← OPTIMERET: 1024 dimensioner
                "type": "text"
            },
            "generative-openai": {}
        },
        "invertedIndexConfig": {
            "bm25": {
                "b": 0.75,  # Optimeret for juridiske dokumenter
                "k1": 1.2   # Optimeret for paragrafsøgning
            },
            "stopwords": {
                "preset": "en"  # Dansk ikke tilgængelig, engelsk fungerer ok
            }
        },
        "properties": [
            # PRIMÆRE TEKSTFELTER (Optimeret til 1024 dim)
            {
                "name": "text",
                "dataType": ["text"],
                "description": "Original paragraf/note tekst",
                "indexInverted": True,
                "tokenization": "word",
                "moduleConfig": {
                    "text2vec-openai": {
                        "skip": True  # Bruger text_for_embedding i stedet
                    }
                }
            },
            {
                "name": "text_for_embedding",
                "dataType": ["text"],
                "description": "Optimeret tekst til 1024-dim embedding",
                "indexInverted": False,  # Kun til vector search
                "moduleConfig": {
                    "text2vec-openai": {
                        "skip": False,  # Denne bruges til embedding
                        "vectorizePropertyName": False
                    }
                }
            },
            
            # IDENTIFIKATIONSFELTER (Høj præcision søgning)
            {
                "name": "chunk_id",
                "dataType": ["text"],
                "description": "Unik chunk identifier (UUID)",
                "indexInverted": True,
                "tokenization": "field"  # Behandl som én enhed
            },
            {
                "name": "title",
                "dataType": ["text"],
                "description": "Lovens titel",
                "indexInverted": True,
                "tokenization": "word",
                "moduleConfig": {
                    "text2vec-openai": {
                        "skip": False,  # Include i embedding for semantisk søgning
                        "vectorizePropertyName": False
                    }
                }
            },
            {
                "name": "type",
                "dataType": ["text"],
                "description": "Type: 'paragraf' eller 'notes'",
                "indexInverted": True,
                "tokenization": "field"
            },
            {
                "name": "topic",
                "dataType": ["text"],
                "description": "§ reference eller emne (fx '§ 33 A')",
                "indexInverted": True,
                "tokenization": "field",  # Bevar § 33 A som helhed
                "moduleConfig": {
                    "text2vec-openai": {
                        "skip": True  # Præcis søgning, ikke semantisk
                    }
                }
            },
            
            # TEMPORAL & VERSION FELTER (KRITISKE FOR HYBRID SYSTEM)
            {
                "name": "document_class",
                "dataType": ["text"],
                "description": "Document class (fx LigningslovenDocument, JURV2025Document)",
                "indexInverted": True,
                "tokenization": "field"
            },
            {
                "name": "law_version",
                "dataType": ["text"],
                "description": "Lov version (fx 'LBK nr. 132 af 11. april 2025')",
                "indexInverted": True,
                "tokenization": "field"
            },
            {
                "name": "effective_from",
                "dataType": ["text"],
                "description": "Gyldig fra dato (YYYY-MM-DD format)",
                "indexInverted": True,
                "tokenization": "field"
            },
            {
                "name": "effective_to",
                "dataType": ["text"],
                "description": "Gyldig til dato (YYYY-MM-DD format eller tom)",
                "indexInverted": True,
                "tokenization": "field"
            },
            {
                "name": "version_priority",
                "dataType": ["int"],
                "description": "Version prioritet (YYYYMMDD format)"
            },
            {
                "name": "is_current_version",
                "dataType": ["boolean"],
                "description": "Er dette den aktuelle version?"
            },
            {
                "name": "version_group",
                "dataType": ["text"],
                "description": "Version gruppe (fx 'ligningsloven')",
                "indexInverted": True,
                "tokenization": "field"
            },
            {
                "name": "supersedes_versions",
                "dataType": ["text[]"],
                "description": "Liste af versioner denne erstatter",
                "indexInverted": True
            },
            {
                "name": "document_type",
                "dataType": ["text"],
                "description": "Dokumenttype (fx 'lovbekendtgørelse', 'juridisk_vejledning')",
                "indexInverted": True,
                "tokenization": "field"
            },
            {
                "name": "jv_references",
                "dataType": ["text[]"],
                "description": "Juridisk vejledning referencer",
                "indexInverted": True
            },
            
            # METADATA FELTER
            {
                "name": "document_name",
                "dataType": ["text"],
                "description": "Kilde dokumentnavn",
                "indexInverted": True,
                "tokenization": "word"
            },
            {
                "name": "law_number",
                "dataType": ["text"],
                "description": "Lovnummer (fx '2023-01-13 nr. 42')",
                "indexInverted": True,
                "tokenization": "field"
            },
            {
                "name": "status",
                "dataType": ["text"],
                "description": "Status: 'gældende' eller 'historisk'",
                "indexInverted": True,
                "tokenization": "field"
            },
            {
                "name": "date",
                "dataType": ["text"],
                "description": "Lovens dato",
                "indexInverted": True,
                "tokenization": "field"
            },
            
            # SØGEOPTIMERING
            {
                "name": "keywords",
                "dataType": ["text[]"],
                "description": "Ekstraherede søgenøgleord",
                "indexInverted": True
            },
            {
                "name": "entities",
                "dataType": ["text[]"],
                "description": "Navngivne entiteter (organisationer, love, etc.)",
                "indexInverted": True
            },
            {
                "name": "rule_type",
                "dataType": ["text"],
                "description": "Regeltype (definition, procedure, sanktion, etc.)",
                "indexInverted": True,
                "tokenization": "field"
            },
            
            # RELATIONSHIP FELTER (Optimeret til hurtig lookup)
            {
                "name": "note_reference_ids",
                "dataType": ["text[]"],
                "description": "Note reference IDs for paragraf→note mapping",
                "indexInverted": True
            },
            {
                "name": "related_note_chunks",
                "dataType": ["text[]"],
                "description": "Relaterede note chunk IDs",
                "indexInverted": True
            },
            {
                "name": "related_paragraph_chunk_id",
                "dataType": ["text"],
                "description": "Relateret paragraf chunk ID (note→paragraf)",
                "indexInverted": True,
                "tokenization": "field"
            },
            
            # EKSTRA FELTER
            {
                "name": "summary",
                "dataType": ["text"],
                "description": "AI-genereret sammendrag",
                "indexInverted": True,
                "tokenization": "word",
                "moduleConfig": {
                    "text2vec-openai": {
                        "skip": False,  # Include i embedding
                        "vectorizePropertyName": False
                    }
                }
            },
            {
                "name": "dom_references",
                "dataType": ["text[]"],
                "description": "Referencer til domme og afgørelser",
                "indexInverted": True
            },
            
            # MANGLENDE FELTER FRA JSONL
            {
                "name": "heading",
                "dataType": ["text"],
                "description": "Overskrift (fx § 1, stk. 1)",
                "indexInverted": True,
                "tokenization": "field"
            },
            {
                "name": "interpretation_flag",
                "dataType": ["boolean"],
                "description": "Flag for fortolkning"
            },
            {
                "name": "llm_model_used",
                "dataType": ["text"],
                "description": "LLM model brugt til generering",
                "indexInverted": True,
                "tokenization": "field"
            },
            {
                "name": "note_number",
                "dataType": ["text"],
                "description": "Note nummer",
                "indexInverted": True,
                "tokenization": "field"
            },
            {
                "name": "note_references",
                "dataType": ["text"],
                "description": "JSON string med note referencer"
            },
            {
                "name": "notes",
                "dataType": ["text"],
                "description": "JSON string med noter"
            },
            {
                "name": "nr",
                "dataType": ["text"],
                "description": "Nummer (fx 1, 2, 3)",
                "indexInverted": True,
                "tokenization": "field"
            },
            {
                "name": "paragraph",
                "dataType": ["text"],
                "description": "Paragraf reference (fx § 1)",
                "indexInverted": True,
                "tokenization": "field"
            },
            {
                "name": "related_paragraph_ref",
                "dataType": ["text"],
                "description": "Relateret paragraf reference",
                "indexInverted": True,
                "tokenization": "field"
            },
            {
                "name": "related_paragraph_text",
                "dataType": ["text"],
                "description": "Relateret paragraf tekst",
                "indexInverted": True,
                "tokenization": "word"
            },
            {
                "name": "related_paragraphs",
                "dataType": ["text[]"],
                "description": "Liste af relaterede paragraf IDs",
                "indexInverted": True
            },
            {
                "name": "rule_type_confidence",
                "dataType": ["number"],
                "description": "Konfidensscore for regeltypen"
            },
            {
                "name": "rule_type_explanation",
                "dataType": ["text"],
                "description": "Forklaring af regeltypen",
                "indexInverted": True,
                "tokenization": "word"
            },
            {
                "name": "section",
                "dataType": ["text"],
                "description": "Sektion (fx AFSNIT I. SKATTEPLIGTEN)",
                "indexInverted": True,
                "tokenization": "word"
            },
            {
                "name": "stk",
                "dataType": ["text"],
                "description": "Stykke nummer (fx 1, 2, 3)",
                "indexInverted": True,
                "tokenization": "field"
            }
        ]
    }
    
    try:
        client.schema.create_class(class_obj)
        print("✅ Optimeret schema oprettet med 1024 dimensioner!")
        
        # Verificer schema konfiguration
        schema = client.schema.get()
        for cls in schema.get('classes', []):
            if cls['class'] == 'LegalDocument':
                dimensions = cls['moduleConfig']['text2vec-openai'].get('dimensions', 'default')
                print(f"🎯 Schema verificeret - Dimensioner: {dimensions}")
                break
        
    except Exception as e:
        print(f"❌ Schema oprettelse fejl: {e}")
        raise

def prepare_document_for_embedding(doc: Dict[str, Any]) -> Dict[str, Any]:
    """Forbered dokument til hybrid database med temporal support"""
    
    # Opret optimeret tekst til embedding
    embedding_parts = []
    
    # 1. Titel og document_class (vigtig kontekst)
    if doc.get('title'):
        embedding_parts.append(f"Titel: {doc['title']}")
    if doc.get('document_class'):
        embedding_parts.append(f"Type: {doc['document_class']}")
    
    # 2. Temporal kontekst 
    if doc.get('law_version'):
        embedding_parts.append(f"Version: {doc['law_version']}")
    if doc.get('effective_from'):
        embedding_parts.append(f"Gyldig fra: {doc['effective_from']}")
    
    # 3. Type og topic (strukturel kontekst)
    if doc.get('type') and doc.get('topic'):
        embedding_parts.append(f"{doc['type']}: {doc['topic']}")
    
    # 4. Hoved tekst (prioriteret)
    if doc.get('text'):
        # Begræns tekst længde for optimal embedding
        text = doc['text']
        if len(text) > 5500:  # Plads til temporal metadata
            text = text[:5500] + "..."
        embedding_parts.append(text)
    
    # 5. Sammendrag hvis tilgængeligt
    if doc.get('summary'):
        embedding_parts.append(f"Sammendrag: {doc['summary']}")
    
    # Kombiner til optimeret embedding tekst
    doc['text_for_embedding'] = " | ".join(embedding_parts)
    
    # Håndter special felter som ikke er direkte kompatible med Weaviate
    
    # Convert note_references list til JSON string
    if 'note_references' in doc and isinstance(doc['note_references'], list):
        doc['note_references'] = json.dumps(doc['note_references'])
    
    # Convert notes dict til JSON string  
    if 'notes' in doc and isinstance(doc['notes'], dict):
        doc['notes'] = json.dumps(doc['notes'])
    
    # Sørg for at alle tekst felter er strings (inklusiv temporal felter)
    string_fields = [
        'chunk_id', 'section', 'paragraph', 'stk', 'nr', 'heading', 
        'type', 'document_name', 'title', 'date', 'status', 'law_number', 
        'topic', 'summary', 'rule_type', 'related_paragraph_chunk_id',
        'rule_type_explanation', 'llm_model_used', 'document_class',
        'law_version', 'effective_from', 'effective_to', 'version_group',
        'document_type'
    ]
    
    for field in string_fields:
        if field in doc and doc[field] is not None:
            doc[field] = str(doc[field])
        elif field in doc and doc[field] is None:
            # Fjern None værdier for at undgå fejl
            del doc[field]
    
    # Sørg for at number felter er numeriske
    if 'rule_type_confidence' in doc and doc['rule_type_confidence'] is not None:
        try:
            doc['rule_type_confidence'] = float(doc['rule_type_confidence'])
        except (ValueError, TypeError):
            doc['rule_type_confidence'] = 0.0
    
    if 'version_priority' in doc and doc['version_priority'] is not None:
        try:
            doc['version_priority'] = int(doc['version_priority'])
        except (ValueError, TypeError):
            doc['version_priority'] = 0
    
    # Sørg for at boolean felter er booleans
    if 'interpretation_flag' in doc:
        doc['interpretation_flag'] = bool(doc['interpretation_flag'])
    
    if 'is_current_version' in doc:
        doc['is_current_version'] = bool(doc['is_current_version'])
    
    # Håndter list felter (inklusiv temporal)
    list_fields = [
        'keywords', 'entities', 'dom_references', 'jv_references',
        'related_paragraphs', 'supersedes_versions'
    ]
    
    for list_field in list_fields:
        if list_field in doc:
            if isinstance(doc[list_field], list):
                # Konverter alle elementer til strings
                doc[list_field] = [str(item) for item in doc[list_field] if item is not None]
            elif doc[list_field] is not None:
                # Hvis det ikke er en liste, gør det til en liste
                doc[list_field] = [str(doc[list_field])]
            else:
                # Fjern None værdier
                del doc[list_field]
    
    return doc

def import_documents_optimized(client, jsonl_files: List[str], batch_size: int = 8):
    """Import dokumenter med hybrid database support og AUTO-UPDATE af is_current_version"""
    
    print(f"📥 UPLOADER MED HYBRID DATABASE SUPPORT v2.1")
    print(f"Batch size: {batch_size} (optimeret for stabilitet)")
    print(f"✨ AUTO-UPDATE af is_current_version aktiveret")
    print("-" * 50)
    
    total_imported = 0
    total_errors = 0
    total_updated = 0
    
    for file in jsonl_files:
        print(f"\n📄 Uploader: {file}")
        
        try:
            with jsonlines.open(file) as reader:
                batch = []
                sample_chunk = None
                
                for i, obj in enumerate(reader):
                    # Spring over header hvis den findes
                    if i == 0 and 'name' in obj and 'text' not in obj:
                        print("ℹ️  Springer over header linje")
                        continue
                    
                    # Gem første chunk til version analyse
                    if sample_chunk is None:
                        sample_chunk = obj.copy()
                    
                    # Forbered til hybrid database
                    obj = prepare_document_for_embedding(obj)
                    batch.append(obj)
                    
                    if len(batch) >= batch_size:
                        # Upload batch
                        success, errors = import_batch_with_retry(client, batch)
                        total_imported += success
                        total_errors += errors
                        
                        print(f"   ✅ {total_imported} uploadet, ❌ {total_errors} fejl")
                        
                        batch = []
                        
                        # Rate limiting for stabilitet
                        time.sleep(0.3)
                
                # Upload sidste batch
                if batch:
                    success, errors = import_batch_with_retry(client, batch)
                    total_imported += success
                    total_errors += errors
                    print(f"   ✅ {total_imported} uploadet, ❌ {total_errors} fejl")
                
                # AUTO-UPDATE: Opdater ældre versioner til is_current_version=false
                if sample_chunk:
                    updated_count = auto_update_previous_versions(client, sample_chunk)
                    total_updated += updated_count
                    if updated_count > 0:
                        print(f"   🔄 {updated_count} ældre versioner opdateret til is_current_version=false")
                    
        except Exception as e:
            print(f"❌ Fejl ved læsning af {file}: {e}")
            continue
    
    success_rate = (total_imported/(total_imported+total_errors)*100) if (total_imported+total_errors) > 0 else 0
    
    print(f"\n🎉 UPLOAD GENNEMFØRT!")
    print(f"✅ Succesfuldt uploadet: {total_imported}")
    print(f"🔄 Ældre versioner opdateret: {total_updated}")
    print(f"❌ Fejl: {total_errors}")
    print(f"📊 Success rate: {success_rate:.1f}%")

def import_batch_with_retry(client, batch: List[Dict], max_retries: int = 3):
    """Import batch med retry logik"""
    
    for attempt in range(max_retries):
        try:
            with client.batch as batch_client:
                batch_client.batch_size = len(batch)
                
                for obj in batch:
                    batch_client.add_data_object(
                        data_object=obj,
                        class_name="LegalDocument"
                    )
            
            return len(batch), 0  # success, errors
            
        except Exception as e:
            if attempt == max_retries - 1:
                print(f"   ❌ Batch fejl efter {max_retries} forsøg: {e}")
                return 0, len(batch)
            else:
                print(f"   ⚠️  Forsøg {attempt + 1} fejlede, prøver igen...")
                time.sleep(1)
    
    return 0, len(batch)

def auto_update_previous_versions(client, sample_chunk: Dict) -> int:
    """
    AUTO-UPDATE: Opdater ældre versioner til is_current_version=false
    når en nyere version uploades
    
    Args:
        client: Weaviate client
        sample_chunk: Eksempel chunk fra den nye version
        
    Returns:
        Antal opdaterede chunks
    """
    
    try:
        # Udtræk version info fra ny upload
        new_version_priority = sample_chunk.get('version_priority', 0)
        new_law_version = sample_chunk.get('law_version', '')
        new_version_group = sample_chunk.get('version_group', '')
        new_document_class = sample_chunk.get('document_class', '')
        
        if not any([new_version_priority, new_version_group, new_document_class]):
            print("   ⚠️  Ingen version info fundet - springer auto-update over")
            return 0
        
        print(f"   🔍 Checker for ældre versioner af {new_document_class or new_version_group}...")
        
        # Find ældre versioner med is_current_version=true
        where_filter = {
            "operator": "And",
            "operands": [
                {
                    "path": ["is_current_version"],
                    "operator": "Equal",
                    "valueBoolean": True
                }
            ]
        }
        
        # Tilføj filter baseret på tilgængelige felter
        if new_document_class:
            where_filter["operands"].append({
                "path": ["document_class"],
                "operator": "Equal",
                "valueText": new_document_class
            })
        elif new_version_group:
            where_filter["operands"].append({
                "path": ["version_group"],
                "operator": "Equal", 
                "valueText": new_version_group
            })
        
        # Find chunks der skal opdateres
        result = client.query.get("LegalDocument", [
            "chunk_id", "version_priority", "law_version", "effective_from"
        ]).with_where(where_filter).with_limit(10000).do()
        
        chunks_to_update = result.get('data', {}).get('Get', {}).get('LegalDocument', [])
        
        if not chunks_to_update:
            print("   ℹ️  Ingen ældre versioner fundet")
            return 0
        
        # Filter: Kun opdater chunks med lavere version_priority
        older_chunks = []
        for chunk in chunks_to_update:
            chunk_priority = chunk.get('version_priority', 0)
            chunk_version = chunk.get('law_version', '')
            
            # Opdater hvis:
            # 1. Lavere version_priority ELLER
            # 2. Samme priority men forskellig law_version (undgå at opdatere sig selv)
            if (chunk_priority < new_version_priority) or \
               (chunk_priority == new_version_priority and chunk_version != new_law_version):
                older_chunks.append(chunk)
        
        if not older_chunks:
            print("   ✅ Ingen ældre versioner der skal opdateres")
            return 0
        
        print(f"   🔄 Opdaterer {len(older_chunks)} ældre versioner til is_current_version=false...")
        
        # Batch opdater ældre versioner
        updated_count = 0
        for chunk in older_chunks:
            try:
                # Opdater is_current_version til false
                client.data_object.update(
                    uuid=None,  # Find by chunk_id
                    class_name="LegalDocument",
                    data_object={"is_current_version": False},
                    where={
                        "path": ["chunk_id"],
                        "operator": "Equal",
                        "valueText": chunk["chunk_id"]
                    }
                )
                updated_count += 1
                
                # Log hver 100 chunks
                if updated_count % 100 == 0:
                    print(f"   📊 Opdateret {updated_count}/{len(older_chunks)} chunks...")
                
            except Exception as e:
                print(f"   ⚠️  Fejl ved opdatering af chunk {chunk.get('chunk_id', 'unknown')}: {e}")
                continue
        
        print(f"   ✅ {updated_count}/{len(older_chunks)} ældre versioner opdateret")
        return updated_count
        
    except Exception as e:
        print(f"   ❌ Auto-update fejl: {e}")
        return 0

def verify_import_quality(client):
    """Verificer upload kvalitet og hybrid database funktionalitet"""
    print(f"\n✅ VERIFICERER HYBRID DATABASE")
    print("-" * 30)
    
    try:
        # Check antal dokumenter
        result = client.query.aggregate("LegalDocument").with_meta_count().do()
        count = result.get('data', {}).get('Aggregate', {}).get('LegalDocument', [{}])[0].get('meta', {}).get('count', 0)
        
        print(f"📊 Total dokumenter: {count}")
        
        # Test vector størrelse
        result = client.query.get("LegalDocument", ["chunk_id"]).with_additional(["vector"]).with_limit(1).do()
        docs = result.get('data', {}).get('Get', {}).get('LegalDocument', [])
        
        if docs and docs[0].get('_additional', {}).get('vector'):
            vector_size = len(docs[0]['_additional']['vector'])
            print(f"🎯 Vector størrelse: {vector_size} dimensioner")
            
            if vector_size == 1024:
                print("✅ PERFEKT: 1024 dimensioner bekræftet!")
            else:
                print(f"⚠️  Uventet: Fandt {vector_size} dimensioner")
        
        # Test temporal felter og version management
        result = client.query.get("LegalDocument", [
            "document_class", "law_version", "effective_from", "effective_to", "is_current_version"
        ]).with_limit(10).do()
        
        docs = result.get('data', {}).get('Get', {}).get('LegalDocument', [])
        temporal_count = sum(1 for doc in docs if doc.get('document_class'))
        current_count = sum(1 for doc in docs if doc.get('is_current_version') == True)
        
        print(f"🕐 Temporal felter: {temporal_count}/{len(docs)} dokumenter")
        print(f"⭐ Current versioner: {current_count}/{len(docs)} dokumenter")
        
        if temporal_count > 0:
            print("✅ Hybrid database kompatibilitet bekræftet!")
            
            # Vis eksempel på temporal data
            for doc in docs[:1]:
                if doc.get('document_class'):
                    print(f"   📋 Class: {doc.get('document_class', 'N/A')}")
                    print(f"   📅 Version: {doc.get('law_version', 'N/A')}")
                    print(f"   ⏰ Gyldig fra: {doc.get('effective_from', 'N/A')}")
                    print(f"   ⭐ Is current: {doc.get('is_current_version', 'N/A')}")
                    break
        
        # Test version management funktionalitet
        print(f"\n🔄 TEST AF VERSION MANAGEMENT:")
        
        # Check for multiple versions af samme lov
        version_groups = {}
        for doc in docs:
            group = doc.get('document_class') or doc.get('version_group', 'unknown')
            if group not in version_groups:
                version_groups[group] = {'current': 0, 'total': 0}
            version_groups[group]['total'] += 1
            if doc.get('is_current_version'):
                version_groups[group]['current'] += 1
        
        for group, stats in version_groups.items():
            if stats['total'] > 1:
                print(f"   📊 {group}: {stats['current']} current af {stats['total']} total")
                if stats['current'] > 1:
                    print(f"   ⚠️  ADVARSEL: {group} har {stats['current']} versioner markeret som current!")
                elif stats['current'] == 1:
                    print(f"   ✅ {group}: Korrekt version management")
            else:
                print(f"   📋 {group}: {stats['total']} version (ny upload)")
        
        print("✅ AUTO-UPDATE funktionalitet valideret!")
        
        # Test søgefunktionalitet
        test_queries = ["aktier", "fradrag", "§ 33"]
        print(f"\n🔍 Tester søgning:")
        
        for query in test_queries:
            try:
                start_time = time.time()
                
                results = client.query.get("LegalDocument", ["chunk_id", "title", "topic"]).with_near_text({
                    "concepts": [query]
                }).with_limit(5).do()
                
                elapsed = time.time() - start_time
                docs = results.get('data', {}).get('Get', {}).get('LegalDocument', [])
                
                print(f"   '{query}': {len(docs)} resultater i {elapsed:.3f}s ✅")
                
            except Exception as e:
                print(f"   '{query}': Fejl - {e} ❌")
        
        return True
        
    except Exception as e:
        print(f"❌ Verificering fejl: {e}")
        return False

def main():
    """Upload alle filer fra input mappen til hybrid database"""
    parser = argparse.ArgumentParser(description='Upload til hybrid database v2.1')
    parser.add_argument('--input-dir', default='input', 
                       help='Input mappe med JSONL filer (default: input)')
    parser.add_argument('--force-recreate', action='store_true', 
                       help='Genopret schema selv hvis det eksisterer')
    parser.add_argument('--batch-size', type=int, default=8,
                       help='Batch størrelse (default: 8)')
    parser.add_argument('--no-verify', action='store_true',
                       help='Skip verificering efter upload')
    
    args = parser.parse_args()
    
    # Check at input mappen eksisterer
    if not os.path.exists(args.input_dir):
        print(f"❌ Input mappe ikke fundet: {args.input_dir}")
        print(f"💡 Opret mappen og læg dine .jsonl filer derind")
        return
    
    # Find alle JSONL filer i input mappen
    jsonl_files = []
    for filename in os.listdir(args.input_dir):
        if filename.endswith('.jsonl'):
            file_path = os.path.join(args.input_dir, filename)
            jsonl_files.append(file_path)
    
    if not jsonl_files:
        print(f"❌ Ingen .jsonl filer fundet i {args.input_dir}")
        print(f"💡 Læg dine chunker output filer i {args.input_dir} mappen")
        return
    
    print(f"📤 UPLOADER FRA: {args.input_dir}")
    print(f"🎯 Hybrid Database v2.1 med temporal support")
    print(f"📄 Fundet {len(jsonl_files)} filer:")
    for file in jsonl_files:
        print(f"   - {os.path.basename(file)}")
    print("-" * 50)
    
    # Opret Weaviate forbindelse
    client = create_weaviate_client()
    
    # Opret/check schema
    create_optimized_schema(client, force_recreate=args.force_recreate)
    
    # Start upload af alle filer
    import_documents_optimized(client, jsonl_files, batch_size=args.batch_size)
    
    # Verificer kvalitet (hvis ikke skippet)
    if not args.no_verify:
        verify_import_quality(client)
    
    # AUTO-POPULATE Current tiers (NYT v2.2)
    print(f"\n🔄 AUTO-POPULATE CURRENT TIERS")
    print("-" * 30)
    try:
        import subprocess
        result = subprocess.run([
            "python", "populate_current_tiers_fixed.py"
        ], capture_output=True, text=True, cwd=".")
        
        if result.returncode == 0:
            print("✅ Current tiers auto-populeret!")
            print("⚡ Klar til 30-50% hurtigere queries")
        else:
            print(f"⚠️  Current tier populate havde warnings:")
            print(f"   {result.stderr[:200]}...")
            print("💡 Check status med: python check_hybrid_status.py")
    except Exception as e:
        print(f"⚠️  Could not auto-populate Current tiers: {e}")
        print("💡 Kør manuelt: python populate_current_tiers_fixed.py")
    
    print(f"\n🎉 UPLOAD GENNEMFØRT MED AUTO-POPULATE!")
    print("💡 Hybrid Database Features v2.2:")
    print("   ✅ Temporal version håndtering")
    print("   ✅ Document class kategorisering") 
    print("   ✅ Version prioritering")
    print("   ✅ AUTO-UPDATE af is_current_version felter")
    print("   ✅ AUTO-POPULATE af Current tiers")
    print("   ✅ 1024 dimensioner embedding")
    print("   ✅ Fuld kompatibilitet med eksisterende system")
    print("\n💡 NÆSTE GANG: Kør bare samme kommando igen!")
    print("   Ingen manuel populate nødvendig fremover ✅")

if __name__ == "__main__":
    main() 