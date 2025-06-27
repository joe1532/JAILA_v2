#!/usr/bin/env python3
"""
CLEAN DATABASE
Slet ukendt klasse og rens LegalDocument klassen
"""

import weaviate
import os

def clean_database():
    print("🧹 RENSER DATABASE")
    print("=" * 30)
    
    client = weaviate.Client(
        url='http://localhost:8080',
        additional_headers={'X-OpenAI-Api-Key': os.getenv('OPENAI_API_KEY')}
    )
    
    if not client.is_ready():
        print("❌ Weaviate ikke tilgængelig")
        return
    
    # Hent alle klasser
    schema = client.schema.get()
    classes = schema.get('classes', [])
    
    print(f"📊 Fundet {len(classes)} klasser:")
    for cls in classes:
        name = cls['class']
        try:
            result = client.query.aggregate(name).with_meta_count().do()
            count = result['data']['Aggregate'][name][0]['meta']['count']
            print(f"  📁 {name}: {count:,} objekter")
        except:
            print(f"  📁 {name}: Fejl ved count")
    
    print("\n🔍 IDENTIFICERER KLASSER TIL SLETNING...")
    
    # Find ukendte/uønskede klasser
    keep_classes = {
        'LegalDocument',
        'LigningslovenGraphDocument', 
        'KildeskattelovenGraphDocument',
        'EnhancedGraphDocument'
    }
    
    classes_to_delete = []
    for cls in classes:
        name = cls['class']
        if name not in keep_classes:
            classes_to_delete.append(name)
    
    # Slet ukendte klasser
    if classes_to_delete:
        print(f"\n🗑️  SLETTER UKENDTE KLASSER:")
        for class_name in classes_to_delete:
            try:
                print(f"   Sletter: {class_name}")
                client.schema.delete_class(class_name)
                print(f"   ✅ {class_name} slettet")
            except Exception as e:
                print(f"   ❌ Fejl ved sletning af {class_name}: {e}")
    else:
        print("\n✅ Ingen ukendte klasser fundet")
    
    # Rens LegalDocument klassen
    print(f"\n🧹 RENSER LEGALDOCUMENT KLASSEN...")
    try:
        # Check om LegalDocument findes
        if any(cls['class'] == 'LegalDocument' for cls in classes):
            # Slet alle objekter i LegalDocument
            result = client.batch.delete_objects(
                class_name="LegalDocument",
                where={
                    "operator": "Like",
                    "path": ["chunk_id"],
                    "valueText": "*"
                }
            )
            
            print(f"   ✅ LegalDocument objekter slettet")
            
            # Verificer sletning
            result = client.query.aggregate("LegalDocument").with_meta_count().do()
            count = result['data']['Aggregate']['LegalDocument'][0]['meta']['count']
            print(f"   📊 LegalDocument objekter tilbage: {count}")
            
        else:
            print("   ℹ️  LegalDocument klasse ikke fundet")
            
    except Exception as e:
        print(f"   ❌ Fejl ved rensning af LegalDocument: {e}")
    
    # Final status
    print(f"\n📊 FINAL STATUS:")
    schema = client.schema.get()
    classes = schema.get('classes', [])
    
    total_objects = 0
    for cls in classes:
        name = cls['class']
        try:
            result = client.query.aggregate(name).with_meta_count().do()
            count = result['data']['Aggregate'][name][0]['meta']['count']
            total_objects += count
            print(f"  📁 {name}: {count:,} objekter")
        except:
            print(f"  📁 {name}: Fejl ved count")
    
    print(f"\n✅ RENSNING FULDFØRT!")
    print(f"📊 Total objekter: {total_objects:,}")
    print(f"🎯 LegalDocument er nu klar til nye uploads")

if __name__ == "__main__":
    clean_database() 