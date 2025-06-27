#!/usr/bin/env python3
import weaviate

def quick_db_check():
    print("🔍 QUICK DATABASE STATUS CHECK")
    print("=" * 50)
    
    try:
        client = weaviate.Client("http://localhost:8080")
        schema = client.schema.get()
        
        print(f"📊 AKTIVE KLASSER: {len(schema['classes'])}")
        
        total_docs = 0
        for cls in schema['classes']:
            class_name = cls['class']
            try:
                result = client.query.aggregate(class_name).with_meta_count().do()
                count = result['data']['Aggregate'][class_name][0]['meta']['count']
                total_docs += count
                
                if count > 0:
                    print(f"📁 {class_name}: {count} objekter")
                    
                    # For LegalDocument, show a sample
                    if class_name == "LegalDocument" and count > 0:
                        sample = client.query.get(class_name, ["title", "topic", "chunk_id"]).with_limit(1).do()
                        docs = sample.get("data", {}).get("Get", {}).get(class_name, [])
                        if docs:
                            doc = docs[0]
                            print(f"   📄 Eksempel: {doc.get('chunk_id', 'N/A')[:20]}...")
                            print(f"      Titel: {doc.get('title', 'N/A')}")
                            print(f"      Topic: {doc.get('topic', 'N/A')}")
                            
            except Exception as e:
                print(f"📁 {class_name}: Fejl - {e}")
        
        print(f"\n📊 TOTAL OBJEKTER: {total_docs:,}")
        
        if total_docs == 0:
            print("❌ INGEN DATA I DATABASEN!")
            print("🔧 LØSNING: Upload data med korrekt script")
        else:
            print("✅ Database indeholder data")
            
    except Exception as e:
        print(f"❌ Database fejl: {e}")

if __name__ == "__main__":
    quick_db_check() 