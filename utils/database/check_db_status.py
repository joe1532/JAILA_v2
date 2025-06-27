#!/usr/bin/env python3
"""
CHECK DATABASE STATUS
Checker den aktuelle status på Weaviate databasen
"""

import weaviate
import os

try:
    client = weaviate.Client(
        url='http://localhost:8080',
        additional_headers={'X-OpenAI-Api-Key': os.getenv('OPENAI_API_KEY')}
    )
    
    if not client.is_ready():
        print('❌ Weaviate ikke tilgængelig')
        exit()
    
    print('✅ WEAVIATE DATABASE STATUS')
    print('=' * 40)
    
    # Hent schema
    schema = client.schema.get()
    classes = schema.get('classes', [])
    
    print(f'📊 AKTIVE KLASSER: {len(classes)}')
    print()
    
    total_objects = 0
    
    for cls in classes:
        name = cls['class']
        
        # Hent antal objekter
        try:
            result = client.query.aggregate(name).with_meta_count().do()
            count = result.get('data', {}).get('Aggregate', {}).get(name, [{}])[0].get('meta', {}).get('count', 0)
            total_objects += count
            
            # Check embedding model
            vectorizer = cls.get('moduleConfig', {}).get('text2vec-openai', {})
            model = vectorizer.get('model', 'N/A')
            dimensions = vectorizer.get('dimensions', 'default')
            
            print(f'📁 {name}:')
            print(f'   • Objekter: {count:,}')
            print(f'   • Model: {model}')
            print(f'   • Dimensioner: {dimensions}')
            
            # Vis et eksempel dokument hvis der er data
            if count > 0:
                try:
                    sample = client.query.get(name, ['chunk_id', 'title', 'law_version', 'effective_from']).with_limit(1).do()
                    docs = sample.get('data', {}).get('Get', {}).get(name, [])
                    if docs:
                        doc = docs[0]
                        print(f'   📄 Eksempel: {doc.get("chunk_id", "N/A")[:20]}...')
                        if doc.get('title'):
                            print(f'      Titel: {doc.get("title")}')
                        if doc.get('law_version'):
                            print(f'      Version: {doc.get("law_version")}')
                        if doc.get('effective_from'):
                            print(f'      Gyldig fra: {doc.get("effective_from")}')
                except:
                    pass
            
            print()
            
        except Exception as e:
            print(f'📁 {name}: Fejl ved hentning af data - {e}')
            print()
    
    print('=' * 40)
    print(f'📊 TOTAL OBJEKTER: {total_objects:,}')
    print()
    
    # Test søgning hvis der er data
    if total_objects > 0:
        print('🔍 TEST SØGNING:')
        
        # Test LegalDocument hvis den findes
        if any(cls['class'] == 'LegalDocument' for cls in classes):
            try:
                result = client.query.get('LegalDocument', ['chunk_id', 'title', 'topic']).with_near_text({
                    'concepts': ['aktier']
                }).with_limit(3).do()
                
                docs = result.get('data', {}).get('Get', {}).get('LegalDocument', [])
                print(f'  ✅ LegalDocument søgning: {len(docs)} resultater for "aktier"')
                
                for i, doc in enumerate(docs):
                    print(f'     {i+1}. {doc.get("topic", "N/A")} - {doc.get("title", "N/A")[:50]}...')
                
            except Exception as e:
                print(f'  ❌ LegalDocument søgning fejlede: {e}')
        
        print()
    else:
        print('ℹ️  Ingen data i databasen endnu')

except Exception as e:
    print(f'❌ Database fejl: {e}')
    print('💡 Sørg for at Weaviate kører på http://localhost:8080') 