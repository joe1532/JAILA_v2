#!/usr/bin/env python3
"""
Debug database class inconsistency
"""

import weaviate

def inspect_database_classes():
    """Inspect both LegalDocument and EnhancedGraphDocument classes"""
    print("🔍 DATABASE CLASSES INSPECTION")
    print("=" * 60)
    
    try:
        client = weaviate.Client('http://localhost:8080')
        
        # Check schema
        schema = client.schema.get()
        classes = {cls['class']: cls for cls in schema['classes']}
        
        print("Available classes:")
        for class_name in classes:
            print(f"  📁 {class_name}")
        
        # Inspect LegalDocument
        if 'LegalDocument' in classes:
            print(f"\n1️⃣ LEGALDOCUMENT CLASS")
            print("-" * 40)
            
            # Count total documents
            result = client.query.aggregate("LegalDocument").with_meta_count().do()
            count = result['data']['Aggregate']['LegalDocument'][0]['meta']['count']
            print(f"Total documents: {count}")
            
            # Sample some documents
            result = client.query.get("LegalDocument", [
                "chunk_id", "paragraph", "text", "document_type"
            ]).with_limit(5).do()
            
            docs = result.get('data', {}).get('Get', {}).get('LegalDocument', [])
            print(f"Sample documents: {len(docs)}")
            for doc in docs:
                para = doc.get('paragraph', 'N/A')
                dtype = doc.get('document_type', 'N/A')
                chunk_id = doc.get('chunk_id', 'N/A')
                print(f"  - [{para}] {chunk_id} ({dtype})")
        
        # Inspect EnhancedGraphDocument  
        if 'EnhancedGraphDocument' in classes:
            print(f"\n2️⃣ ENHANCEDGRAPHDOCUMENT CLASS")
            print("-" * 40)
            
            # Count total documents
            result = client.query.aggregate("EnhancedGraphDocument").with_meta_count().do()
            count = result['data']['Aggregate']['EnhancedGraphDocument'][0]['meta']['count']
            print(f"Total documents: {count}")
            
            # Sample some documents
            result = client.query.get("EnhancedGraphDocument", [
                "chunk_id", "paragraph", "content", "entity_type"
            ]).with_limit(10).do()
            
            docs = result.get('data', {}).get('Get', {}).get('EnhancedGraphDocument', [])
            print(f"Sample documents: {len(docs)}")
            for doc in docs:
                para = doc.get('paragraph', 'N/A')
                entity_type = doc.get('entity_type', 'N/A')
                chunk_id = doc.get('chunk_id', 'N/A')
                content = doc.get('content', '')[:30] + "..." if doc.get('content', '') else 'N/A'
                print(f"  - [{para}] {chunk_id} ({entity_type}): {content}")
                
            # Check for kildeskat content
            print(f"\nSearching for kildeskat in EnhancedGraphDocument:")
            result = client.query.get("EnhancedGraphDocument", [
                "chunk_id", "paragraph", "content"
            ]).with_where({
                "path": ["content"],
                "operator": "Like", 
                "valueText": "*kildeskat*"
            }).with_limit(5).do()
            
            docs = result.get('data', {}).get('Get', {}).get('EnhancedGraphDocument', [])
            print(f"Kildeskat documents: {len(docs)}")
            for doc in docs:
                para = doc.get('paragraph', 'N/A')
                chunk_id = doc.get('chunk_id', 'N/A')
                print(f"  ✓ [{para}] {chunk_id}")
        
        print(f"\n3️⃣ CROSS-CLASS ANALYSIS")
        print("-" * 40)
        
        # Check for § 1 in both classes
        for class_name in ['LegalDocument', 'EnhancedGraphDocument']:
            if class_name in classes:
                text_field = 'text' if class_name == 'LegalDocument' else 'content'
                
                result = client.query.get(class_name, ["chunk_id", "paragraph", text_field]).with_where({
                    "path": ["paragraph"],
                    "operator": "Equal",
                    "valueText": "§ 1"
                }).with_limit(3).do()
                
                docs = result.get('data', {}).get('Get', {}).get(class_name, [])
                print(f"{class_name} § 1 documents: {len(docs)}")
                for doc in docs:
                    chunk_id = doc.get('chunk_id', 'N/A')
                    print(f"  - {chunk_id}")
        
        return True
        
    except Exception as e:
        print(f"❌ Database inspection failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    inspect_database_classes() 