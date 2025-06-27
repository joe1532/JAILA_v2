#!/usr/bin/env python3
import weaviate

def check_all_classes():
    print("🔍 CHECKING ALL WEAVIATE CLASSES")
    print("=" * 50)
    
    client = weaviate.Client("http://localhost:8080")
    
    # Get all classes
    schema = client.schema.get()
    classes = schema.get('classes', [])
    
    total_objects = 0
    classes_with_data = []
    
    for cls in classes:
        class_name = cls['class']
        try:
            # Count objects in this class
            result = client.query.aggregate(class_name).with_meta_count().do()
            count = result.get('data', {}).get('Aggregate', {}).get(class_name, [{}])[0].get('meta', {}).get('count', 0)
            
            total_objects += count
            
            if count > 0:
                classes_with_data.append((class_name, count))
                print(f"📁 {class_name}: {count} objekter")
                
                # Check for § 33A specifically in this class
                try:
                    search_result = (client.query
                                   .get(class_name, ["title", "content"])
                                   .with_where({
                                       "path": ["content"],
                                       "operator": "Like", 
                                       "valueText": "*§ 33A*"
                                   })
                                   .with_limit(3)
                                   .do())
                    
                    docs = search_result.get("data", {}).get("Get", {}).get(class_name, [])
                    if docs:
                        print(f"   ✅ FOUND § 33A: {len(docs)} resultater!")
                        for doc in docs[:1]:
                            content_preview = doc.get("content", "")[:100] + "..."
                            print(f"   📄 {content_preview}")
                    else:
                        print(f"   ❌ Ingen § 33A fundet")
                        
                except Exception as e:
                    print(f"   ⚠️ Kunne ikke søge efter § 33A: {e}")
            else:
                print(f"📁 {class_name}: {count} objekter (tom)")
                
        except Exception as e:
            print(f"❌ Fejl ved {class_name}: {e}")
    
    print(f"\n📊 SAMMENFATNING:")
    print(f"Total objekter i alle klasser: {total_objects}")
    print(f"Klasser med data: {len(classes_with_data)}")
    for class_name, count in classes_with_data:
        print(f"  • {class_name}: {count}")

if __name__ == "__main__":
    check_all_classes() 