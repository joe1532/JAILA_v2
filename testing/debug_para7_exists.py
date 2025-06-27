#!/usr/bin/env python3
"""
Quick test: Does § 7 exist in LegalDocument?
"""

import weaviate

def check_para7_existence():
    """Check if § 7 exists in LegalDocument database"""
    print("🔍 CHECKING § 7 EXISTENCE IN LEGALDOCUMENT")
    print("=" * 50)
    
    try:
        client = weaviate.Client('http://localhost:8080')
        
        # Test multiple formats
        para_formats = ["§ 7", "7", "§7"]
        
        for para_format in para_formats:
            print(f"\nSearching for: '{para_format}'")
            
            # Equal search
            result = client.query.get("LegalDocument", [
                "chunk_id", "paragraph", "text"
            ]).with_where({
                "path": ["paragraph"],
                "operator": "Equal",
                "valueText": para_format
            }).with_limit(5).do()
            
            docs = result.get('data', {}).get('Get', {}).get('LegalDocument', [])
            print(f"  Equal search: {len(docs)} docs")
            
            # Like search
            result = client.query.get("LegalDocument", [
                "chunk_id", "paragraph", "text"
            ]).with_where({
                "path": ["paragraph"],
                "operator": "Like",
                "valueText": f"*{para_format}*"
            }).with_limit(5).do()
            
            docs = result.get('data', {}).get('Get', {}).get('LegalDocument', [])
            print(f"  Like search: {len(docs)} docs")
            
            for doc in docs[:2]:
                print(f"    - {doc.get('chunk_id', 'N/A')}: [{doc.get('paragraph', 'N/A')}]")
        
        # Check all paragraphs containing "7"
        print(f"\nSearching for any paragraph containing '7':")
        result = client.query.get("LegalDocument", [
            "chunk_id", "paragraph"
        ]).with_where({
            "path": ["paragraph"],
            "operator": "Like",
            "valueText": "*7*"
        }).with_limit(10).do()
        
        docs = result.get('data', {}).get('Get', {}).get('LegalDocument', [])
        print(f"Found {len(docs)} docs with '7' in paragraph")
        
        # Group by paragraph value
        paragraphs = {}
        for doc in docs:
            para = doc.get('paragraph', 'N/A')
            paragraphs[para] = paragraphs.get(para, 0) + 1
        
        print("Paragraph distribution:")
        for para, count in sorted(paragraphs.items()):
            print(f"  {para}: {count} docs")
        
        return len(docs) > 0
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

if __name__ == "__main__":
    check_para7_existence() 