#!/usr/bin/env python3

# Simple test to verify the template fix
try:
    from core.simple_rag import SimpleRAG
    
    print("Initializing SimpleRAG...")
    rag = SimpleRAG()
    
    print("Testing with a simple query...")
    result = rag.ask("Hvad er kildeskattelovens § 1?")
    
    if "Beklager, kunne ikke generere svar" in result.answer:
        print("ERROR: Template issue still exists")
        print("Error:", result.answer)
    else:
        print("SUCCESS: Template fix is working")
        print(f"Answer length: {len(result.answer)} characters")
        
except Exception as e:
    print(f"ERROR: {e}") 