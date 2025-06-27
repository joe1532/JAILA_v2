#!/usr/bin/env python3

print("Debug test started")

try:
    from juridisk_rag_langchain import MultihopJuridiskRAG
    print("Import OK")
    
    rag = MultihopJuridiskRAG(verbose=False)
    print("Init OK")
    
    result = rag.ask("Test")
    print(f"Result: {result}")
    
except Exception as e:
    import traceback
    print(f"Error: {e}")
    print(traceback.format_exc())

print("Debug test completed.") 