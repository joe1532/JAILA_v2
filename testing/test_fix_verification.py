#!/usr/bin/env python3
# Test verification for the prompt template fix

from core.simple_rag import SimpleRAG

def test_simple_rag():
    print("Testing Simple RAG after template fix...")
    rag = SimpleRAG()
    result = rag.ask("Hvad er kildeskattelovens paragraf 1?")
    
    if "Beklager, kunne ikke generere svar" in result.answer:
        print("ERROR: Still getting template errors")
        print("Error message:", result.answer)
        return False
    else:
        print("SUCCESS: Simple RAG is working")
        print("Answer length:", len(result.answer), "characters")
        return True

if __name__ == "__main__":
    test_simple_rag() 