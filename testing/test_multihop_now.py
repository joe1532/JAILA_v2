#!/usr/bin/env python3

# Test multihop RAG after the fix
try:
    from core.multihop_rag import MultihopRAG
    
    print("Initializing MultihopRAG...")
    rag = MultihopRAG()
    
    print("Testing with a simple query...")
    result = rag.ask("Hvad er skattepligt efter kildeskatteloven?")
    
    print(f"Complexity: {result.complexity.value}")
    print(f"Sub-questions: {len(result.sub_questions)}")
    print(f"Hops: {len(result.hop_results)}")
    
    # Check each hop
    for i, hop in enumerate(result.hop_results):
        if "Beklager, kunne ikke generere svar" in hop.answer:
            print(f"ERROR in hop {i+1}: {hop.answer}")
        else:
            print(f"Hop {i+1} SUCCESS: {len(hop.answer)} chars")
    
    # Check final answer
    if "Beklager, kunne ikke generere svar" in result.final_answer:
        print(f"ERROR in final answer: {result.final_answer}")
    else:
        print(f"Final answer SUCCESS: {len(result.final_answer)} chars")
        
except Exception as e:
    print(f"ERROR: {e}")
    import traceback
    traceback.print_exc() 