# -*- coding: utf-8 -*-
"""
SHOW METADATA EXAMPLE - Demonstrate hvor metadata tracking kan ses
"""

import sys
import os
sys.path.append(os.path.dirname(__file__))
import json

from juridisk_rag_langchain import MultihopJuridiskRAG, LangChainRAGConfig

def show_metadata_locations():
    """Show user exactly where metadata tracking can be found"""
    
    print("📋 HVOR KAN DU SE METADATA TRACKING?")
    print("=" * 60)
    
    # Create config with decomposition enabled
    config = LangChainRAGConfig(
        enable_query_decomposition=True,
        auto_decompose_complex_queries=True,
        enable_llm_decomposition=False,
        decomposition_complexity_threshold="medium"
    )
    
    # Initialize RAG system with minimal verbosity
    rag = MultihopJuridiskRAG(config=config, verbose=False)
    
    # Test simple question first
    question = "Hvad er bundfradrag?"
    print(f"🔍 Testing simple question: {question}")
    
    try:
        result = rag.ask(question)
        
        print("\n📊 1. I PYTHON RESULT OBJEKTET:")
        print("-" * 40)
        
        # Show metadata in the result object
        if 'advanced_metadata' in result:
            print("✅ advanced_metadata:")
            for key, value in result['advanced_metadata'].items():
                print(f"   {key}: {value}")
        
        if 'token_usage' in result:
            print("✅ token_usage:")
            for key, value in result['token_usage'].items():
                print(f"   {key}: {value}")
        
        if 'tracking' in result:
            print("✅ tracking:")
            for key, value in result['tracking'].items():
                if key == 'markdown_file':
                    print(f"   {key}: {value}")
                else:
                    print(f"   {key}: {value}")
        
        print(f"\n📁 2. I OUTPUT FILER:")
        print("-" * 40)
        print(f"✅ Markdown fil gemt som: {result.get('tracking', {}).get('markdown_file', 'N/A')}")
        print(f"✅ Output directory: JAILA/output_svar/")
        
        return result
        
    except Exception as e:
        print(f"❌ ERROR: {e}")
        return None

def show_detailed_metadata_structure():
    """Show the complete metadata structure"""
    
    print("\n\n🔍 KOMPLET METADATA STRUKTUR:")
    print("=" * 60)
    
    metadata_structure = {
        "advanced_metadata": {
            "complexity": "simple/medium/complex - Query kompleksitet",
            "processing_method": "decomposition/standard_multihop - Hvordan blev query behandlet",
            "decomposition_used": "True/False - OM decomposition faktisk blev brugt",
            "decomposition_available": "True/False - OM decomposition er enabled",
            "visualization_available": "True/False - OM visualization er enabled"
        },
        "decomposition_metadata": {
            "complexity": "Query kompleksitet niveau",
            "question_type": "comparative/factual/legal - Type af spørgsmål",
            "sub_questions": "Liste af genererede sub-spørgsmål",
            "processing_method": "decomposition - Bekræfter decomposition blev brugt",
            "llm_enhanced": "True/False - OM LLM blev brugt til decomposition",
            "decomposition_method": "rule_based/llm - Hvilken metode blev brugt"
        },
        "decomposition_results": {
            "successful_sub_questions": "Antal sub-spørgsmål der lykkedes",
            "synthesis_used": "True/False - OM synthesis blev brugt",
            "total_sub_questions": "Totalt antal sub-spørgsmål genereret",
            "processing_time": "Tid brugt på decomposition"
        },
        "token_usage": {
            "tokens_this_question": "Tokens brugt på dette spørgsmål",
            "cost_this_question": "Omkostning for dette spørgsmål i USD",
            "total_session_tokens": "Totale tokens i hele session",
            "total_session_cost": "Total omkostning for session i USD"
        },
        "tracking": {
            "session_id": "Unik session ID",
            "markdown_file": "Path til tracking markdown fil",
            "tracking_enabled": "True/False - OM tracking er aktiveret"
        }
    }
    
    print(json.dumps(metadata_structure, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    result = show_metadata_locations()
    show_detailed_metadata_structure()
    
    print("\n\n🎯 SAMMENFATNING - HVOR FINDER DU METADATA:")
    print("=" * 60)
    print("1. 📄 I OUTPUT MARKDOWN FILER - JAILA/output_svar/[timestamp]_[question].md")
    print("   - Indeholder basis metadata: multihop, kilder, confidence, response tid")
    print()
    print("2. 📋 I TRACKING FILER - JAILA/output_svar/query_[session_id]_[question].md")
    print("   - Indeholder detaljeret tracking: decomposition steps, search queries, documents")
    print()
    print("3. 🐍 I PYTHON RESULT OBJECT - Når du kalder rag.ask(question)")
    print("   - result['advanced_metadata'] - Decomposition og processing info")
    print("   - result['token_usage'] - Token forbrug og omkostninger") 
    print("   - result['tracking'] - Session info og tracking fil location")
    print()
    print("4. 💻 I CONSOLE OUTPUT - Under system kørsel")
    print("   - Real-time tracking info og debug messages")
    print()
    print("🔍 TIP: Brug result['advanced_metadata']['decomposition_used'] til at se om decomposition blev brugt!") 