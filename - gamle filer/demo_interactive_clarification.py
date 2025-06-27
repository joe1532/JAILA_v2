#!/usr/bin/env python3
"""
DEMO: Interactive Clarification System
=====================================
Demonstrerer hvordan RAG'en kan stille opklarende spørgsmål
når der mangler informationer til at besvare spørgsmål korrekt.
"""

import sys
import os
sys.path.append("JAILA")

from JAILA.juridisk_rag_langchain import MultihopJuridiskRAG, LangChainRAGConfig

def demo_interactive_clarification():
    """Demo af interactive clarification workflow"""
    
    print("🤝 DEMO: Interactive Clarification System")
    print("=" * 50)
    
    # Setup RAG med clarification enabled
    config = LangChainRAGConfig(
        enable_interactive_clarification=True,
        max_clarifying_questions=3,
        clarification_gap_threshold="medium"
    )
    
    try:
        rag = MultihopJuridiskRAG(config=config, verbose=True)
        
        # Test spørgsmål der mangler vigtige detaljer
        incomplete_questions = [
            "Skal jeg betale skat af firmabil?",  # Mangler: anvendelse, leasingaftale, etc.
            "Kan jeg fratrække hjemmekontor?",    # Mangler: omfang, type arbejde, etc.
            "Hvornår beskattes aktiegevinster?",  # Mangler: ejertid, type aktier, etc.
        ]
        
        for i, question in enumerate(incomplete_questions, 1):
            print(f"\n🔍 TEST {i}: Interactive Clarification")
            print("=" * 40)
            print(f"Spørgsmål: {question}")
            
            # Step 1: Ask with clarification
            result = rag.ask_with_clarification(question, interactive=True)
            
            if result.get('requires_clarification'):
                print(f"\n❓ RAG'en har identificeret manglende informationer!")
                print(f"📊 Informationshuller: {len(result.get('information_gaps', []))}")
                
                # Show preliminary answer
                print(f"\n📝 FORELØBIGT SVAR:")
                print(result.get('preliminary_answer', '')[:200] + "...")
                
                # Show clarifying questions
                questions = result.get('clarification_questions', [])
                print(f"\n❓ OPKLARENDE SPØRGSMÅL ({len(questions)}):")
                
                for j, q in enumerate(questions, 1):
                    print(f"\n{j}. {q['question']}")
                    print(f"   Type: {q['type']}")
                    print(f"   Prioritet: {q['priority']}/5")
                    if q.get('examples'):
                        print(f"   Eksempler: {', '.join(q['examples'][:2])}")
                
                # Create clarification session
                session_id = rag.create_clarification_session(question, result)
                print(f"\n📋 Session oprettet: {session_id}")
                
                # Simulate user responses
                if question == "Skal jeg betale skat af firmabil?":
                    user_responses = [
                        "Jeg bruger bilen både til arbejde og privat, cirka 60% erhverv",
                        "Bil er leaset af firmaet, jeg betaler ikke selv for den",
                        "Jeg har haft bilen i 18 måneder"
                    ]
                elif question == "Kan jeg fratrække hjemmekontor?":
                    user_responses = [
                        "Jeg arbejder hjemmefra 3 dage om ugen som konsulent",
                        "Har dedikeret kontor på 15 m² kun til arbejde",
                        "Mit firma dækker ikke hjemmekontor omkostninger"
                    ]
                else:  # aktiegevinster
                    user_responses = [
                        "Jeg har ejet aktierne i mere end 3 år",
                        "Det er almindelige børsnoterede aktier",
                        "Jeg er privatperson, ikke erhvervsdrivende"
                    ]
                
                print(f"\n💬 SIMULEREDE BRUGER SVAR:")
                for j, response in enumerate(user_responses[:len(questions)]):
                    print(f"{j+1}. {response}")
                    rag.answer_clarification_question(session_id, j, response)
                
                # Get session status
                status = rag.get_clarification_status(session_id)
                print(f"\n📊 Session status: {status['completion_rate']:.1%} færdig")
                
                # Finalize and get enhanced answer
                print(f"\n🔄 Genererer forbedret svar med brugeroplysninger...")
                enhanced_result = rag.finalize_clarification(session_id)
                
                print(f"\n✅ FORBEDRET SVAR:")
                print("-" * 30)
                print(enhanced_result.get('answer', ''))
                
                # Show improvement metadata
                clarif_meta = enhanced_result.get('clarification_metadata', {})
                print(f"\n📈 FORBEDRING:")
                print(f"   Spørgsmål besvaret: {clarif_meta.get('questions_answered', 0)}")
                print(f"   Completion rate: {clarif_meta.get('completion_rate', 0):.1%}")
                print(f"   Enhanced context: {clarif_meta.get('enhanced_context_used', False)}")
                
            else:
                print("✅ Ingen clarification nødvendig - komplet svar leveret")
                print(f"📝 SVAR: {result.get('answer', '')[:200]}...")
            
            print("\n" + "="*50)
        
    except Exception as e:
        print(f"❌ Demo fejl: {e}")
        import traceback
        print(traceback.format_exc())

def demo_manual_clarification():
    """Manual demo hvor brugeren selv svarer"""
    
    print("\n🎮 MANUAL DEMO: Interactive Clarification")
    print("=" * 50)
    
    config = LangChainRAGConfig(
        enable_interactive_clarification=True,
        max_clarifying_questions=3
    )
    
    try:
        rag = MultihopJuridiskRAG(config=config, verbose=True)
        
        question = input("Stil et juridisk spørgsmål: ").strip()
        
        if not question:
            print("Ingen spørgsmål indtastet")
            return
        
        # Ask with clarification
        result = rag.ask_with_clarification(question, interactive=True)
        
        if result.get('requires_clarification'):
            print(f"\n❓ Jeg har brug for flere oplysninger for at give et præcist svar")
            
            # Show preliminary answer
            print(f"\n📝 FORELØBIGT SVAR:")
            print(result.get('preliminary_answer', ''))
            
            # Show clarifying questions
            questions = result.get('clarification_questions', [])
            print(f"\n❓ OPKLARENDE SPØRGSMÅL:")
            
            for j, q in enumerate(questions, 1):
                print(f"\n{j}. {q['question']}")
                if q.get('examples'):
                    print(f"   Eksempler: {', '.join(q['examples'][:2])}")
            
            # Create session
            session_id = rag.create_clarification_session(question, result)
            
            # Collect user responses
            print(f"\nBesvar venligst spørgsmålene (skriv 'skip' for at springe over):")
            
            for j, q in enumerate(questions):
                user_response = input(f"\n{j+1}. {q['question']}\nDit svar: ").strip()
                
                if user_response.lower() != 'skip' and user_response:
                    rag.answer_clarification_question(session_id, j, user_response)
            
            # Generate enhanced answer
            print(f"\n🔄 Genererer forbedret svar...")
            enhanced_result = rag.finalize_clarification(session_id)
            
            print(f"\n✅ FORBEDRET SVAR:")
            print("=" * 40)
            print(enhanced_result.get('answer', ''))
            
        else:
            print("✅ Komplet svar baseret på tilgængelige informationer:")
            print(result.get('answer', ''))
        
    except Exception as e:
        print(f"❌ Manual demo fejl: {e}")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "manual":
        demo_manual_clarification()
    else:
        demo_interactive_clarification() 