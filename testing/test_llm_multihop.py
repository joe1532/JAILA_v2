#!/usr/bin/env python3
"""
LLM-Guided Multi-hop RAG Test
Tests intelligent query decomposition using GPT-4o and evaluates chunk quality
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.simple_rag import SimpleRAG, RAGConfig
from core.llm.model_interfaces import OpenAIInterface
from core.llm.llm_config import LLMConfig, LLMModel
import time

class LLMGuidedMultihop:
    """LLM-guided multi-hop reasoning using GPT-4o"""
    
    def __init__(self):
        # Initialize LLM with GPT-4o
        llm_config = LLMConfig()
        self.llm = OpenAIInterface(
            config=llm_config,
            model=LLMModel.GPT4O,
            verbose=False
        )
        
        self.rag = SimpleRAG(RAGConfig(verbose=False, max_documents=4))
        
    def decompose_with_llm(self, query):
        """Use GPT-4o to intelligently decompose complex query"""
        
        decomposition_prompt = f"""Du er en ekspert i dansk skatteret og juridisk analyse. Din opgave er at analysere komplekse juridiske spørgsmål og opdele dem i logiske delspørgsmål.

ORIGINALT SPØRGSMÅL: "{query}"

Analyser spørgsmålet og identificer:
1. Hvilke juridiske koncepter skal forstås først
2. Hvilke specifikke paragraffer/bestemmelser skal undersøges
3. Hvilke sammenhænge/sammenligninger skal laves

Giv mig 2-4 delspørgsmål i logisk rækkefølge:

FORMAT:
1. [Grundlæggende spørgsmål]
2. [Specifikt spørgsmål]  
3. [Sammenligning/analyse]

Eksempel for "Hvad er forskellen mellem § 1 og § 7?":
1. Hvad er kildeskattelovens § 1?
2. Hvad er kildeskattelovens § 7?
3. Hvad er de konkrete forskelle mellem § 1 og § 7?"""

        response = self.llm.generate_text(
            prompt=decomposition_prompt,
            system_prompt="Du er en juridisk ekspert der laver intelligent query decomposition."
        )
        
        # Parse response to extract sub-questions
        lines = response.content.split('\n')
        sub_questions = []
        
        for line in lines:
            line = line.strip()
            if line and (line[0].isdigit() or line.startswith('-')):
                # Extract question after number/bullet
                question = line.split('.', 1)[1].strip() if '.' in line else line.split('-', 1)[1].strip()
                if question:
                    sub_questions.append(question)
        
        return sub_questions
    
    def evaluate_decomposition_quality(self, original_query, sub_questions):
        """Use GPT-4o to evaluate quality of decomposition"""
        
        evaluation_prompt = f"""Evaluer kvaliteten af denne query decomposition:

ORIGINALT SPØRGSMÅL: "{original_query}"

DELSPØRGSMÅL:
{chr(10).join([f'{i+1}. {q}' for i, q in enumerate(sub_questions)])}

Vurder på skala 1-5:
1. LOGISK RÆKKEFØLGE: Er spørgsmålene i den rigtige rækkefølge?
2. KOMPLETHED: Dækker delspørgsmålene det oprindelige spørgsmål fuldt ud?
3. RELEVANS: Er alle delspørgsmål relevante for det oprindelige spørgsmål?
4. SPECIFICITET: Er spørgsmålene tilstrækkeligt specifikke til at give brugbare svar?

Giv score og kort begrundelse for hver kategori.

FORMAT:
LOGISK RÆKKEFØLGE: [1-5] - [begrundelse]
KOMPLETHED: [1-5] - [begrundelse]  
RELEVANS: [1-5] - [begrundelse]
SPECIFICITET: [1-5] - [begrundelse]
SAMLET SCORE: [1-5]"""

        response = self.llm.generate_text(
            prompt=evaluation_prompt,
            system_prompt="Du er en juridisk ekspert der evaluerer quality af query decomposition."
        )
        
        return response.content
    
    def evaluate_chunk_relevance(self, sub_question, documents):
        """Use GPT-4o to evaluate if retrieved chunks are relevant"""
        
        doc_summaries = []
        for i, doc in enumerate(documents[:3], 1):  # Evaluate top 3
            content = doc.get('content', '')[:200]  # First 200 chars
            source = doc.get('source', 'Unknown')
            doc_summaries.append(f"Dokument {i} ({source}): {content}...")
        
        docs_text = '\n\n'.join(doc_summaries)
        
        evaluation_prompt = f"""Evaluer relevansen af de fundne dokumenter for dette spørgsmål:

SPØRGSMÅL: "{sub_question}"

FUNDNE DOKUMENTER:
{docs_text}

Vurder for hvert dokument:
1. RELEVANS (1-5): Hvor relevant er dokumentet for spørgsmålet?
2. SPECIFICITET (1-5): Indeholder det specifikke information til at besvare spørgsmålet?
3. JURIDISK AUTORITET (1-5): Er det fra en pålidelig juridisk kilde?

FORMAT:
Dokument 1: Relevans=[1-5], Specificitet=[1-5], Autoritet=[1-5] - [kort begrundelse]
Dokument 2: Relevans=[1-5], Specificitet=[1-5], Autoritet=[1-5] - [kort begrundelse]  
Dokument 3: Relevans=[1-5], Specificitet=[1-5], Autoritet=[1-5] - [kort begrundelse]

SAMLET VURDERING: [1-5] - [Er dokumentsættet tilstrækkeligt til at besvare spørgsmålet?]"""

        response = self.llm.generate_text(
            prompt=evaluation_prompt,
            system_prompt="Du er en juridisk ekspert der evaluerer document relevance."
        )
        
        return response.content
    
    def perform_evaluated_multihop(self, query):
        """Perform multi-hop with LLM evaluation at each step"""
        
        print(f"\n🧠 LLM-GUIDED MULTI-HOP ANALYSIS")
        print(f"Query: '{query}'")
        print("=" * 70)
        
        # Step 1: LLM-guided decomposition
        print("🔍 STEP 1: LLM-GUIDED QUERY DECOMPOSITION")
        sub_questions = self.decompose_with_llm(query)
        
        print(f"✅ Decomposed into {len(sub_questions)} sub-questions:")
        for i, q in enumerate(sub_questions, 1):
            print(f"   {i}. {q}")
        
        # Step 2: Evaluate decomposition quality
        print(f"\n📊 STEP 2: EVALUATING DECOMPOSITION QUALITY")
        decomp_evaluation = self.evaluate_decomposition_quality(query, sub_questions)
        print(f"🎯 LLM Evaluation:\n{decomp_evaluation}")
        
        # Step 3: Execute hops with chunk evaluation
        print(f"\n🔗 STEP 3: EXECUTING HOPS WITH CHUNK EVALUATION")
        
        hop_results = []
        for i, sub_question in enumerate(sub_questions[:3], 1):
            print(f"\n   🔍 HOP {i}: {sub_question}")
            
            # Search for documents
            response = self.rag.ask(sub_question)
            
            print(f"      📚 Found {len(response.sources)} documents")
            print(f"      📊 Confidence: {response.confidence:.2f}")
            
            # Evaluate chunk relevance with LLM
            chunk_evaluation = self.evaluate_chunk_relevance(sub_question, response.sources)
            print(f"      🎯 Chunk Relevance Evaluation:")
            print(f"         {chunk_evaluation[:200]}...")
            
            hop_results.append({
                'question': sub_question,
                'answer': response.answer,
                'confidence': response.confidence,
                'documents': response.sources,
                'chunk_evaluation': chunk_evaluation
            })
        
        # Step 4: Final synthesis evaluation
        print(f"\n🔄 STEP 4: SYNTHESIS EVALUATION")
        final_answer = self.synthesize_with_evaluation(query, hop_results)
        
        return {
            'original_query': query,
            'sub_questions': sub_questions,
            'decomposition_evaluation': decomp_evaluation,
            'hop_results': hop_results,
            'final_answer': final_answer
        }
    
    def synthesize_with_evaluation(self, original_query, hop_results):
        """Synthesize answer and evaluate completeness"""
        
        hop_summaries = []
        for hop in hop_results:
            hop_summaries.append(f"**{hop['question']}:** {hop['answer'][:150]}...")
        
        synthesis_prompt = f"""Syntetiser et komplet svar baseret på disse delanalyser:

ORIGINALT SPØRGSMÅL: "{original_query}"

DELANALYSER:
{chr(10).join(hop_summaries)}

Lav en sammenhængende konklusion der:
1. Besvarer det oprindelige spørgsmål fuldt ud
2. Integrerer information fra alle delanalyser
3. Fremhæver de vigtigste juridiske pointer
4. Giver praktiske implikationer

STRUKTUR:
**Hovedkonklusion:** [Direkte svar på spørgsmålet]
**Juridisk grundlag:** [Relevante bestemmelser]  
**Detaljeret analyse:** [Integration af delresultater]
**Praktiske konsekvenser:** [Hvad det betyder i praksis]"""

        response = self.llm.generate_text(
            prompt=synthesis_prompt,
            system_prompt="Du er en juridisk ekspert der laver comprehensive synthesis."
        )
        
        print(f"📄 Final Synthesized Answer: {response.content[:300]}...")
        return response.content

def test_llm_guided_multihop():
    """Test LLM-guided multi-hop with quality evaluation"""
    
    print("🧠 TESTING LLM-GUIDED MULTI-HOP RAG")
    print("=" * 80)
    
    multihop = LLMGuidedMultihop()
    
    # Test cases designed to test different aspects
    test_cases = [
        {
            "query": "Hvad er forskellen mellem kildeskattelovens § 1 og § 7?",
            "type": "COMPARISON", 
            "focus": "Tests if LLM can properly decompose comparison queries"
        },
        {
            "query": "Hvordan påvirker bopæl skattepligten og hvilke praktiske konsekvenser har det?",
            "type": "CAUSAL_WITH_IMPLICATIONS",
            "focus": "Tests complex causal reasoning with practical implications"  
        },
        {
            "query": "Hvilke regler gælder for personalegoder fra arbejdsgiver og hvordan beregnes skatten?",
            "type": "MULTI_ASPECT",
            "focus": "Tests multi-aspect queries requiring different legal areas"
        }
    ]
    
    results = []
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n🧪 TEST CASE {i}: {test_case['type']}")
        print(f"Focus: {test_case['focus']}")
        print("=" * 60)
        
        try:
            start_time = time.time()
            result = multihop.perform_evaluated_multihop(test_case["query"])
            execution_time = time.time() - start_time
            
            result['execution_time'] = execution_time
            result['test_type'] = test_case['type']
            results.append(result)
            
            print(f"✅ Test {i} completed in {execution_time:.1f}s")
            
        except Exception as e:
            print(f"❌ Test {i} failed: {e}")
            import traceback
            traceback.print_exc()
    
    # Overall evaluation
    print(f"\n📊 OVERALL LLM-GUIDED MULTI-HOP EVALUATION")
    print("=" * 60)
    
    for i, result in enumerate(results, 1):
        print(f"Test {i} ({result['test_type']}):")
        print(f"   Sub-questions: {len(result['sub_questions'])}")
        print(f"   Execution time: {result['execution_time']:.1f}s")
        print(f"   Decomposition quality: Evaluated by LLM")
        print(f"   Chunk relevance: Evaluated per hop")
        print()
    
    return results

if __name__ == "__main__":
    print("🚀 STARTING LLM-GUIDED MULTI-HOP TESTING")
    print("Using GPT-4o-2024-08-06 for intelligent decomposition and evaluation")
    print("=" * 80)
    
    results = test_llm_guided_multihop()
    
    print(f"\n🎯 LLM-GUIDED MULTI-HOP TESTING COMPLETED!")
    print(f"   Tested: Query decomposition quality")
    print(f"   Tested: Sub-question relevance") 
    print(f"   Tested: Chunk retrieval accuracy")
    print(f"   Tested: Answer synthesis quality") 