#!/usr/bin/env python3
"""
PURE CUSTOM RAG - Samme funktionalitet som LangChain version men uden dependencies

Viser hvordan din eksisterende SearchEngine kan bruges direkte uden LangChain
"""

import os
import json
import time
from typing import List, Dict, Optional
from dataclasses import dataclass
from dotenv import load_dotenv
import openai

# Import din eksisterende søgemaskine (INGEN ÆNDRINGER NØDVENDIGE!)
from search_engine import SearchEngine

load_dotenv()

@dataclass
class SearchResult:
    """Simpel erstatning for LangChain Document"""
    content: str
    metadata: Dict
    source_reference: str

class CustomJuridiskRAG:
    """
    Pure custom RAG implementation - samme funktionalitet som LangChain version
    """
    
    def __init__(self, weaviate_url: str = "http://localhost:8080", verbose: bool = True):
        self.verbose = verbose
        
        # Din eksisterende SearchEngine - INGEN ÆNDRINGER!
        self.search_engine = SearchEngine(weaviate_url=weaviate_url, verbose=verbose)
        
        # OpenAI client direkte (erstatter ChatOpenAI)
        self.openai_client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        
    def search_documents(self, query: str, max_docs: int = 5) -> List[SearchResult]:
        """
        Wrapper omkring din SearchEngine - MINIMAL ÆNDRING fra WeaviateRetriever
        """
        # Brug din eksisterende søgemaskine
        search_results = self.search_engine.search(
            query=query,
            limit=max_docs,
            search_type="auto"  # Din intelligente auto-detection
        )
        
        # Konverter til SearchResult format (samme som LangChain Document)
        documents = []
        for result in search_results:
            # Byg reference string (samme logik som før)
            reference = self._build_reference_string(result)
            
            # Byg content med reference (samme som før)
            content = result.get('text', '')
            if result.get('paragraph'):
                content = f"[{reference}]\n\n{content}"
            
            doc = SearchResult(
                content=content,
                metadata={
                    "chunk_id": result.get('chunk_id', ''),
                    "title": result.get('title', ''),
                    "paragraph": result.get('paragraph', ''),
                    "type": result.get('type', ''),
                    "reference": reference
                },
                source_reference=reference
            )
            documents.append(doc)
        
        return documents
    
    def _build_reference_string(self, result: Dict) -> str:
        """Samme logik som i LangChain version"""
        parts = []
        if result.get('title'):
            parts.append(result.get('title'))
        if result.get('paragraph'):
            parts.append(result.get('paragraph'))
        if result.get('stk'):
            parts.append(f"stk. {result.get('stk')}")
        if result.get('nr'):
            parts.append(f"nr. {result.get('nr')}")
        
        return ", ".join(parts) if parts else "N/A"
    
    def generate_answer(self, question: str, documents: List[SearchResult]) -> str:
        """
        Direkte LLM call - erstatter LangChain chain
        """
        # Format dokumenter (samme logik som før)
        docs_text = self._format_documents_for_prompt(documents)
        
        # Prompt (kan være f-string i stedet for PromptTemplate)
        prompt = f"""
Du er ekspert i dansk skatteret. Besvar følgende spørgsmål baseret på dokumenterne.

VIGTIGE CITATIONSINSTRUKSER:
- CITER FAKTISKE KILDER: Brug faktiske kildehenvisninger (f.eks. "KSL § 2, stk. 1") IKKE generiske henvisninger som "dokument 1"
- Brug formatet: "Ifølge [faktisk kildehenvisning]..." eller "Som anført i [faktisk kildehenvisning]..."

SPØRGSMÅL: {question}

DOKUMENTER:
{docs_text}

SVAR MED FAKTISKE KILDEHENVISNINGER:
"""
        
        # Direkte OpenAI API call (erstatter self.llm.invoke())
        response = self.openai_client.chat.completions.create(
            model="gpt-4o-2024-08-06",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=2000
        )
        
        return response.choices[0].message.content
    
    def _format_documents_for_prompt(self, documents: List[SearchResult]) -> str:
        """Samme formatting som før"""
        if not documents:
            return "Ingen dokumenter fundet."
        
        formatted = []
        for i, doc in enumerate(documents, 1):
            formatted.append(f"""
KILDE [{doc.source_reference}]:
Chunk ID: {doc.metadata.get('chunk_id', 'N/A')[:8]}...
Type: {doc.metadata.get('type', 'N/A')}

INDHOLD:
{doc.content[:1000]}{'...' if len(doc.content) > 1000 else ''}
""")
        
        return "\n".join(formatted)
    
    def ask(self, question: str) -> Dict:
        """
        Hovedfunktion - samme interface som LangChain version
        """
        start_time = time.time()
        
        if self.verbose:
            print(f"\n❓ CUSTOM RAG SPØRGSMÅL: {question}")
        
        # Step 1: Søg dokumenter (din SearchEngine)
        documents = self.search_documents(question, max_docs=5)
        
        if not documents:
            return {
                "answer": "Beklager, jeg kunne ikke finde relevante juridiske dokumenter for dit spørgsmål.",
                "sources": [],
                "document_count": 0,
                "confidence": 0.0,
                "response_time": time.time() - start_time,
                "model_used": "gpt-4o-2024-08-06",
                "search_engine": "custom"
            }
        
        # Step 2: Generer svar (direkte OpenAI)
        answer = self.generate_answer(question, documents)
        
        # Step 3: Package response (samme format som før)
        return {
            "answer": answer,
            "sources": [
                {
                    "chunk_id": doc.metadata.get('chunk_id', 'N/A'),
                    "title": doc.metadata.get('title', 'N/A'),
                    "reference": doc.source_reference,
                    "type": doc.metadata.get('type', 'N/A'),
                    "text_preview": doc.content[:200] + "..."
                }
                for doc in documents
            ],
            "document_count": len(documents),
            "confidence": 0.8,  # Simple confidence
            "response_time": time.time() - start_time,
            "model_used": "gpt-4o-2024-08-06",
            "search_engine": "custom"
        }
    
    def multihop_reasoning(self, question: str, max_hops: int = 3) -> Dict:
        """
        Custom multihop implementation - samme logik som din LangChain version
        """
        start_time = time.time()
        all_documents = []
        reasoning_path = []
        
        # Query analysis (kan være rule-based som du allerede har)
        search_queries = self._analyze_query_simple(question)
        
        # Perform hops
        for hop in range(1, max_hops + 1):
            if hop <= len(search_queries):
                query = search_queries[hop - 1]
            else:
                break
            
            if self.verbose:
                print(f"🔍 HOP {hop}: {query}")
            
            # Use your SearchEngine for each hop
            hop_docs = self.search_documents(query, max_docs=3)
            all_documents.extend(hop_docs)
            
            reasoning_path.append({
                "hop": hop,
                "query": query,
                "documents_found": len(hop_docs)
            })
            
            # Stop early if we have enough documents
            if len(all_documents) >= 8:
                break
        
        # Generate final answer with all documents
        if all_documents:
            answer = self.generate_answer(question, all_documents)
        else:
            answer = "Ingen relevante dokumenter fundet gennem multihop søgning."
        
        return {
            "answer": answer,
            "sources": [
                {
                    "chunk_id": doc.metadata.get('chunk_id', 'N/A'),
                    "reference": doc.source_reference,
                    "type": doc.metadata.get('type', 'N/A'),
                    "text_preview": doc.content[:200] + "..."
                }
                for doc in all_documents
            ],
            "document_count": len(all_documents),
            "multihop_used": True,
            "hops_performed": len(reasoning_path),
            "reasoning_path": reasoning_path,
            "response_time": time.time() - start_time,
            "model_used": "gpt-4o-2024-08-06",
            "search_engine": "custom"
        }
    
    def _analyze_query_simple(self, question: str) -> List[str]:
        """
        Simpel query analyse - kan udvides til at matche din komplekse version
        """
        # Basic analysis - kan være mere sofistikeret
        queries = [question]
        
        question_lower = question.lower()
        
        # Add related queries based on content
        if 'maskeret udbytte' in question_lower:
            queries.append("ligningsloven § 16 A")
            queries.append("maskeret udbytte definition")
        
        if 'skattepligt' in question_lower:
            queries.append("kildeskatteloven § 2")
            queries.append("skattepligt betingelser")
        
        return queries[:3]  # Max 3 hops

def main():
    """Test custom RAG"""
    print("🚀 CUSTOM JURIDISK RAG (Ingen LangChain)")
    
    # Initialize (bruger din eksisterende SearchEngine!)
    rag = CustomJuridiskRAG()
    
    # Test spørgsmål
    question = "Hvad siger KSL § 2 om skattepligt?"
    
    print(f"\n❓ Test: {question}")
    
    # Single hop
    result = rag.ask(question)
    print(f"\n💬 CUSTOM SVAR:")
    print(result['answer'])
    print(f"\n📊 {result['document_count']} kilder, {result['response_time']:.1f}s")
    
    # Multihop test
    complex_question = "Sammenhæng mellem maskeret udbytte og skattepligt?"
    result_multihop = rag.multihop_reasoning(complex_question)
    print(f"\n🔄 MULTIHOP TEST: {complex_question}")
    print(f"💬 {result_multihop['answer'][:200]}...")
    print(f"📊 {result_multihop['hops_performed']} hops, {result_multihop['document_count']} kilder")

if __name__ == "__main__":
    main() 