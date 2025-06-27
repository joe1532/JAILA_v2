#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
QUERY DECOMPOSITION TRACKER - Detaljeret tracking af query decomposition

Genererer markdown filer for hver søgning der viser:
1. Originalspørgsmål
2. Delspørgsmål der genereres
3. Søgetermer for hvert delspørgsmål
4. Resultater og chunks
5. Evaluering
"""

import os
import json
import time
from datetime import datetime
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict
import re

@dataclass
class SearchDetails:
    """Detaljer om en enkelt søgning"""
    search_query: str
    search_type: str  # "semantic", "keyword", "hybrid"
    chunks_found: int
    top_chunks: List[Dict[str, Any]]
    search_metadata: Dict[str, Any]

@dataclass
class SubQuestionBreakdown:
    """Breakdown af et enkelt delspørgsmål"""
    sub_question: str
    question_type: str  # "definition", "relationship", "procedure", etc.
    complexity: str  # "simple", "medium", "complex"
    search_details: SearchDetails
    answer: str
    processing_time: float
    law_references: List[str]
    confidence: float

@dataclass
class MultihopStep:
    """Single step in multihop reasoning"""
    hop_number: int
    search_query: str
    search_type: str
    documents_found: int
    top_documents: List[Dict[str, Any]]  # Document content and metadata
    analysis: Dict[str, Any]  # Analysis results
    processing_time: float

@dataclass
class QueryDecompositionSession:
    """Komplet session tracking"""
    session_id: str
    timestamp: str
    original_question: str
    decomposition_triggered: bool
    decomposition_reason: str
    sub_questions: List[SubQuestionBreakdown]
    # NEW: Multihop tracking for non-decomposed queries
    multihop_steps: List[MultihopStep]
    query_analysis: Dict[str, Any]
    reasoning_path: List[Dict[str, Any]]
    processing_method: str  # "decomposition", "multihop", "single_hop"
    final_answer: str
    total_processing_time: float
    evaluation_scores: Dict[str, float]
    metadata: Dict[str, Any]

class QueryDecompositionTracker:
    """
    Tracker der logger alle query decomposition processer
    """
    
    def __init__(self, output_dir: str = "output_svar"):
        self.output_dir = output_dir
        self.current_session: Optional[QueryDecompositionSession] = None
        self.session_history: List[QueryDecompositionSession] = []
        
        # Ensure output directory exists
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"✅ QueryDecompositionTracker initialized")
        print(f"   Output directory: {output_dir}")
    
    def start_session(self, question: str) -> str:
        """Start en ny tracking session"""
        
        session_id = f"query_{int(time.time())}_{hash(question) % 10000}"
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        
        self.current_session = QueryDecompositionSession(
            session_id=session_id,
            timestamp=timestamp,
            original_question=question,
            decomposition_triggered=False,
            decomposition_reason="",
            sub_questions=[],
            multihop_steps=[],
            query_analysis={},
            reasoning_path=[],
            processing_method="unknown",
            final_answer="",
            total_processing_time=0.0,
            evaluation_scores={},
            metadata={}
        )
        
        print(f"🎯 Started tracking session: {session_id}")
        return session_id
    
    def set_decomposition_triggered(self, triggered: bool, reason: str = ""):
        """Markér om decomposition blev trigget"""
        if self.current_session:
            self.current_session.decomposition_triggered = triggered
            self.current_session.decomposition_reason = reason
            print(f"   🧠 Decomposition: {'TRIGGERED' if triggered else 'NOT TRIGGERED'}")
            if reason:
                print(f"      Reason: {reason}")
    
    def set_processing_method(self, method: str):
        """Set the processing method used"""
        if self.current_session:
            self.current_session.processing_method = method
            print(f"   ⚙️ Processing method: {method}")
    
    def set_query_analysis(self, analysis: Dict[str, Any]):
        """Set the query analysis results"""
        if self.current_session:
            self.current_session.query_analysis = analysis
            print(f"   🔍 Query analysis added: complexity={analysis.get('complexity', 'unknown')}")
    
    def add_reasoning_path_step(self, step: Dict[str, Any]):
        """Add a step to the reasoning path"""
        if self.current_session:
            self.current_session.reasoning_path.append(step)
    
    def add_multihop_step(self, 
                         hop_number: int,
                         search_query: str,
                         search_type: str,
                         documents: List[Any],  # Document objects
                         analysis: Dict[str, Any] = None,
                         processing_time: float = 0.0) -> None:
        """Add a multihop reasoning step"""
        
        if not self.current_session:
            print("⚠️ No active session - call start_session first")
            return
        
        # Convert documents to serializable format
        top_documents = []
        for doc in documents[:5]:  # Store top 5 documents
            doc_dict = {
                'content': doc.page_content[:500] + "..." if len(doc.page_content) > 500 else doc.page_content,
                'metadata': doc.metadata,
                'source': getattr(doc, 'source', 'unknown'),
                'score': doc.metadata.get('score', 'N/A')
            }
            top_documents.append(doc_dict)
        
        multihop_step = MultihopStep(
            hop_number=hop_number,
            search_query=search_query,
            search_type=search_type,
            documents_found=len(documents),
            top_documents=top_documents,
            analysis=analysis or {},
            processing_time=processing_time
        )
        
        self.current_session.multihop_steps.append(multihop_step)
        
        print(f"   🔍 Added HOP {hop_number}: '{search_query}' → {len(documents)} docs")
    
    def add_sub_question(self, 
                        sub_question: str,
                        question_type: str,
                        complexity: str,
                        search_query: str,
                        search_type: str,
                        chunks_found: int,
                        top_chunks: List[Dict],
                        answer: str,
                        processing_time: float,
                        search_metadata: Dict = None) -> None:
        """Tilføj et delspørgsmål til tracking"""
        
        if not self.current_session:
            print("⚠️ No active session - call start_session first")
            return
        
        # Extract law references from answer
        law_references = self._extract_law_references(answer)
        
        # Calculate confidence based on chunks and answer quality
        confidence = self._calculate_confidence(chunks_found, answer, law_references)
        
        search_details = SearchDetails(
            search_query=search_query,
            search_type=search_type,
            chunks_found=chunks_found,
            top_chunks=top_chunks[:3],  # Only store top 3 for brevity
            search_metadata=search_metadata or {}
        )
        
        sub_breakdown = SubQuestionBreakdown(
            sub_question=sub_question,
            question_type=question_type,
            complexity=complexity,
            search_details=search_details,
            answer=answer,
            processing_time=processing_time,
            law_references=law_references,
            confidence=confidence
        )
        
        self.current_session.sub_questions.append(sub_breakdown)
        
        print(f"   📋 Added sub-question {len(self.current_session.sub_questions)}: {sub_question[:50]}...")
        print(f"      Search: '{search_query}' ({search_type}) → {chunks_found} chunks")
    
    def set_final_answer(self, answer: str, total_time: float):
        """Sæt det finale svar"""
        if self.current_session:
            self.current_session.final_answer = answer
            self.current_session.total_processing_time = total_time
            print(f"   ✅ Final answer set ({total_time:.2f}s total)")
    
    def set_evaluation_scores(self, scores: Dict[str, float]):
        """Tilføj evaluation scores"""
        if self.current_session:
            self.current_session.evaluation_scores = scores
            print(f"   📊 Evaluation scores added: {scores}")
    
    def add_metadata(self, key: str, value: Any):
        """Tilføj metadata til sessionen"""
        if self.current_session:
            self.current_session.metadata[key] = value
    
    def end_session(self) -> Optional[str]:
        """Afslut session og generer markdown fil"""
        
        if not self.current_session:
            print("⚠️ No active session to end")
            return None
        
        # Add to history
        self.session_history.append(self.current_session)
        
        # Generate markdown file
        markdown_file = self._generate_markdown_file(self.current_session)
        
        print(f"   📄 Generated markdown: {markdown_file}")
        print(f"   🎉 Session {self.current_session.session_id} completed")
        
        # Reset current session
        session_id = self.current_session.session_id
        self.current_session = None
        
        return markdown_file
    
    def _extract_law_references(self, text: str) -> List[str]:
        """Extract law references from text"""
        pattern = r'(LL|ABL|KSL|PBL)\s*§\s*\d+[a-zA-Z]*(?:\s*stk\.\s*\d+)?'
        return re.findall(pattern, text)
    
    def _calculate_confidence(self, chunks_found: int, answer: str, law_refs: List[str]) -> float:
        """Calculate confidence score"""
        
        confidence = 0.5  # Base confidence
        
        # Boost for chunks found
        if chunks_found > 0:
            confidence += min(chunks_found * 0.1, 0.3)
        
        # Boost for answer length
        if len(answer.split()) > 20:
            confidence += 0.1
        
        # Boost for law references
        confidence += min(len(law_refs) * 0.05, 0.1)
        
        return min(confidence, 1.0)
    
    def _generate_markdown_file(self, session: QueryDecompositionSession) -> str:
        """Generer markdown fil for sessionen"""
        
        # Create filename
        safe_question = re.sub(r'[^\w\s-]', '', session.original_question)[:50]
        safe_question = re.sub(r'\s+', '_', safe_question)
        filename = f"{session.session_id}_{safe_question}.md"
        filepath = os.path.join(self.output_dir, filename)
        
        # Generate markdown content
        markdown_content = self._create_markdown_content(session)
        
        # Write file
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(markdown_content)
        
        return filepath
    
    def _create_markdown_content(self, session: QueryDecompositionSession) -> str:
        """Create comprehensive markdown content"""
        
        content = f"""# 🧠 Query Decomposition Tracking

**Session ID:** `{session.session_id}`  
**Timestamp:** {session.timestamp}  
**Processing Time:** {session.total_processing_time:.2f} seconds  

---

## 📋 Original Question

> **{session.original_question}**

---

## 🔄 Decomposition Decision

**Decomposition Triggered:** {'✅ YES' if session.decomposition_triggered else '❌ NO'}  
"""

        if session.decomposition_reason:
            content += f"**Reason:** {session.decomposition_reason}  \n"
        
        content += "\n---\n\n"
        
        if session.decomposition_triggered and session.sub_questions:
            content += "## 🧩 Sub-Questions Breakdown\n\n"
            
            for i, sub in enumerate(session.sub_questions, 1):
                content += f"### {i}. {sub.sub_question}\n\n"
                content += f"**Type:** {sub.question_type}  \n"
                content += f"**Complexity:** {sub.complexity}  \n"
                content += f"**Processing Time:** {sub.processing_time:.2f}s  \n"
                content += f"**Confidence:** {sub.confidence:.2f}  \n\n"
                
                # Search details
                content += "#### 🔍 Search Details\n\n"
                content += f"**Search Query:** `{sub.search_details.search_query}`  \n"
                content += f"**Search Type:** {sub.search_details.search_type}  \n"
                content += f"**Chunks Found:** {sub.search_details.chunks_found}  \n\n"
                
                # Top chunks
                if sub.search_details.top_chunks:
                    content += "**Top Retrieved Chunks:**\n\n"
                    for j, chunk in enumerate(sub.search_details.top_chunks, 1):
                        chunk_text = chunk.get('content', chunk.get('text', 'No content'))[:100]
                        chunk_score = chunk.get('score', chunk.get('relevance', 'N/A'))
                        content += f"{j}. **Score: {chunk_score}** - {chunk_text}...\n"
                    content += "\n"
                
                # Law references
                if sub.law_references:
                    content += f"**Law References:** {', '.join(sub.law_references)}  \n\n"
                
                # Answer
                content += "#### 💬 Sub-Answer\n\n"
                content += f"{sub.answer}\n\n"
                content += "---\n\n"
        
        else:
            content += "## 📝 Direct Processing\n\n"
            
            # Show query analysis if available
            if session.query_analysis:
                content += "### 🔍 Query Analysis\n\n"
                content += f"**Processing Method:** {session.processing_method}  \n"
                analysis = session.query_analysis
                content += f"**Complexity:** {analysis.get('complexity', 'unknown')}  \n"
                content += f"**Multihop Needed:** {analysis.get('needs_multihop', 'unknown')}  \n"
                if analysis.get('search_queries'):
                    content += f"**Planned Search Queries:** {len(analysis['search_queries'])}  \n"
                content += "\n"
            
            # Show multihop steps if available
            if session.multihop_steps:
                content += "### 🕸️ Multihop Reasoning Steps\n\n"
                
                for step in session.multihop_steps:
                    content += f"#### HOP {step.hop_number}: {step.search_query}\n\n"
                    content += f"**Search Type:** {step.search_type}  \n"
                    content += f"**Documents Found:** {step.documents_found}  \n"
                    content += f"**Processing Time:** {step.processing_time:.2f}s  \n\n"
                    
                    # Show top documents with content
                    if step.top_documents:
                        content += "**Retrieved Documents:**\n\n"
                        for i, doc in enumerate(step.top_documents, 1):
                            content += f"{i}. **Score: {doc.get('score', 'N/A')}** | **Source: {doc.get('source', 'unknown')}**\n"
                            content += f"   ```\n   {doc.get('content', 'No content')}\n   ```\n\n"
                    
                    # Show analysis if available
                    if step.analysis:
                        content += f"**Analysis:** {step.analysis.get('summary', 'No analysis available')}  \n\n"
                    
                    content += "---\n\n"
            
            if not session.multihop_steps and not session.query_analysis:
                content += "This question was processed directly without detailed tracking.\n\n"
            
            content += "---\n\n"
        
        # Final answer
        content += "## 🎯 Final Answer\n\n"
        content += f"{session.final_answer}\n\n"
        content += "---\n\n"
        
        # Evaluation scores
        if session.evaluation_scores:
            content += "## 📊 Evaluation Scores\n\n"
            content += "| Metric | Score |\n"
            content += "|--------|-------|\n"
            for metric, score in session.evaluation_scores.items():
                content += f"| {metric.title()} | {score:.3f} |\n"
            content += "\n---\n\n"
        
        # Summary statistics
        content += "## 📈 Session Statistics\n\n"
        content += f"- **Total Sub-Questions:** {len(session.sub_questions)}\n"
        if session.sub_questions:
            avg_time = sum(sub.processing_time for sub in session.sub_questions) / len(session.sub_questions)
            total_chunks = sum(sub.search_details.chunks_found for sub in session.sub_questions)
            avg_confidence = sum(sub.confidence for sub in session.sub_questions) / len(session.sub_questions)
            
            content += f"- **Average Sub-Question Time:** {avg_time:.2f}s\n"
            content += f"- **Total Chunks Retrieved:** {total_chunks}\n"
            content += f"- **Average Confidence:** {avg_confidence:.2f}\n"
        
        # Metadata
        if session.metadata:
            content += f"- **Additional Metadata:** {session.metadata}\n"
        
        content += "\n---\n\n"
        content += f"*Generated by QueryDecompositionTracker on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*"
        
        return content
    
    def get_session_summary(self) -> Dict[str, Any]:
        """Get summary of all sessions"""
        
        if not self.session_history:
            return {"total_sessions": 0}
        
        total_sessions = len(self.session_history)
        decomposed_sessions = sum(1 for s in self.session_history if s.decomposition_triggered)
        
        avg_processing_time = sum(s.total_processing_time for s in self.session_history) / total_sessions
        avg_sub_questions = sum(len(s.sub_questions) for s in self.session_history) / total_sessions
        
        return {
            "total_sessions": total_sessions,
            "decomposed_sessions": decomposed_sessions,
            "decomposition_rate": decomposed_sessions / total_sessions,
            "avg_processing_time": avg_processing_time,
            "avg_sub_questions": avg_sub_questions
        }

# Integration helper
class DecompositionIntegrationHelper:
    """
    Helper til at integrere tracking med eksisterende systemer
    """
    
    def __init__(self, output_dir: str = "output_svar"):
        self.tracker = QueryDecompositionTracker(output_dir)
    
    def track_rag_session(self, question: str, rag_system) -> str:
        """
        Track en komplet RAG session med decomposition
        """
        
        session_id = self.tracker.start_session(question)
        
        # Check if question would trigger decomposition
        if hasattr(rag_system, 'query_decomposer'):
            decomposer = rag_system.query_decomposer
            if hasattr(decomposer, 'should_decompose'):
                should_decompose = decomposer.should_decompose(question)
                complexity = decomposer.classify_complexity(question)
                self.tracker.set_decomposition_triggered(should_decompose, f"Complexity: {complexity}")
        
        # Process the question
        start_time = time.time()
        result = rag_system.ask(question)
        total_time = time.time() - start_time
        
        # Extract and track sub-questions if decomposition was used
        if result.get('advanced_metadata', {}).get('decomposition_used', False):
            decomp_data = result.get('decomposition', {})
            sub_questions = decomp_data.get('sub_questions', [])
            sub_answers = decomp_data.get('sub_answers', [])
            
            for i, (sub_q, sub_a) in enumerate(zip(sub_questions, sub_answers)):
                # Mock search details (in real implementation these would be tracked)
                self.tracker.add_sub_question(
                    sub_question=sub_q,
                    question_type="analysis",  # Would be detected
                    complexity="medium",       # Would be classified
                    search_query=sub_q,        # Would be the actual search terms
                    search_type="hybrid",      # Would be actual search type
                    chunks_found=5,            # Would be actual count
                    top_chunks=[{"content": "Mock chunk", "score": 0.8}],  # Would be actual chunks
                    answer=sub_a,
                    processing_time=total_time / len(sub_questions)  # Estimated
                )
        
        # Set final answer
        final_answer = result.get('answer', '')
        self.tracker.set_final_answer(final_answer, total_time)
        
        # Add evaluation if available
        if 'evaluation' in result:
            self.tracker.set_evaluation_scores(result['evaluation'])
        
        # End session and generate file
        markdown_file = self.tracker.end_session()
        
        return markdown_file

def demo_tracking_system():
    """Demo af tracking systemet"""
    
    print("🧪 QUERY DECOMPOSITION TRACKING DEMO")
    print("=" * 60)
    
    # Initialize tracker
    tracker = QueryDecompositionTracker("output_svar")
    
    # Demo session 1: Complex question with decomposition
    print("\n📋 Demo Session 1: Complex Question")
    session1 = tracker.start_session("Sammenhæng mellem ABL § 19 og LL § 16 A ved maskeret udbytte")
    
    tracker.set_decomposition_triggered(True, "Complex multi-law question detected")
    
    # Add sub-questions
    tracker.add_sub_question(
        sub_question="Hvad er hovedprincipperne i ABL § 19?",
        question_type="definition",
        complexity="medium",
        search_query="ABL § 19 aktiebeskatning udlodning",
        search_type="semantic",
        chunks_found=8,
        top_chunks=[
            {"content": "ABL § 19 regulerer beskatning af aktionærer ved udlodning fra selskaber...", "score": 0.92},
            {"content": "Bestemmelsen i ABL § 19 fastlægger rammerne for aktieindkomst...", "score": 0.88}
        ],
        answer="ABL § 19 regulerer beskatning af aktionærer ved udlodning og fastlægger at maskeret udbytte skal beskattes som aktieindkomst.",
        processing_time=2.3
    )
    
    tracker.add_sub_question(
        sub_question="Hvordan definerer LL § 16 A maskeret udbytte?",
        question_type="definition",
        complexity="medium", 
        search_query="LL § 16 A maskeret udbytte definition",
        search_type="hybrid",
        chunks_found=6,
        top_chunks=[
            {"content": "LL § 16 A definerer maskeret udbytte som fordele ydet til aktionærer...", "score": 0.95},
            {"content": "Bestemmelsen omfatter både direkte og indirekte fordele til aktionærer...", "score": 0.87}
        ],
        answer="LL § 16 A definerer maskeret udbytte som fordele ydet til aktionærer uden modydelse, omfattende både direkte og indirekte fordele.",
        processing_time=1.8
    )
    
    tracker.add_sub_question(
        sub_question="Hvordan samarbejder ABL og LL i praksis?",
        question_type="relationship",
        complexity="complex",
        search_query="ABL LL samspil koordination dobbeltbeskatning",
        search_type="semantic",
        chunks_found=4,
        top_chunks=[
            {"content": "Koordination mellem ABL og LL sikrer undgåelse af dobbeltbeskatning...", "score": 0.89}
        ],
        answer="ABL og LL koordineres så der ikke sker dobbeltbeskatning ved maskeret udbytte.",
        processing_time=2.1
    )
    
    tracker.set_final_answer(
        "Sammenhængen mellem ABL § 19 og LL § 16 A ved maskeret udbytte er at ABL regulerer beskatningen hos aktionæren, mens LL definerer hvad der udgør maskeret udbytte. De koordineres for at undgå dobbeltbeskatning.",
        6.2
    )
    
    tracker.set_evaluation_scores({
        "completeness": 0.85,
        "accuracy": 0.92,
        "relevance": 0.88
    })
    
    file1 = tracker.end_session()
    
    # Demo session 2: Simple question without decomposition
    print("\n📋 Demo Session 2: Simple Question")
    session2 = tracker.start_session("Hvad er LL § 16 A?")
    
    tracker.set_decomposition_triggered(False, "Simple definition question")
    
    tracker.set_final_answer(
        "LL § 16 A definerer maskeret udbytte og fastlægger beskatningsreglerne herfor.",
        1.2
    )
    
    file2 = tracker.end_session()
    
    # Show summary
    summary = tracker.get_session_summary()
    
    print(f"\n📊 SESSION SUMMARY:")
    print(f"   Total sessions: {summary['total_sessions']}")
    print(f"   Decomposed sessions: {summary['decomposed_sessions']}")
    print(f"   Decomposition rate: {summary['decomposition_rate']:.1%}")
    print(f"   Average processing time: {summary['avg_processing_time']:.2f}s")
    print(f"   Average sub-questions: {summary['avg_sub_questions']:.1f}")
    
    print(f"\n📄 Generated files:")
    print(f"   - {file1}")
    print(f"   - {file2}")
    
    return summary

if __name__ == "__main__":
    demo_tracking_system() 