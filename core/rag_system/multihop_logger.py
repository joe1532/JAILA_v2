#!/usr/bin/env python3
"""
Multi-hop RAG Logger - Single Markdown File Version
Comprehensive logging system that exports one complete readable Markdown file per session
"""

import json
import time
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict
import uuid

@dataclass
class ChunkInfo:
    """Information about a retrieved chunk"""
    content: str
    source: str
    score: float
    metadata: Dict[str, Any]

@dataclass
class SearchResult:
    """Results from a single search"""
    query: str
    chunks: List[ChunkInfo]
    search_time: float
    total_chunks: int
    confidence: float

@dataclass
class HopLog:
    """Log entry for a single hop"""
    hop_number: int
    question: str
    search_result: SearchResult
    llm_answer: str
    llm_response_time: float
    chunk_evaluation: Optional[str] = None

@dataclass
class MultihopLog:
    """Complete log for a multi-hop query"""
    session_id: str
    timestamp: str
    original_query: str
    complexity_analysis: str
    complexity_level: str
    decomposition: List[str]
    decomposition_evaluation: Optional[str]
    hops: List[HopLog]
    final_synthesis: str
    total_execution_time: float
    total_chunks_found: int
    total_llm_calls: int
    average_confidence: float

class MultihopLogger:
    """Logger for multi-hop RAG processes - Single Markdown File Version"""
    
    def __init__(self, log_dir: str = "logs"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)
        
        # Create subdirectories
        (self.log_dir / "sessions").mkdir(exist_ok=True)
        (self.log_dir / "daily").mkdir(exist_ok=True)
        
        self.current_session: Optional[MultihopLog] = None
        self.session_start_time: Optional[float] = None
        
    def start_session(self, query: str) -> str:
        """Start a new multi-hop session"""
        session_id = f"multihop_{int(time.time())}_{str(uuid.uuid4())[:8]}"
        timestamp = datetime.now().isoformat()
        
        self.current_session = MultihopLog(
            session_id=session_id,
            timestamp=timestamp,
            original_query=query,
            complexity_analysis="",
            complexity_level="",
            decomposition=[],
            decomposition_evaluation=None,
            hops=[],
            final_synthesis="",
            total_execution_time=0.0,
            total_chunks_found=0,
            total_llm_calls=0,
            average_confidence=0.0
        )
        
        self.session_start_time = time.time()
        
        print(f"📝 Started multi-hop logging session: {session_id}")
        return session_id
    
    def log_complexity_analysis(self, analysis: str, level: str):
        """Log complexity analysis"""
        if self.current_session:
            self.current_session.complexity_analysis = analysis
            self.current_session.complexity_level = level
            print(f"📊 Logged complexity analysis: {level}")
    
    def log_decomposition(self, sub_questions: List[str], evaluation: Optional[str] = None):
        """Log query decomposition"""
        if self.current_session:
            self.current_session.decomposition = sub_questions
            self.current_session.decomposition_evaluation = evaluation
            print(f"🔍 Logged decomposition: {len(sub_questions)} sub-questions")
    
    def log_hop(self, hop_number: int, question: str, rag_response, 
                llm_response_time: float, chunk_evaluation: Optional[str] = None):
        """Log a single hop"""
        if not self.current_session:
            return
        
        # Extract chunks
        chunks = []
        search_start = time.time()
        
        for doc in rag_response.sources:
            # Handle both Legal (uses 'text') and JURV (uses 'content') documents
            # Some documents may have None values instead of empty strings
            text_content = doc.get('text') or ''
            content_content = doc.get('content') or ''
            chunk_content = text_content or content_content
            
            # Skip completely empty chunks
            if not chunk_content.strip():
                continue
                
            chunk = ChunkInfo(
                content=chunk_content,
                source=doc.get('title', 'Unknown'),
                score=doc.get('certainty', 0.0),
                metadata={
                    'paragraph': doc.get('paragraph') or '',
                    'stk': doc.get('stk') or '',
                    'nr': doc.get('nr') or '',
                    'law_number': doc.get('law_number') or '',
                    'type': doc.get('type') or '',
                    'chunk_id': doc.get('chunk_id') or '',
                    'search_method': doc.get('search_method') or ''
                }
            )
            chunks.append(chunk)
        
        search_time = time.time() - search_start
        
        search_result = SearchResult(
            query=question,
            chunks=chunks,
            search_time=search_time,
            total_chunks=len(chunks),
            confidence=rag_response.confidence
        )
        
        hop_log = HopLog(
            hop_number=hop_number,
            question=question,
            search_result=search_result,
            llm_answer=rag_response.answer,
            llm_response_time=llm_response_time,
            chunk_evaluation=chunk_evaluation
        )
        
        self.current_session.hops.append(hop_log)
        self.current_session.total_chunks_found += len(chunks)
        self.current_session.total_llm_calls += 1
        
        print(f"🔗 Logged hop {hop_number}: {len(chunks)} chunks found")
    
    def log_final_synthesis(self, synthesis: str):
        """Log final answer synthesis"""
        if self.current_session:
            self.current_session.final_synthesis = synthesis
            print(f"🔄 Logged final synthesis")
    
    def end_session(self):
        """End the current session and save logs"""
        if not self.current_session or not self.session_start_time:
            return
        
        # Calculate final metrics
        self.current_session.total_execution_time = time.time() - self.session_start_time
        
        if self.current_session.hops:
            confidences = [hop.search_result.confidence for hop in self.current_session.hops]
            self.current_session.average_confidence = sum(confidences) / len(confidences)
        
        # Save comprehensive Markdown file
        self._save_comprehensive_markdown()
        
        # Save JSON backup for programmatic access
        self._save_session_log_json()
        
        # Add to daily log
        self._add_to_daily_log()
        
        print(f"💾 Session completed and logged: {self.current_session.session_id}")
        print(f"   Total time: {self.current_session.total_execution_time:.1f}s")
        print(f"   Total chunks: {self.current_session.total_chunks_found}")
        print(f"   Average confidence: {self.current_session.average_confidence:.2f}")
        print(f"   📄 Complete Markdown log: logs/sessions/{self.current_session.session_id}.md")
        
        # Reset session
        self.current_session = None
        self.session_start_time = None
    
    def _save_comprehensive_markdown(self):
        """Save complete session with all chunks as one comprehensive Markdown file"""
        if not self.current_session:
            return
        
        log_file = self.log_dir / "sessions" / f"{self.current_session.session_id}.md"
        
        # Generate comprehensive Markdown content
        md_content = self._generate_comprehensive_markdown()
        
        with open(log_file, 'w', encoding='utf-8') as f:
            f.write(md_content)
    
    def _save_session_log_json(self):
        """Save session log as JSON backup for programmatic access"""
        if not self.current_session:
            return
        
        log_file = self.log_dir / "sessions" / f"{self.current_session.session_id}.json"
        
        # Convert to dict for JSON serialization
        log_data = asdict(self.current_session)
        
        with open(log_file, 'w', encoding='utf-8') as f:
            json.dump(log_data, f, indent=2, ensure_ascii=False)
    
    def _generate_comprehensive_markdown(self) -> str:
        """Generate comprehensive Markdown log with all chunks inline"""
        if not self.current_session:
            return ""
        
        session = self.current_session
        timestamp = datetime.fromisoformat(session.timestamp).strftime("%Y-%m-%d %H:%M:%S")
        
        md = []
        md.append("# 🧠 Multi-hop RAG Complete Session Log")
        md.append("")
        md.append(f"**Session ID:** `{session.session_id}`  ")
        md.append(f"**Timestamp:** {timestamp}  ")
        md.append(f"**Execution Time:** {session.total_execution_time:.1f} seconds  ")
        md.append(f"**Model:** GPT-4o-2024-08-06 (LLM-guided decomposition)")
        md.append("")
        md.append("---")
        md.append("")
        
        # Original Query
        md.append("## 🔍 Original Query")
        md.append("")
        md.append(f"> **{session.original_query}**")
        md.append("")
        
        # Complexity Analysis
        md.append("## 🧠 Complexity Analysis")
        md.append("")
        md.append(f"**Level:** `{session.complexity_level}`")
        md.append("")
        md.append("**Analysis:**")
        md.append(f"```")
        md.append(session.complexity_analysis)
        md.append(f"```")
        md.append("")
        
        # Query Decomposition
        md.append("## 📝 Query Decomposition")
        md.append("")
        md.append(f"**Sub-questions generated:** {len(session.decomposition)}")
        md.append("")
        for i, question in enumerate(session.decomposition, 1):
            md.append(f"{i}. **{question if question is not None else 'Unknown question'}**")
        md.append("")
        
        if session.decomposition_evaluation:
            md.append("**Decomposition Quality Evaluation:**")
            md.append(f"```")
            md.append(session.decomposition_evaluation)
            md.append(f"```")
            md.append("")
        
        # Hops Execution with full chunks
        md.append("## 🔗 Multi-hop Execution Process")
        md.append("")
        
        for hop in session.hops:
            md.append(f"### 🔍 Hop {hop.hop_number}: {hop.question}")
            md.append("")
            
            # Search metrics
            md.append("**Search Metrics:**")
            md.append("")
            md.append("| Metric | Value |")
            md.append("|--------|-------|")
            md.append(f"| Chunks Found | {hop.search_result.total_chunks} |")
            md.append(f"| Confidence Score | {hop.search_result.confidence:.3f} |")
            md.append(f"| Search Time | {hop.search_result.search_time:.3f}s |")
            md.append(f"| LLM Response Time | {hop.llm_response_time:.1f}s |")
            md.append("")
            
            # All chunks for this hop
            md.append(f"**📚 All Retrieved Chunks ({len(hop.search_result.chunks)} total):**")
            md.append("")
            
            for i, chunk in enumerate(hop.search_result.chunks, 1):
                # Extract chunk ID for prominent display
                chunk_id = chunk.metadata.get('chunk_id', 'Unknown') if chunk.metadata else 'Unknown'
                
                md.append(f"#### Chunk {i}")
                md.append("")
                md.append(f"**🆔 Chunk ID:** `{chunk_id}`  ")
                md.append(f"**Source:** {chunk.source if chunk.source is not None else 'Unknown'}  ")
                md.append(f"**Relevance Score:** {chunk.score:.3f}" if chunk.score is not None else "**Relevance Score:** N/A")
                md.append("")
                
                if chunk.metadata:
                    md.append("**Metadata:**")
                    md.append("```json")
                    md.append(json.dumps(chunk.metadata, indent=2, ensure_ascii=False))
                    md.append("```")
                    md.append("")
                
                md.append("**Content:**")
                md.append("")
                md.append("```")
                # Handle multiple content field types (ChunkInfo, Document, raw dict)
                content = ""
                
                # For Document objects (multihop engine)
                if hasattr(chunk, 'page_content'):
                    content = chunk.page_content
                # For ChunkInfo objects (direct logging)
                elif hasattr(chunk, 'content'):
                    content = chunk.content
                # For raw dictionaries or objects with text property
                elif hasattr(chunk, 'text'):
                    content = chunk.text
                # For metadata-based content
                elif isinstance(chunk.metadata, dict):
                    content = chunk.metadata.get('text') or chunk.metadata.get('content')
                # Fallback for raw dictionaries
                elif isinstance(chunk, dict):
                    content = chunk.get('text', '') or chunk.get('content', '') or chunk.get('page_content', '')
                md.append(content if content else "(No content)")
                md.append("```")
                md.append("")
                md.append("---")
                md.append("")
            
            # Chunk evaluation
            if hop.chunk_evaluation:
                md.append("**🎯 Chunk Relevance Evaluation:**")
                md.append("")
                md.append("```")
                md.append(hop.chunk_evaluation)
                md.append("```")
                md.append("")
            
            # LLM Answer
            md.append("**🤖 LLM Generated Answer:**")
            md.append("")
            md.append("```")
            md.append(hop.llm_answer if hop.llm_answer is not None else "(No answer generated)")
            md.append("```")
            md.append("")
            md.append("=" * 80)
            md.append("")
        
        # Final Synthesis
        md.append("## 🎯 Final Answer Synthesis")
        md.append("")
        md.append("**Complete Integrated Answer:**")
        md.append("")
        # Format final synthesis with proper markdown
        if session.final_synthesis:
            synthesis_lines = session.final_synthesis.split('\n')
            for line in synthesis_lines:
                if line.strip().startswith('**') and line.strip().endswith('**'):
                    md.append(f"### {line.strip()[2:-2]}")
                else:
                    md.append(line)
        else:
            md.append("(No final synthesis available)")
        md.append("")
        
        # Summary Statistics
        md.append("## 📈 Complete Session Statistics")
        md.append("")
        md.append("| Metric | Value |")
        md.append("|--------|-------|")
        md.append(f"| Total Execution Time | {session.total_execution_time:.1f} seconds |")
        md.append(f"| Total Chunks Retrieved | {session.total_chunks_found} |")
        md.append(f"| Total LLM Calls | {session.total_llm_calls} |")
        md.append(f"| Average Confidence | {session.average_confidence:.3f} |")
        md.append(f"| Complexity Level | {session.complexity_level} |")
        md.append(f"| Number of Hops | {len(session.hops)} |")
        md.append(f"| Sub-questions Generated | {len(session.decomposition)} |")
        md.append("")
        
        # Performance breakdown
        md.append("### ⏱️ Performance Breakdown")
        md.append("")
        md.append("| Hop | Question | Chunks | Confidence | Search Time | LLM Time |")
        md.append("|-----|----------|--------|------------|-------------|----------|")
        for hop in session.hops:
            question_short = hop.question[:50] + "..." if len(hop.question) > 50 else hop.question
            md.append(f"| {hop.hop_number} | {question_short} | {hop.search_result.total_chunks} | {hop.search_result.confidence:.2f} | {hop.search_result.search_time:.2f}s | {hop.llm_response_time:.1f}s |")
        md.append("")
        
        # Chunk ID summary for debugging
        md.append("### 🆔 Chunk IDs Summary")
        md.append("")
        md.append("**All Chunk IDs retrieved in this session:**")
        md.append("")
        all_chunk_ids = []
        for hop in session.hops:
            for chunk in hop.search_result.chunks:
                chunk_id = chunk.metadata.get('chunk_id', 'Unknown') if chunk.metadata else 'Unknown'
                all_chunk_ids.append(f"Hop {hop.hop_number}: `{chunk_id}`")
        
        if all_chunk_ids:
            for chunk_id_info in all_chunk_ids:
                md.append(f"- {chunk_id_info}")
        else:
            md.append("- No chunk IDs found")
        md.append("")
        
        # Technical details
        md.append("## 🔧 Technical Details")
        md.append("")
        md.append("**Session Configuration:**")
        md.append("- **RAG System:** Multi-hop RAG with LLM-guided decomposition")
        md.append("- **Language Model:** GPT-4o-2024-08-06")
        md.append("- **Vector Database:** Weaviate")
        md.append("- **Complexity Detection:** LLM-based analysis")
        md.append("- **Chunk Retrieval:** Semantic similarity search")
        md.append("- **Answer Synthesis:** Multi-source integration with confidence scoring")
        md.append("")
        
        # Footer
        md.append("---")
        md.append("")
        md.append(f"*Generated by JAILA RAG Multi-hop Logger v2.0*  ")
        md.append(f"*Complete session documentation: {session.session_id}*  ")
        md.append(f"*Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*")
        
        # Filter out None values and ensure all items are strings
        md_filtered = []
        for item in md:
            if item is None:
                md_filtered.append("")  # Replace None with empty string
            elif isinstance(item, str):
                md_filtered.append(item)
            else:
                md_filtered.append(str(item))  # Convert non-strings to strings
        
        return '\n'.join(md_filtered)
    
    def _add_to_daily_log(self):
        """Add session summary to daily log"""
        if not self.current_session:
            return
        
        today = datetime.now().strftime("%Y-%m-%d")
        daily_file = self.log_dir / "daily" / f"{today}.jsonl"
        
        summary = {
            "timestamp": self.current_session.timestamp,
            "session_id": self.current_session.session_id,
            "query": self.current_session.original_query,
            "complexity": self.current_session.complexity_level,
            "sub_questions": len(self.current_session.decomposition),
            "hops": len(self.current_session.hops),
            "total_chunks": self.current_session.total_chunks_found,
            "execution_time": self.current_session.total_execution_time,
            "average_confidence": self.current_session.average_confidence,
            "markdown_file": f"logs/sessions/{self.current_session.session_id}.md"
        }
        
        with open(daily_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(summary, ensure_ascii=False) + '\n')
    
    def get_session_summary(self, session_id: str) -> Dict[str, Any]:
        """Get summary of a specific session"""
        log_file = self.log_dir / "sessions" / f"{session_id}.json"
        
        if not log_file.exists():
            return {"error": "Session not found"}
        
        with open(log_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def list_recent_sessions(self, limit: int = 10) -> List[Dict[str, Any]]:
        """List recent sessions"""
        session_files = sorted(
            (self.log_dir / "sessions").glob("*.json"),
            key=lambda x: x.stat().st_mtime,
            reverse=True
        )
        
        sessions = []
        for file in session_files[:limit]:
            try:
                with open(file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    sessions.append({
                        "session_id": data["session_id"],
                        "timestamp": data["timestamp"],
                        "query": data["original_query"],
                        "complexity": data["complexity_level"],
                        "execution_time": data["total_execution_time"],
                        "markdown_file": f"logs/sessions/{data['session_id']}.md"
                    })
            except Exception as e:
                print(f"Error reading {file}: {e}")
        
        return sessions

# Global logger instance
multihop_logger = MultihopLogger() 