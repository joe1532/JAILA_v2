#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RAG WITH TRACKING - Wrapper der integrerer tracking med RAG systemet

Gør det nemt at aktivere detaljeret tracking af query decomposition
"""

import time
from typing import Dict, List, Any, Optional
from query_decomposition_tracker import QueryDecompositionTracker, DecompositionIntegrationHelper

class TrackedRAGWrapper:
    """
    Wrapper der tilføjer tracking til eksisterende RAG system
    """
    
    def __init__(self, rag_system, output_dir: str = "output_svar", enable_tracking: bool = True):
        self.rag_system = rag_system
        self.enable_tracking = enable_tracking
        self.tracker = QueryDecompositionTracker(output_dir) if enable_tracking else None
        
        print(f"✅ TrackedRAGWrapper initialized")
        print(f"   Tracking: {'ENABLED' if enable_tracking else 'DISABLED'}")
        print(f"   Output directory: {output_dir}")
    
    def ask(self, question: str, **kwargs) -> Dict[str, Any]:
        """
        Process question with optional tracking
        """
        
        if not self.enable_tracking or not self.tracker:
            # Direct processing without tracking
            return self.rag_system.ask(question, **kwargs)
        
        # Start tracking session
        session_id = self.tracker.start_session(question)
        start_time = time.time()
        
        try:
            # Check if decomposition will be triggered (if possible)
            if hasattr(self.rag_system, 'config'):
                config = self.rag_system.config
                decomposition_enabled = getattr(config, 'enable_query_decomposition', False)
                auto_decompose = getattr(config, 'auto_decompose_complex_queries', False)
                
                if decomposition_enabled and auto_decompose:
                    # Try to predict if decomposition will trigger
                    if hasattr(self.rag_system, 'query_decomposer'):
                        decomposer = self.rag_system.query_decomposer
                        if hasattr(decomposer, 'should_decompose'):
                            should_decompose = decomposer.should_decompose(question)
                            complexity = getattr(decomposer, 'classify_complexity', lambda x: 'unknown')(question)
                            self.tracker.set_decomposition_triggered(should_decompose, f"Complexity: {complexity}")
            
            # Process the question
            result = self.rag_system.ask(question, **kwargs)
            
            # Extract decomposition information
            self._track_decomposition_results(result, time.time() - start_time)
            
            # End session and generate markdown
            markdown_file = self.tracker.end_session()
            
            # Add tracking info to result
            result['tracking'] = {
                'session_id': session_id,
                'markdown_file': markdown_file,
                'tracking_enabled': True
            }
            
            return result
            
        except Exception as e:
            print(f"❌ Error during tracking: {e}")
            # Try to end session gracefully
            if self.tracker.current_session:
                self.tracker.end_session()
            # Re-raise the exception
            raise
    
    def _track_decomposition_results(self, result: Dict[str, Any], total_time: float):
        """Extract and track results from RAG response"""
        
        # Check if decomposition was actually used
        decomposition_used = result.get('advanced_metadata', {}).get('decomposition_used', False)
        processing_method = result.get('advanced_metadata', {}).get('processing_method', 'unknown')
        
        if not decomposition_used:
            # Update decomposition status if it wasn't triggered
            self.tracker.set_decomposition_triggered(False, f"Processing method: {processing_method}")
        
        # Track sub-questions if decomposition was used
        if decomposition_used and 'decomposition' in result:
            decomp_data = result['decomposition']
            sub_questions = decomp_data.get('sub_questions', [])
            sub_answers = decomp_data.get('sub_answers', [])
            sub_search_queries = decomp_data.get('sub_search_queries', sub_questions)  # Fallback to sub_questions
            sub_chunks = decomp_data.get('sub_chunks', [])
            
            for i, (sub_q, sub_a) in enumerate(zip(sub_questions, sub_answers)):
                # Get search query for this sub-question
                search_query = sub_search_queries[i] if i < len(sub_search_queries) else sub_q
                
                # Get chunks for this sub-question
                chunks = sub_chunks[i] if i < len(sub_chunks) else []
                chunks_found = len(chunks)
                
                # Extract top chunks with scores
                top_chunks = []
                for chunk in chunks[:3]:  # Top 3 chunks
                    if isinstance(chunk, dict):
                        top_chunks.append({
                            'content': chunk.get('content', chunk.get('text', 'No content'))[:200],
                            'score': chunk.get('score', chunk.get('relevance', 0.0)),
                            'metadata': chunk.get('metadata', {})
                        })
                    else:
                        top_chunks.append({
                            'content': str(chunk)[:200],
                            'score': 0.0,
                            'metadata': {}
                        })
                
                # Classify question type and complexity
                question_type = self._classify_question_type(sub_q)
                complexity = self._classify_complexity(sub_q)
                
                # Estimate processing time per sub-question
                sub_processing_time = total_time / len(sub_questions) if sub_questions else total_time
                
                self.tracker.add_sub_question(
                    sub_question=sub_q,
                    question_type=question_type,
                    complexity=complexity,
                    search_query=search_query,
                    search_type="hybrid",  # Default, could be extracted from metadata
                    chunks_found=chunks_found,
                    top_chunks=top_chunks,
                    answer=sub_a,
                    processing_time=sub_processing_time,
                    search_metadata={}
                )
        
        # Set final answer
        final_answer = result.get('answer', '')
        self.tracker.set_final_answer(final_answer, total_time)
        
        # Add evaluation scores if available
        if 'evaluation_scores' in result:
            self.tracker.set_evaluation_scores(result['evaluation_scores'])
        
        # Add metadata
        if 'advanced_metadata' in result:
            for key, value in result['advanced_metadata'].items():
                self.tracker.add_metadata(key, value)
    
    def _classify_question_type(self, question: str) -> str:
        """Classify the type of question"""
        question_lower = question.lower()
        
        if any(word in question_lower for word in ['hvad er', 'definer', 'definition']):
            return "definition"
        elif any(word in question_lower for word in ['sammenhæng', 'relation', 'forbindelse']):
            return "relationship"
        elif any(word in question_lower for word in ['hvordan', 'procedure', 'proces']):
            return "procedure"
        elif any(word in question_lower for word in ['forskelle', 'sammenlign', 'difference']):
            return "comparison"
        elif any(word in question_lower for word in ['konsekvens', 'resultat', 'virkning']):
            return "consequence"
        else:
            return "analysis"
    
    def _classify_complexity(self, question: str) -> str:
        """Classify the complexity of question"""
        question_lower = question.lower()
        word_count = len(question.split())
        
        # Simple indicators
        if word_count <= 5 and any(word in question_lower for word in ['hvad er', 'definer']):
            return "simple"
        
        # Complex indicators
        complex_indicators = ['sammenhæng', 'interagerer', 'påvirker', 'forskel', 'kombination']
        if any(indicator in question_lower for indicator in complex_indicators):
            return "complex"
        
        # Multiple law references
        law_count = len([w for w in question.split() if w.upper() in ['ABL', 'LL', 'KSL', 'PBL']])
        if law_count > 1:
            return "complex"
        
        return "medium"
    
    def get_tracking_summary(self) -> Optional[Dict[str, Any]]:
        """Get summary of tracking sessions"""
        if self.tracker:
            return self.tracker.get_session_summary()
        return None

def create_tracked_rag(rag_system, output_dir: str = "output_svar") -> TrackedRAGWrapper:
    """
    Factory function to create a tracked RAG system
    """
    return TrackedRAGWrapper(rag_system, output_dir)

def demo_tracked_rag():
    """Demo of tracked RAG system"""
    
    print("🧪 TRACKED RAG SYSTEM DEMO")
    print("=" * 60)
    
    try:
        from multihop_rag.juridisk_rag_langchain import MultihopJuridiskRAG, LangChainRAGConfig
        
        # Create RAG system with decomposition enabled
        config = LangChainRAGConfig(
            enable_query_decomposition=True,
            auto_decompose_complex_queries=True,
            decomposition_complexity_threshold="medium"
        )
        
        rag_system = MultihopJuridiskRAG(config=config, verbose=True)
        
        # Wrap with tracking
        tracked_rag = TrackedRAGWrapper(rag_system, "output_svar")
        
        # Test questions
        test_questions = [
            "Sammenhæng mellem ABL § 19 og LL § 16 A ved maskeret udbytte",  # Complex
            "Hvad er LL § 16 A?",  # Simple
            "Hvordan påvirker KSL andre skattelove?"  # Complex
        ]
        
        results = []
        
        for i, question in enumerate(test_questions, 1):
            print(f"\n{'='*60}")
            print(f"🧪 TEST {i}: {question}")
            print(f"{'='*60}")
            
            try:
                result = tracked_rag.ask(question)
                
                # Show tracking info
                tracking_info = result.get('tracking', {})
                if tracking_info['tracking_enabled']:
                    print(f"✅ Tracking completed!")
                    print(f"   Session ID: {tracking_info['session_id']}")
                    print(f"   Markdown file: {tracking_info['markdown_file']}")
                
                results.append(result)
                
            except Exception as e:
                print(f"❌ Test {i} failed: {e}")
                continue
        
        # Show summary
        summary = tracked_rag.get_tracking_summary()
        if summary:
            print(f"\n📊 TRACKING SUMMARY:")
            print(f"   Total sessions: {summary['total_sessions']}")
            print(f"   Decomposition rate: {summary.get('decomposition_rate', 0):.1%}")
            print(f"   Average processing time: {summary.get('avg_processing_time', 0):.2f}s")
        
        print(f"\n🎉 Demo completed! Check output_svar/ for markdown files.")
        
        return results
        
    except ImportError as e:
        print(f"⚠️ Import error: {e}")
        print("Running simplified demo instead...")
        
        # Simplified demo with mock RAG system
        class MockRAG:
            def ask(self, question, **kwargs):
                return {
                    'answer': f"Mock answer for: {question}",
                    'advanced_metadata': {
                        'decomposition_used': 'kompleks' in question.lower(),
                        'processing_method': 'decomposition' if 'kompleks' in question.lower() else 'direct'
                    },
                    'decomposition': {
                        'sub_questions': ['Mock sub-question 1', 'Mock sub-question 2'],
                        'sub_answers': ['Mock sub-answer 1', 'Mock sub-answer 2']
                    } if 'kompleks' in question.lower() else {}
                }
        
        mock_rag = MockRAG()
        tracked_rag = TrackedRAGWrapper(mock_rag, "output_svar")
        
        result = tracked_rag.ask("Test spørgsmål med kompleks indhold")
        print(f"✅ Mock demo completed")
        
        return [result]

if __name__ == "__main__":
    demo_tracked_rag() 