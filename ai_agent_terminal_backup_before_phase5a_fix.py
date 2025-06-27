#!/usr/bin/env python3
"""
JAILA AI-Agent Terminal Interface
Læser input fra AI-agent input mappe og processer med native JAILA komponenter
INGEN LangChain dependencies - kun native JAILA implementation
"""

import sys
import os
import time
import json
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any, Optional
from enum import Enum

# Add current directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

class JAILAJSONEncoder(json.JSONEncoder):
    """Custom JSON encoder that handles Enums and other non-serializable objects"""
    def default(self, obj):
        if isinstance(obj, Enum):
            return obj.value
        return super().default(obj)

class AIAgentTerminal:
    """Terminal-based AI-Agent med native JAILA komponenter"""
    
    def __init__(self, input_folder: str = "AI-agent input", output_folder: str = "AI-agent output"):
        self.input_folder = Path(input_folder)
        self.output_folder = Path(output_folder)
        self.verbose = True
        
        # Ensure folders exist
        self.input_folder.mkdir(exist_ok=True)
        self.output_folder.mkdir(exist_ok=True)
        
        # Initialize native JAILA components
        self.initialize_components()
        
    def initialize_components(self):
        """Initialize all native JAILA components (NO LangChain)"""
        print("🔧 Initialiserer JAILA AI-Agent (Native Implementation)...")
        
        try:
            # Initialize Agent Controller (native)
            from core.ai_agent.agents.agent_controller import AgentController
            self.agent_controller = AgentController(verbose=False)  # Fixed: verbose parameter
            print("✅ Agent Controller initialiseret")
            
            # Initialize RAG Adapter (native)
            from core.ai_agent.tools.rag_adapter import RAGAdapter
            self.rag_adapter = RAGAdapter()
            print("✅ RAG Adapter initialiseret")
            
            # Initialize SimpleRAG (native)
            from core.rag_system.simple_rag import SimpleRAG, RAGConfig
            self.simple_rag = SimpleRAG(RAGConfig(verbose=False))
            print("✅ SimpleRAG initialiseret")
            
            # Initialize Enhanced Multihop (native)
            try:
                from core.rag_system.enhanced_multihop_rag import EnhancedMultihopRAG
                self.enhanced_multihop = EnhancedMultihopRAG()
                self.enhanced_multihop_available = True
                print("✅ Enhanced Multihop RAG initialiseret")
            except Exception as e:
                print(f"⚠️ Enhanced Multihop ikke tilgængelig: {e}")
                self.enhanced_multihop = None
                self.enhanced_multihop_available = False
            
            # Initialize Complexity Detector (native)
            try:
                from core.rag_system.analysis import ComplexityDetector
                self.complexity_detector = ComplexityDetector(verbose=False)
                self.complexity_available = True
                print("✅ Complexity Detector initialiseret")
            except Exception as e:
                print(f"⚠️ Complexity Detector ikke tilgængelig: {e}")
                self.complexity_detector = None
                self.complexity_available = False
            
            print("🎉 Alle native JAILA komponenter initialiseret!")
            
        except Exception as e:
            print(f"❌ Fejl ved initialisering: {e}")
            raise
    
    def watch_input_folder(self):
        """Watch input folder for new files and process them"""
        print(f"\n👁️ Overvåger input mappe: {self.input_folder}")
        print("💡 Placer filer i mappen for at starte AI-Agent processing")
        print("📁 Understøttede formater: .txt, .md, .json")
        print("⏹️ Tryk Ctrl+C for at stoppe")
        print("-" * 60)
        
        processed_files = set()
        
        try:
            while True:
                # Check for new files
                new_files = []
                for file_path in self.input_folder.iterdir():
                    if file_path.is_file() and file_path.suffix.lower() in ['.txt', '.md', '.json']:
                        if str(file_path) not in processed_files:
                            new_files.append(file_path)
                
                # Process new files
                for file_path in new_files:
                    try:
                        print(f"\n🔍 Ny fil detekteret: {file_path.name}")
                        self.process_input_file(file_path)
                        processed_files.add(str(file_path))
                        
                    except Exception as e:
                        print(f"❌ Fejl ved processing af {file_path.name}: {e}")
                
                # Sleep before next check
                time.sleep(2)
                
        except KeyboardInterrupt:
            print("\n👋 AI-Agent Terminal stoppet")
    
    def process_input_file(self, file_path: Path):
        """Process a single input file with AI-Agent"""
        print(f"📄 Processer: {file_path.name}")
        
        try:
            # Read file content
            content = self.read_file_content(file_path)
            if not content.strip():
                print("⚠️ Tom fil - springer over")
                return
            
            # Determine processing type
            processing_type = self.determine_processing_type(content)
            print(f"🎯 Processing type: {processing_type}")
            
            # Process with appropriate method
            start_time = time.time()
            
            if processing_type == "agent_analysis":
                result = self.process_with_agent_controller(content)
            elif processing_type == "complex_legal":
                result = self.process_complex_legal_query(content)
            elif processing_type == "multihop":
                result = self.process_multihop_query(content)
            else:
                result = self.process_simple_query(content)
            
            processing_time = time.time() - start_time
            
            # Save result
            output_file = self.save_result(file_path, result, processing_type, processing_time)
            
            print(f"✅ Completed i {processing_time:.1f}s")
            print(f"💾 Output: {output_file.name}")
            
        except Exception as e:
            print(f"❌ Processing fejl: {e}")
            import traceback
            traceback.print_exc()
    
    def read_file_content(self, file_path: Path) -> str:
        """Read content from file"""
        try:
            if file_path.suffix.lower() == '.json':
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    return data.get('query', '') or data.get('content', '') or str(data)
            else:
                with open(file_path, 'r', encoding='utf-8') as f:
                    return f.read()
        except Exception as e:
            print(f"⚠️ Kunne ikke læse {file_path.name}: {e}")
            return ""
    
    def determine_processing_type(self, content: str) -> str:
        """Determine the best processing approach for the content - ENHANCED VERSION"""
        content_lower = content.lower().strip()
        
        # Check for specific AI-Agent commands
        if any(cmd in content_lower for cmd in ['/agent', '/analyze', '/research']):
            return "agent_analysis"
        
        # Enhanced complex legal patterns detection
        complex_legal_patterns = [
            'sammenlign', 'forskel', 'forhold mellem', 'koordination',
            # International patterns
            'dobbeltbeskatningsoverenskomst', 'dbo', 'mellem.*og', 'ud.*land', 'grænse',
            'skattemæssigt hjemmehørende', 'bopæl.*udland', 'arbejder.*i.*og.*bor.*i',
            'pendler', 'overenskomst', 'traktat', 'international',
            # Multiple legal domains
            'både.*og', 'samt.*også', 'forskellige.*regler', 'flere.*love',
            'koordination mellem', 'samspil mellem', 'forhold til',
            # Complex legal analysis
            'betingelser.*centrale.*vurdere', 'hvilke.*vil.*være.*centrale',
            'eventuelle hindringer', 'relation til', 'i forhold til',
            'påvirkning.*af', 'konsekvenser.*af'
        ]
        
        if any(pattern in content_lower for pattern in complex_legal_patterns):
            return "complex_legal"
        
        # Enhanced multihop patterns detection
        multihop_patterns = [
            'hvordan påvirker', 'sammenhæng', 'konsekvens',
            # Complex reasoning patterns
            'hvad.*sker.*hvis', 'hvilke.*betingelser', 'kan.*han.*også',
            'samtidig.*med', 'på.*trods.*af', 'selvom',
            # Multiple question indicators
            '\\?.*og.*\\?', ', og ', ' samt ', ' eller ',
            # Long complex scenarios
            'flytter.*og.*arbejder', 'bor.*i.*og.*arbejder.*i',
            'familie.*og.*arbejde', 'ægtefælle.*og.*børn'
        ]
        
        if any(pattern in content_lower for pattern in multihop_patterns):
            return "multihop"
        
        # Word count based complexity (like main.py)
        if len(content.split()) > 50:  # Lower threshold than main.py's 12 for AI-Agent
            return "complex_legal"
        
        # Multiple paragraphs mentioned
        if content_lower.count('§') > 1:
            return "complex_legal"
        
        # Legal cross-references (indicates complexity)
        legal_refs = ['ligningslov', 'kildeskattelov', 'personskattelov', 'aktieavance', 'kursgevinst']
        ref_count = sum(1 for ref in legal_refs if ref in content_lower)
        if ref_count > 1:
            return "complex_legal"
        
        # Default to simple query
        return "simple"
    
    def process_with_agent_controller(self, content: str) -> Dict[str, Any]:
        """Process using Agent Controller (Phase 3)"""
        print("🤖 Processing med Agent Controller...")
        
        try:
            # Use Agent Controller for comprehensive analysis
            response = self.agent_controller.process_query(content)
            
            return {
                "type": "agent_analysis",
                "query": content,
                "response": response.get('answer', 'Ingen respons'),
                "confidence": response.get('confidence', 0.0),
                "tools_used": response.get('tools_used', []),
                "research_steps": response.get('research_steps', []),
                "sources": response.get('sources', []),
                "metadata": response.get('metadata', {})
            }
            
        except Exception as e:
            print(f"⚠️ Agent Controller fejl: {e}")
            # Fallback to RAG Adapter
            return self.process_with_rag_adapter(content)
    
    def process_with_rag_adapter(self, content: str) -> Dict[str, Any]:
        """Fallback processing using RAG Adapter"""
        print("🔧 Fallback til RAG Adapter...")
        
        try:
            response = self.rag_adapter.search(content)
            
            return {
                "type": "rag_adapter",
                "query": content,
                "response": response.get('answer', 'Ingen respons'),
                "confidence": response.get('confidence', 0.0),
                "sources": response.get('sources', []),
                "search_time": response.get('search_time', 0.0)
            }
            
        except Exception as e:
            print(f"⚠️ RAG Adapter fejl: {e}")
            # Final fallback to SimpleRAG
            return self.process_simple_query(content)
    
    def process_complex_legal_query(self, content: str) -> Dict[str, Any]:
        """Process complex legal queries with Phase 5A detection"""
        print("⚖️ Processing kompleks juridisk query...")
        
        # Check if this is a Phase 5A test or legal reasoning case
        phase_5a_indicators = [
            'phase 5a', 'enhanced subsumption', 'evidence chain',
            'missing facts', 'reasoning visualization', 'subsumption',
            'juridisk case', 'faktiske forhold', 'retsspørgsmål'
        ]
        
        content_lower = content.lower()
        is_phase_5a_case = any(indicator in content_lower for indicator in phase_5a_indicators)
        
        # Route to Agent Controller for Phase 5A cases
        if is_phase_5a_case:
            print("🎯 Phase 5A case detected - routing to Agent Controller...")
            return self.process_with_agent_controller(content)
        
        # Default to Enhanced Multihop for other complex queries
        if self.enhanced_multihop_available:
            return self.process_multihop_query(content)
        else:
            return self.process_simple_query(content)
    
    def process_multihop_query(self, content: str) -> Dict[str, Any]:
        """Process using Enhanced Multihop RAG"""
        if not self.enhanced_multihop_available:
            print("⚠️ Enhanced Multihop ikke tilgængelig - fallback til SimpleRAG")
            return self.process_simple_query(content)
        
        print("🧠 Processing med Enhanced Multihop RAG...")
        
        try:
            response = self.enhanced_multihop.ask(content)
            
            return {
                "type": "enhanced_multihop",
                "query": content,
                "response": response.final_answer,
                "complexity": response.complexity.value if hasattr(response.complexity, 'value') else str(response.complexity),
                "sub_questions": response.sub_questions,
                "hop_results": [
                    {
                        "hop_number": hop.hop_number,
                        "documents": len(hop.documents),
                        "confidence": hop.confidence
                    } for hop in response.hop_results
                ],
                "confidence": response.total_confidence,
                "execution_time": response.execution_time,
                "total_documents": response.total_documents
            }
            
        except Exception as e:
            print(f"⚠️ Enhanced Multihop fejl: {e}")
            return self.process_simple_query(content)
    
    def process_simple_query(self, content: str) -> Dict[str, Any]:
        """Process using SimpleRAG (fallback)"""
        print("📚 Processing med SimpleRAG...")
        
        try:
            response = self.simple_rag.ask(content)
            
            return {
                "type": "simple_rag",
                "query": content,
                "response": response.answer,
                "confidence": response.confidence,
                "sources": response.sources,
                "metadata": response.metadata
            }
            
        except Exception as e:
            print(f"❌ SimpleRAG fejl: {e}")
            return {
                "type": "error",
                "query": content,
                "error": str(e),
                "response": "Kunne ikke processe query - se fejl detaljer"
            }
    
    def save_result(self, input_file: Path, result: Dict[str, Any], processing_type: str, processing_time: float) -> Path:
        """Save processing result to output folder"""
        
        # Create output filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_filename = f"{input_file.stem}_{processing_type}_{timestamp}.json"
        output_path = self.output_folder / output_filename
        
        # Add metadata
        result["metadata"] = {
            **result.get("metadata", {}),
            "input_file": input_file.name,
            "processing_type": processing_type,
            "processing_time": processing_time,
            "timestamp": timestamp,
            "jaila_version": "native_implementation"
        }
        
        # Save to JSON with custom encoder for Enums
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False, cls=JAILAJSONEncoder)
        
        # Also save human-readable version
        markdown_path = output_path.with_suffix('.md')
        self.save_markdown_result(markdown_path, result)
        
        return output_path
    
    def save_markdown_result(self, output_path: Path, result: Dict[str, Any]):
        """Save human-readable markdown version"""
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(f"# JAILA AI-Agent Resultat\n\n")
            f.write(f"**Processing Type:** {result.get('type', 'unknown')}\n\n")
            f.write(f"**Query:** {result.get('query', 'N/A')}\n\n")
            f.write(f"**Confidence:** {result.get('confidence', 0.0):.2f}\n\n")
            
            if result.get('response'):
                f.write(f"## Respons\n\n{result['response']}\n\n")
            
            if result.get('sources'):
                f.write(f"## Kilder\n\n")
                for i, source in enumerate(result['sources'], 1):
                    title = source.get('title', 'Ingen titel')
                    f.write(f"{i}. **{title}**\n")
                    if source.get('text'):
                        preview = source['text'][:200] + "..." if len(source['text']) > 200 else source['text']
                        f.write(f"   {preview}\n\n")
            
            # Add processing-specific information
            if result['type'] == 'enhanced_multihop':
                f.write(f"## Multihop Detaljer\n\n")
                f.write(f"- **Kompleksitet:** {result.get('complexity', 'N/A')}\n")
                f.write(f"- **Sub-spørgsmål:** {len(result.get('sub_questions', []))}\n")
                f.write(f"- **Hops:** {len(result.get('hop_results', []))}\n")
                f.write(f"- **Total dokumenter:** {result.get('total_documents', 0)}\n")
                f.write(f"- **Eksekveringstid:** {result.get('execution_time', 0.0):.1f}s\n\n")
            
            # Add metadata
            metadata = result.get('metadata', {})
            if metadata:
                f.write(f"## Metadata\n\n")
                for key, value in metadata.items():
                    f.write(f"- **{key.replace('_', ' ').title()}:** {value}\n")

def main():
    """Main function"""
    print("🚀 JAILA AI-Agent Terminal Interface")
    print("=" * 50)
    print("Native implementation - INGEN LangChain dependencies")
    print()
    
    # Initialize AI-Agent Terminal
    try:
        agent = AIAgentTerminal()
        
        # Show status
        print("\n📊 SYSTEM STATUS:")
        print(f"✅ Agent Controller: Aktiv")
        print(f"✅ RAG Adapter: Aktiv") 
        print(f"✅ SimpleRAG: Aktiv")
        print(f"{'✅' if agent.enhanced_multihop_available else '❌'} Enhanced Multihop: {'Aktiv' if agent.enhanced_multihop_available else 'Ikke tilgængelig'}")
        print(f"{'✅' if agent.complexity_available else '❌'} Complexity Detector: {'Aktiv' if agent.complexity_available else 'Ikke tilgængelig'}")
        
        print(f"\n📁 INPUT FOLDER: {agent.input_folder}")
        print(f"📁 OUTPUT FOLDER: {agent.output_folder}")
        
        # Start watching
        agent.watch_input_folder()
        
    except Exception as e:
        print(f"❌ Startup fejl: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main() 