#!/usr/bin/env python3
"""
JAILA AI-Agent Terminal Interface - PHASE 5A OPTIMIZED
Læser input fra AI-agent input mappe og processer med native JAILA komponenter
PHASE 5A ROUTING: All Danish legal content → Agent Controller for Enhanced Subsumption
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

class AIAgentTerminalPhase5A:
    """Terminal-based AI-Agent med Phase 5A Enhanced Subsumption prioritering"""
    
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
        print("🔧 Initialiserer JAILA AI-Agent (Phase 5A Optimized)...")
        
        try:
            # Initialize Agent Controller (native with Phase 5A)
            from core.ai_agent.agents.agent_controller import AgentController
            self.agent_controller = AgentController(verbose=False)
            print("✅ Agent Controller med Phase 5A Hybrid Subsumption initialiseret")
            
            # Initialize RAG Adapter (native)
            from core.ai_agent.tools.rag_adapter import RAGAdapter
            self.rag_adapter = RAGAdapter()
            print("✅ RAG Adapter initialiseret")
            
            # Initialize SimpleRAG (native)
            from core.rag_system.simple_rag import SimpleRAG, RAGConfig
            self.simple_rag = SimpleRAG(RAGConfig(verbose=False))
            print("✅ SimpleRAG initialiseret")
            
            # Initialize Enhanced Multihop (native) - fallback for non-legal queries
            try:
                from core.rag_system.enhanced_multihop_rag import EnhancedMultihopRAG
                self.enhanced_multihop = EnhancedMultihopRAG()
                self.enhanced_multihop_available = True
                print("✅ Enhanced Multihop RAG initialiseret (fallback for non-legal)")
            except Exception as e:
                print(f"⚠️ Enhanced Multihop ikke tilgængelig: {e}")
                self.enhanced_multihop = None
                self.enhanced_multihop_available = False
            
            print("🎉 Alle native JAILA komponenter med Phase 5A prioritering initialiseret!")
            
        except Exception as e:
            print(f"❌ Fejl ved initialisering: {e}")
            raise
    
    def watch_input_folder(self):
        """Watch input folder for new files and process them"""
        print(f"\n👁️ Overvåger input mappe: {self.input_folder}")
        print("💡 Placer filer i mappen for at starte AI-Agent processing")
        print("📁 Understøttede formater: .txt, .md, .json")
        print("🎯 PHASE 5A: Juridiske queries bruges automatisk Enhanced Subsumption")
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
            
            # Determine processing type (Phase 5A optimized)
            processing_type = self.determine_processing_type(content)
            print(f"🎯 Processing type: {processing_type}")
            
            # Process with appropriate method
            start_time = time.time()
            
            if processing_type == "agent_analysis":
                result = self.process_with_agent_controller(content)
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
        """Determine the best processing approach - PHASE 5A OPTIMIZED ROUTING"""
        content_lower = content.lower().strip()
        
        # Check for specific AI-Agent commands
        if any(cmd in content_lower for cmd in ['/agent', '/analyze', '/research']):
            return "agent_analysis"
        
        # PHASE 5A ROUTING: All Danish legal content → Agent Controller
        # This ensures Phase 5A Enhanced Subsumption is used for ALL juridical cases
        danish_legal_indicators = [
            # Legal references
            '§', 'stk', 'nr', 'ligningslov', 'kildeskattelov', 'personskattelov', 
            'aktieavancebeskatningslov', 'kursgevinstlov', 'skatteforvaltningslov',
            
            # Legal concepts
            'skattepligt', 'skattemæssig', 'beskatning', 'dobbeltbeskatning', 'lempelse',
            'udlandslempelse', 'bopæl', 'hjemmehørende', 'indkomst', 'avance',
            
            # International tax
            'dobbeltbeskatningsoverenskomst', 'dbo', 'traktat', 'overenskomst',
            'pendler', 'udland', 'grænse', 'international',
            
            # Legal analysis terms
            'betingelser', 'krav', 'forudsætninger', 'juridisk', 'retlig',
            'regel', 'bestemmelse', 'forskrift', 'lov', 'retsregel',
            
            # Case-specific terms
            'case', 'sag', 'situation', 'faktum', 'forhold', 'omstændigheder',
            'statsborger', 'arbejder', 'modtager', 'familie', 'børn', 'ægtefælle'
        ]
        
        # If ANY Danish legal indicator is found → Agent Controller (Phase 5A)
        if any(indicator in content_lower for indicator in danish_legal_indicators):
            return "agent_analysis"
        
        # Complex legal analysis patterns → Agent Controller  
        complex_legal_patterns = [
            'sammenlign', 'forskel', 'forhold mellem', 'koordination',
            'betingelser.*centrale.*vurdere', 'hvilke.*vil.*være.*centrale',
            'eventuelle hindringer', 'relation til', 'i forhold til',
            'påvirkning.*af', 'konsekvenser.*af', 'samspil mellem',
            'opnå.*lempelse', 'kan.*han.*opnå', 'vil.*være.*centrale'
        ]
        
        if any(pattern in content_lower for pattern in complex_legal_patterns):
            return "agent_analysis"
        
        # Word count + legal context analysis
        if len(content.split()) > 30:  # Reduced threshold for legal content
            # Check if it contains legal context indicators
            legal_context_terms = [
                'flytter', 'bor', 'arbejder', 'pendler', 'modtager', 
                'beskatter', 'skattemyndighed', 'myndighed'
            ]
            if any(term in content_lower for term in legal_context_terms):
                return "agent_analysis"
            
            # If not legal but complex → multihop for general reasoning
            return "multihop"
        
        # ANY paragraph reference → legal → Agent Controller
        if '§' in content_lower:
            return "agent_analysis"
        
        # Fallback patterns for Enhanced Multihop (non-legal complex reasoning)
        multihop_patterns = [
            'hvordan påvirker', 'sammenhæng mellem', 'hvad sker hvis',
            'samtidig med', 'på trods af', 'selvom', 'både.*og.*samtidig'
        ]
        
        if any(pattern in content_lower for pattern in multihop_patterns):
            return "multihop"
        
        # Default to simple query for basic questions
        return "simple"
    
    def process_with_agent_controller(self, content: str) -> Dict[str, Any]:
        """Process using Agent Controller (with Phase 5A Enhanced Subsumption)"""
        print("🤖 Processing med Agent Controller (Phase 5A Enhanced Subsumption)...")
        
        try:
            # Use Agent Controller - it will automatically use Phase 5A if applicable
            response = self.agent_controller.process_query(content)
            
            return {
                "type": "agent_analysis",
                "query": content,
                "response": response.get('answer', 'Ingen respons'),
                "confidence": response.get('confidence', 0.0),
                "tools_used": response.get('tools_used', []),
                "research_steps": response.get('research_steps', []),
                "sources": response.get('sources', []),
                "metadata": {
                    **response.get('metadata', {}),
                    "phase_5a_enhanced": response.get('phase_5a_analysis') is not None,
                    "processing_type": "phase_5a_enhanced" if response.get('phase_5a_analysis') else "enhanced_multihop"
                }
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
    
    def process_multihop_query(self, content: str) -> Dict[str, Any]:
        """Process using Enhanced Multihop RAG (for non-legal complex queries)"""
        if not self.enhanced_multihop_available:
            print("⚠️ Enhanced Multihop ikke tilgængelig - fallback til SimpleRAG")
            return self.process_simple_query(content)
        
        print("🧠 Processing med Enhanced Multihop RAG (non-legal complex reasoning)...")
        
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
            "jaila_version": "phase_5a_optimized",
            "enhanced_features": [
                "automatic_phase_5a",
                "hybrid_semantic_subsumption",
                "structured_output"
            ]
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
            f.write(f"# JAILA AI-Agent Enhanced Resultat\n\n")
            f.write(f"**Processing Type:** {result.get('type', 'unknown')}\n\n")
            f.write(f"**Query:** {result.get('query', 'N/A')}\n\n")
            f.write(f"**Confidence:** {result.get('confidence', 0.0):.2f}\n\n")
            
            if result.get('response'):
                f.write(f"## Respons\n\n{result['response']}\n\n")
            
            if result.get('sources'):
                f.write(f"## Legal Sources\n\n")
                for i, source in enumerate(result['sources'], 1):
                    title = source.get('title', 'Ingen titel')
                    f.write(f"{i}. **{title}**\n")
                    if source.get('content'):
                        preview = source['content'][:200] + "..." if len(source['content']) > 200 else source['content']
                        f.write(f"   {preview}\n\n")
            
            # Add processing-specific information
            metadata = result.get('metadata', {})
            if metadata.get('phase_5a_enhanced'):
                f.write(f"## Phase 5A Enhanced Subsumption\n\n")
                f.write(f"✅ Automatic Phase 5A activation\n")
                f.write(f"🧠 Hybrid Semantic Subsumption used\n")
                f.write(f"📊 LLM reasoning + text-embedding-3-large precision\n\n")
            
            if result['type'] == 'enhanced_multihop':
                f.write(f"## Multihop Detaljer\n\n")
                f.write(f"- **Kompleksitet:** {result.get('complexity', 'N/A')}\n")
                f.write(f"- **Sub-spørgsmål:** {len(result.get('sub_questions', []))}\n")
                f.write(f"- **Hops:** {len(result.get('hop_results', []))}\n")
                f.write(f"- **Total dokumenter:** {result.get('total_documents', 0)}\n")
                f.write(f"- **Eksekveringstid:** {result.get('execution_time', 0.0):.1f}s\n\n")
            
            # Add metadata
            if metadata:
                f.write(f"## System Metadata\n\n")
                for key, value in metadata.items():
                    f.write(f"- **{key.replace('_', ' ').title()}:** {value}\n")

def main():
    """Main function"""
    print("🚀 JAILA AI-Agent Terminal Interface (Phase 5A Optimized)")
    print("=" * 60)
    print("🎯 ALLE JURIDISKE QUERIES → Phase 5A Enhanced Subsumption")
    print("🧠 Hybrid Semantic System: LLM + text-embedding-3-large")
    print("📊 Automatic juridical reasoning with traceable evidence")
    print()
    
    # Initialize AI-Agent Terminal
    try:
        agent = AIAgentTerminalPhase5A()
        
        # Show status
        print("\n📊 SYSTEM STATUS:")
        print(f"✅ Agent Controller (Phase 5A Hybrid): Aktiv")
        print(f"✅ RAG Adapter: Aktiv") 
        print(f"✅ SimpleRAG: Aktiv")
        print(f"{'✅' if agent.enhanced_multihop_available else '❌'} Enhanced Multihop (non-legal): {'Aktiv' if agent.enhanced_multihop_available else 'Ikke tilgængelig'}")
        
        print(f"\n📁 INPUT FOLDER: {agent.input_folder}")
        print(f"📁 OUTPUT FOLDER: {agent.output_folder}")
        
        print("\n🎯 ROUTING STRATEGI:")
        print("• Juridiske queries → Agent Controller (Phase 5A)")
        print("• Komplekse ikke-juridiske → Enhanced Multihop")
        print("• Simple queries → SimpleRAG")
        
        # Start watching
        agent.watch_input_folder()
        
    except Exception as e:
        print(f"❌ Startup fejl: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main() 