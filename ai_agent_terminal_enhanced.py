# -*- coding: utf-8 -*-
#!/usr/bin/env python3
"""
JAILA AI-Agent Terminal Interface - ENHANCED VERSION
Automatisk Phase 5A aktivering + Struktureret output format
"""

import sys
import json
import time
import os
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List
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


class AIAgentTerminalEnhanced:
    """Enhanced AI-Agent Terminal with automatic Phase 5A activation"""
    
    def __init__(self, input_folder: str = "AI-agent input", output_folder: str = "AI-agent output"):
        self.input_folder = Path(input_folder)
        self.output_folder = Path(output_folder)
        
        self.input_folder.mkdir(exist_ok=True)
        self.output_folder.mkdir(exist_ok=True)
        
        self.initialize_components()
    
    def initialize_components(self):
        """Initialize all JAILA components"""
        print("🔧 Initialiserer ENHANCED JAILA komponenter...")
        
        try:
            # Initialize Agent Controller (native)
            from core.ai_agent.agents.agent_controller import AgentController
            self.agent_controller = AgentController(verbose=False)
            print("✅ Agent Controller med Phase 5A initialiseret")
            
            # Initialize RAG Adapter (native)
            from core.ai_agent.tools.rag_adapter import RAGAdapter
            self.rag_adapter = RAGAdapter()
            print("✅ RAG Adapter initialiseret")
            
            # Initialize SimpleRAG (native)
            from core.rag_system.simple_rag import SimpleRAG, RAGConfig
            self.simple_rag = SimpleRAG(RAGConfig(verbose=False))
            print("✅ SimpleRAG initialiseret")
            
            # Initialize Enhanced Multihop (optional)
            try:
                from core.rag_system.enhanced_multihop_rag import EnhancedMultihopRAG
                self.enhanced_multihop = EnhancedMultihopRAG()
                self.enhanced_multihop_available = True
                print("✅ Enhanced Multihop RAG initialiseret")
            except Exception as e:
                print(f"⚠️ Enhanced Multihop ikke tilgængelig: {e}")
                self.enhanced_multihop = None
                self.enhanced_multihop_available = False
            
            print("🎉 ENHANCED komponenter klar med automatisk Phase 5A!")
            
        except Exception as e:
            print(f"❌ Fejl ved initialisering: {e}")
            raise
    
    def watch_input_folder(self):
        """Watch input folder for new files"""
        print(f"\n👁️ ENHANCED Terminal overvåger: {self.input_folder}")
        print("🔬 Automatisk Phase 5A aktivering for juridiske queries")
        print("📊 Struktureret output med legal reasoning extraction")
        print("⏹️ Tryk Ctrl+C for at stoppe")
        print("-" * 60)
        
        processed_files = set()
        
        try:
            while True:
                new_files = []
                for file_path in self.input_folder.iterdir():
                    if file_path.is_file() and file_path.suffix.lower() in ['.txt', '.md', '.json']:
                        if str(file_path) not in processed_files:
                            new_files.append(file_path)
                
                for file_path in new_files:
                    try:
                        print(f"\n🔍 Ny fil detekteret: {file_path.name}")
                        self.process_input_file(file_path)
                        processed_files.add(str(file_path))
                    except Exception as e:
                        print(f"❌ Fejl ved processing af {file_path.name}: {e}")
                
                time.sleep(2)
                
        except KeyboardInterrupt:
            print("\n👋 Enhanced AI-Agent Terminal stoppet")
    
    def process_input_file(self, file_path: Path):
        """Process file with enhanced Phase 5A logic"""
        print(f"📄 Enhanced processer: {file_path.name}")
        
        try:
            content = self.read_file_content(file_path)
            if not content.strip():
                print("⚠️ Tom fil - springer over")
                return
            
            processing_type = self.determine_enhanced_processing_type(content)
            print(f"🎯 Enhanced processing type: {processing_type}")
            
            start_time = time.time()
            
            if processing_type == "phase_5a_enhanced":
                result = self.process_with_phase_5a_enhanced(content)
            elif processing_type == "agent_analysis":
                result = self.process_with_agent_controller(content)
            else:
                result = self.process_simple_query(content)
            
            processing_time = time.time() - start_time
            
            output_file = self.save_enhanced_result(file_path, result, processing_type, processing_time)
            
            print(f"✅ Enhanced completed i {processing_time:.1f}s")
            print(f"💾 Enhanced output: {output_file.name}")
            
        except Exception as e:
            print(f"❌ Enhanced processing fejl: {e}")
    
    def determine_enhanced_processing_type(self, content: str) -> str:
        """ENHANCED processing type detection with auto Phase 5A"""
        content_lower = content.lower().strip()
        
        # ENHANCED Phase 5A auto-detection patterns
        phase_5a_patterns = [
            'kan.*opnaa', 'har.*ret.*til', 'opfylder.*betingelser',
            'vurdere.*om', 'undersoege.*om', 'afgoere.*om',
            'ligningslov', 'kildeskattelov', 'udlandslempelse',
            'skattemaessigt hjemmehoerende', 'pendler', 'dobbeltbeskatning',
            'betingelser.*centrale', 'eventuelle hindringer', 'relation til',
            'kan han', 'kan hun', 'opfylder', 'gaelder'
        ]
        
        # AUTO-ACTIVATE Phase 5A for legal queries
        should_use_phase_5a = (
            any(pattern in content_lower for pattern in phase_5a_patterns) or
            content_lower.count('§') >= 1 or
            len(content.split()) > 50
        )
        
        if should_use_phase_5a:
            return "phase_5a_enhanced"
        
        if any(cmd in content_lower for cmd in ['/agent', '/analyze']):
            return "agent_analysis"
        
        return "simple"
    
    def process_with_phase_5a_enhanced(self, content: str) -> Dict[str, Any]:
        """Process with Phase 5A and structured output"""
        print("🔬 Processing med Phase 5A Enhanced + Struktureret Output...")
        
        try:
            response = self.agent_controller.process_query(content)
            
            structured_result = {
                "type": "phase_5a_enhanced_subsumption", 
                "query": content,
                "phase_5a_enhanced": True,
                "legal_analysis": {
                    "conclusion": response.get('answer', 'Ingen konklusion'),
                    "overall_confidence": response.get('confidence', 0.0),
                    "legal_reasoning": self.extract_legal_reasoning(response),
                    "subsumption_results": self.extract_subsumption_data(response),
                    "evidence_chains": self.extract_evidence_chains(response),
                    "missing_facts": self.extract_missing_facts(response),
                    "applied_rules": self.extract_applied_rules(response)
                },
                "performance_metrics": {
                    "processing_time": response.get('processing_time', 0.0),
                    "tools_used": response.get('tools_used', []),
                    "legal_sources": len(response.get('sources', []))
                },
                "sources": response.get('sources', [])
            }
            
            return structured_result
            
        except Exception as e:
            print(f"⚠️ Phase 5A fejl: {e}")
            return self.process_with_agent_controller(content)
    
    def extract_legal_reasoning(self, response: Dict[str, Any]) -> Dict[str, Any]:
        """Extract legal reasoning components"""
        reasoning = {
            "methodology": "Phase 5A Enhanced Subsumption",
            "reasoning_steps": [],
            "legal_principles": []
        }
        
        tools_used = response.get('tools_used', [])
        if 'Phase 5A Enhanced Subsumption' in tools_used:
            reasoning["methodology"] = "Phase 5A Enhanced Subsumption - Aktivt brugt"
        
        answer = response.get('answer', '')
        if 'Hovedregel' in answer:
            reasoning["reasoning_steps"].append("Hovedregel identificeret")
        if 'Undtagelser' in answer:
            reasoning["reasoning_steps"].append("Undtagelser analyseret")
        if 'Konklusion' in answer:
            reasoning["reasoning_steps"].append("Konklusion udarbejdet")
        
        return reasoning
    
    def extract_subsumption_data(self, response: Dict[str, Any]) -> Dict[str, Any]:
        """Extract subsumption analysis"""
        subsumption = {
            "hybrid_confidence": response.get('confidence', 0.0),
            "llm_confidence": 0.0,
            "embedding_confidence": 0.0,
            "rule_to_fact_matching": []
        }
        
        metadata = response.get('metadata', {})
        if 'subsumption_results' in metadata:
            subsumption.update(metadata['subsumption_results'])
        
        return subsumption
    
    def extract_evidence_chains(self, response: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Extract evidence chains"""
        chains = []
        
        sources = response.get('sources', [])
        for i, source in enumerate(sources):
            chain = {
                "chain_id": f"evidence_chain_{i+1}",
                "source_title": source.get('title', 'Ukjent kilde'),
                "evidence_strength": "medium",
                "legal_relevance": "high" if '§' in source.get('text', '') else "medium"
            }
            chains.append(chain)
        
        return chains
    
    def extract_missing_facts(self, response: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Extract missing facts analysis"""
        missing_facts = []
        
        answer = response.get('answer', '')
        if 'yderligere oplysninger' in answer.lower():
            missing_facts.append({
                "fact_type": "Additional Information Required",
                "severity": "medium",
                "description": "Yderligere oplysninger noedvendige"
            })
        
        if 'konsultere' in answer.lower():
            missing_facts.append({
                "fact_type": "Professional Consultation",
                "severity": "low",
                "description": "Anbefaling om professionel raadgivning"
            })
        
        return missing_facts
    
    def extract_applied_rules(self, response: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Extract applied legal rules"""
        rules = []
        
        answer = response.get('answer', '')
        
        import re
        paragraph_matches = re.findall(r'§\s*(\d+\s*[A-Za-z]*)', answer)
        for match in paragraph_matches:
            rules.append({
                "rule_reference": f"§ {match}",
                "rule_type": "Statutory Law",
                "application_result": "analyzed",
                "relevance": "high"
            })
        
        if 'ligningslov' in answer.lower():
            rules.append({
                "rule_reference": "Ligningsloven",
                "rule_type": "Tax Law",
                "application_result": "applied",
                "relevance": "primary"
            })
        
        return rules
    
    def read_file_content(self, file_path: Path) -> str:
        """Read file content"""
        try:
            if file_path.suffix.lower() == '.json':
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    return data.get('query', '') or data.get('content', '') or str(data)
            else:
                with open(file_path, 'r', encoding='utf-8') as f:
                    return f.read()
        except Exception as e:
            print(f"⚠️ Kunne ikke laese {file_path.name}: {e}")
            return ""
    
    def process_with_agent_controller(self, content: str) -> Dict[str, Any]:
        """Process using Agent Controller"""
        print("🤖 Processing med Agent Controller...")
        
        try:
            response = self.agent_controller.process_query(content)
            
            return {
                "type": "agent_analysis",
                "query": content,
                "response": response.get('answer', 'Ingen respons'),
                "confidence": response.get('confidence', 0.0),
                "tools_used": response.get('tools_used', []),
                "sources": response.get('sources', []),
                "metadata": response.get('metadata', {})
            }
            
        except Exception as e:
            print(f"⚠️ Agent Controller fejl: {e}")
            return self.process_simple_query(content)
    
    def process_simple_query(self, content: str) -> Dict[str, Any]:
        """Process using SimpleRAG"""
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
                "response": "Kunne ikke processe query"
            }
    
    def save_enhanced_result(self, input_file: Path, result: Dict[str, Any], processing_type: str, processing_time: float) -> Path:
        """Save enhanced result"""
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_filename = f"{input_file.stem}_enhanced_{processing_type}_{timestamp}.json"
        output_path = self.output_folder / output_filename
        
        result["metadata"] = {
            **result.get("metadata", {}),
            "input_file": input_file.name,
            "processing_type": processing_type,
            "processing_time": processing_time,
            "timestamp": timestamp,
            "jaila_version": "enhanced_with_phase_5a",
            "enhanced_features": ["automatic_phase_5a", "structured_output"]
        }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False, cls=JAILAJSONEncoder)
        
        markdown_path = output_path.with_suffix('.md')
        self.save_enhanced_markdown_result(markdown_path, result)
        
        return output_path
    
    def save_enhanced_markdown_result(self, output_path: Path, result: Dict[str, Any]):
        """Save enhanced markdown"""
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(f"# JAILA AI-Agent Enhanced Resultat\n\n")
            f.write(f"**Processing Type:** {result.get('type', 'unknown')}\n\n")
            f.write(f"**Query:** {result.get('query', 'N/A')}\n\n")
            
            if result.get('phase_5a_enhanced'):
                f.write(f"## 🔬 Phase 5A Enhanced Subsumption Analysis\n\n")
                legal_analysis = result.get('legal_analysis', {})
                
                f.write(f"**Overall Confidence:** {legal_analysis.get('overall_confidence', 0.0):.3f}\n\n")
                
                f.write(f"### Legal Conclusion\n\n")
                f.write(f"{legal_analysis.get('conclusion', 'Ingen konklusion')}\n\n")
                
                subsumption = legal_analysis.get('subsumption_results', {})
                if subsumption:
                    f.write(f"### Subsumption Analysis\n\n")
                    f.write(f"- **Hybrid Confidence:** {subsumption.get('hybrid_confidence', 0.0):.3f}\n")
                    f.write(f"- **LLM Confidence:** {subsumption.get('llm_confidence', 0.0):.3f}\n")
                    f.write(f"- **Embedding Confidence:** {subsumption.get('embedding_confidence', 0.0):.3f}\n\n")
                
                applied_rules = legal_analysis.get('applied_rules', [])
                if applied_rules:
                    f.write(f"### Applied Legal Rules\n\n")
                    for rule in applied_rules:
                        f.write(f"- **{rule.get('rule_reference')}** ({rule.get('rule_type')}) - {rule.get('relevance')} relevance\n")
                    f.write(f"\n")
                
                evidence_chains = legal_analysis.get('evidence_chains', [])
                if evidence_chains:
                    f.write(f"### Evidence Chains\n\n")
                    for chain in evidence_chains:
                        f.write(f"- **{chain.get('chain_id')}:** {chain.get('source_title')} (Strength: {chain.get('evidence_strength')})\n")
                    f.write(f"\n")
                
                missing_facts = legal_analysis.get('missing_facts', [])
                if missing_facts:
                    f.write(f"### Missing Facts Analysis\n\n")
                    for fact in missing_facts:
                        f.write(f"- **{fact.get('fact_type')}** (Severity: {fact.get('severity')}): {fact.get('description')}\n")
                    f.write(f"\n")
                
                performance = result.get('performance_metrics', {})
                f.write(f"### Performance Metrics\n\n")
                f.write(f"- **Processing Time:** {performance.get('processing_time', 0.0):.1f}s\n")
                f.write(f"- **Tools Used:** {', '.join(performance.get('tools_used', []))}\n")
                f.write(f"- **Legal Sources:** {performance.get('legal_sources', 0)}\n\n")
                
            else:
                f.write(f"**Confidence:** {result.get('confidence', 0.0):.2f}\n\n")
                
                if result.get('response'):
                    f.write(f"## Respons\n\n{result['response']}\n\n")
            
            if result.get('sources'):
                f.write(f"## Legal Sources\n\n")
                for i, source in enumerate(result['sources'], 1):
                    title = source.get('title', 'Ingen titel')
                    f.write(f"{i}. **{title}**\n")
                    if source.get('text'):
                        preview = source['text'][:200] + "..." if len(source['text']) > 200 else source['text']
                        f.write(f"   {preview}\n\n")


def main():
    """Main function for Enhanced Terminal"""
    print("🚀 JAILA AI-Agent Terminal ENHANCED Interface")
    print("=" * 60)
    print("🔬 Automatisk Phase 5A aktivering for juridiske queries")
    print("📊 Struktureret output med legal reasoning extraction")
    print()
    
    try:
        agent = AIAgentTerminalEnhanced()
        
        print("\n📊 ENHANCED SYSTEM STATUS:")
        print(f"✅ Agent Controller: Aktiv med Phase 5A support")
        print(f"✅ RAG Adapter: Aktiv")
        print(f"✅ SimpleRAG: Aktiv")
        print(f"🔬 Phase 5A Auto-Detection: AKTIV")
        print(f"📊 Structured Output: AKTIV")
        
        print(f"\n📁 INPUT FOLDER: {agent.input_folder}")
        print(f"📁 OUTPUT FOLDER: {agent.output_folder}")
        
        agent.watch_input_folder()
        
    except Exception as e:
        print(f"❌ Enhanced startup fejl: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main() 