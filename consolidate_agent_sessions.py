#!/usr/bin/env python3
"""
JAILA Agent Session Consolidator
Kombinerer multiple multihop sessions til én samlet Agent reasoning rapport
"""

import json
import os
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any
import re

class AgentSessionConsolidator:
    """Consolidates multiple multihop sessions into one comprehensive report"""
    
    def __init__(self, logs_dir: str = "logs"):
        self.logs_dir = Path(logs_dir)
        self.sessions_dir = self.logs_dir / "sessions"
        
    def find_related_sessions(self, agent_output_file: str) -> List[str]:
        """Find all multihop sessions related to an agent output file"""
        
        # Extract timestamp from agent output filename
        # Example: test jaila ai_agent_analysis_20250627_125120.json
        timestamp_match = re.search(r'(\d{8}_\d{6})', agent_output_file)
        if not timestamp_match:
            print(f"⚠️ No timestamp found in {agent_output_file}")
            return []
        
        agent_timestamp = timestamp_match.group(1)
        print(f"🔍 Looking for sessions around timestamp: {agent_timestamp}")
        
        # Convert to unix timestamp for comparison
        agent_dt = datetime.strptime(agent_timestamp, "%Y%m%d_%H%M%S")
        agent_unix = int(agent_dt.timestamp())
        
        # Find sessions within reasonable time window (±15 minutes)
        related_sessions = []
        time_window = 900  # 15 minutes
        
        if not self.sessions_dir.exists():
            print(f"⚠️ Sessions directory not found: {self.sessions_dir}")
            return []
        
        for session_file in self.sessions_dir.glob("multihop_*.md"):
            # Extract unix timestamp from session filename
            # Example: multihop_1751021425_4e592d2f.md
            session_match = re.search(r'multihop_(\d+)_', session_file.name)
            if session_match:
                session_unix = int(session_match.group(1))
                
                # Check if within time window
                if abs(session_unix - agent_unix) <= time_window:
                    related_sessions.append(session_file.name.replace('.md', ''))
        
        related_sessions.sort()  # Sort chronologically
        print(f"✅ Found {len(related_sessions)} related sessions")
        return related_sessions
    
    def consolidate_sessions(self, agent_output_file: str) -> str:
        """Create consolidated report from multiple sessions"""
        
        # Find related sessions
        session_ids = self.find_related_sessions(agent_output_file)
        
        if not session_ids:
            return "⚠️ No related multihop sessions found"
        
        # Load agent output for context
        agent_data = self._load_agent_output(agent_output_file)
        
        # Generate consolidated report
        report = self._generate_consolidated_report(session_ids, agent_data)
        
        # Save consolidated report
        output_file = self._save_consolidated_report(agent_output_file, report)
        
        return output_file
    
    def _load_agent_output(self, agent_output_file: str) -> Dict:
        """Load the agent output JSON file"""
        try:
            with open(agent_output_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f"⚠️ Could not load agent output: {e}")
            return {}
    
    def _load_session_data(self, session_id: str) -> Dict:
        """Load session data from both MD and JSON if available"""
        session_data = {'id': session_id, 'content': '', 'metadata': {}}
        
        # Try to load JSON first (contains structured data)
        json_file = self.sessions_dir / f"{session_id}.json"
        if json_file.exists():
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    session_data['metadata'] = json.load(f)
            except Exception as e:
                print(f"⚠️ Could not load session JSON {session_id}: {e}")
        
        # Load markdown content
        md_file = self.sessions_dir / f"{session_id}.md"
        if md_file.exists():
            try:
                with open(md_file, 'r', encoding='utf-8') as f:
                    session_data['content'] = f.read()
            except Exception as e:
                print(f"⚠️ Could not load session MD {session_id}: {e}")
        
        return session_data
    
    def _generate_consolidated_report(self, session_ids: List[str], agent_data: Dict) -> str:
        """Generate the consolidated markdown report"""
        
        # Load all session data
        sessions = [self._load_session_data(sid) for sid in session_ids]
        
        # Start building report
        report_lines = []
        
        # Header
        report_lines.extend([
            "# 🤖 JAILA AI-Agent Konsolideret Reasoning Rapport",
            "",
            f"**Genereret:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"**Agent Query:** {agent_data.get('query', 'N/A')[:100]}...",
            f"**Samlet Confidence:** {agent_data.get('confidence', 0.0):.2f}",
            f"**Processing Type:** {agent_data.get('type', 'N/A')}",
            f"**Total Sessions Analyseret:** {len(sessions)}",
            "",
            "---",
            ""
        ])
        
        # Executive Summary
        report_lines.extend([
            "## 📋 Executive Summary",
            "",
            f"**Agent Konklusion:** {agent_data.get('response', 'Ingen respons')}",
            "",
            f"**Phase 5A Enhanced:** {'✅ Ja' if agent_data.get('metadata', {}).get('phase_5a_enhanced') else '❌ Nej'}",
            "",
            "**Tools Used:**"
        ])
        
        for tool in agent_data.get('tools_used', []):
            report_lines.append(f"- {tool}")
        
        report_lines.extend(["", "---", ""])
        
        # Session Analysis Overview
        total_time = 0
        total_chunks = 0
        avg_confidence = 0
        
        report_lines.extend([
            "## 📊 Session Analysis Overview",
            ""
        ])
        
        for i, session in enumerate(sessions, 1):
            metadata = session.get('metadata', {})
            exec_time = metadata.get('total_execution_time', 0)
            chunks = metadata.get('total_chunks_found', 0)
            confidence = metadata.get('average_confidence', 0)
            complexity = metadata.get('complexity_level', 'UNKNOWN')
            
            total_time += exec_time
            total_chunks += chunks
            avg_confidence += confidence
            
            report_lines.extend([
                f"### Session {i}: {session['id']}",
                f"- **Tid:** {exec_time:.1f}s",
                f"- **Chunks:** {chunks}",
                f"- **Confidence:** {confidence:.2f}",
                f"- **Kompleksitet:** {complexity}",
                ""
            ])
        
        # Overall stats
        avg_confidence = avg_confidence / len(sessions) if sessions else 0
        
        report_lines.extend([
            f"**📈 Samlede Statistikker:**",
            f"- Total Processing Tid: {total_time:.1f}s",
            f"- Total Chunks Analyseret: {total_chunks}",
            f"- Gennemsnit Confidence: {avg_confidence:.2f}",
            f"- Gennemsnit Tid per Session: {total_time/len(sessions):.1f}s",
            "",
            "---",
            ""
        ])
        
        # Detailed Agent Reasoning Chain
        report_lines.extend([
            "## 🧠 Agent Reasoning Chain (Detaljeret)",
            "",
            "Dette afsnit viser agentens fuldstændige tankerække gennem alle multihop sessions:",
            ""
        ])
        
        for i, session in enumerate(sessions, 1):
            report_lines.extend([
                f"### 🔍 Reasoning Step {i}",
                f"**Session:** {session['id']}",
                ""
            ])
            
            # Extract key insights from session content
            content = session.get('content', '')
            
            # Extract complexity analysis
            complexity_match = re.search(r'## 🔍 Complexity Analysis\n\n(.*?)\n\n## ', content, re.DOTALL)
            if complexity_match:
                report_lines.extend([
                    "**Kompleksitets Analyse:**",
                    complexity_match.group(1).strip(),
                    ""
                ])
            
            # Extract query decomposition
            decomp_match = re.search(r'## 📝 Query Decomposition\n\n(.*?)\n\n## ', content, re.DOTALL)
            if decomp_match:
                report_lines.extend([
                    "**Query Decomposition:**",
                    decomp_match.group(1).strip(),
                    ""
                ])
            
            # Extract final synthesis
            synthesis_match = re.search(r'## 🎯 Final Synthesis\n\n(.*?)\n\n## ', content, re.DOTALL)
            if synthesis_match:
                report_lines.extend([
                    "**Final Synthesis:**",
                    synthesis_match.group(1).strip(),
                    ""
                ])
            
            report_lines.extend(["---", ""])
        
        # Legal Sources Consolidated
        report_lines.extend([
            "## 📚 Juridiske Kilder (Konsolideret)",
            ""
        ])
        
        sources = agent_data.get('sources', [])
        for i, source in enumerate(sources, 1):
            report_lines.extend([
                f"### Kilde {i}: {source.get('title', 'Unknown')}",
                f"**Relevance Score:** {source.get('relevance_score', 0.0):.2f}",
                f"**Legal Domain:** {source.get('legal_domain', 'N/A')}",
                f"**Question Addressed:** {source.get('question_addressed', 'N/A')}",
                "",
                "**Content:**",
                f"```",
                source.get('content', 'No content')[:500] + ("..." if len(source.get('content', '')) > 500 else ''),
                f"```",
                ""
            ])
        
        # Metadata
        report_lines.extend([
            "---",
            "",
            "## 🔧 Technical Metadata",
            "",
            f"**Input File:** {agent_data.get('metadata', {}).get('input_file', 'N/A')}",
            f"**Processing Time:** {agent_data.get('metadata', {}).get('processing_time', 0.0):.1f}s",
            f"**JAILA Version:** {agent_data.get('metadata', {}).get('jaila_version', 'N/A')}",
            f"**Timestamp:** {agent_data.get('metadata', {}).get('timestamp', 'N/A')}",
            "",
            "**Enhanced Features:**"
        ])
        
        for feature in agent_data.get('metadata', {}).get('enhanced_features', []):
            report_lines.append(f"- {feature}")
        
        report_lines.extend([
            "",
            "---",
            "*Generated by JAILA Agent Session Consolidator*"
        ])
        
        return "\\n".join(report_lines)
    
    def _save_consolidated_report(self, original_file: str, report_content: str) -> str:
        """Save the consolidated report"""
        
        # Generate output filename
        base_name = Path(original_file).stem
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = f"{base_name}_CONSOLIDATED_{timestamp}.md"
        
        # Ensure output directory exists
        output_dir = Path("AI-agent output")
        output_dir.mkdir(exist_ok=True)
        
        output_path = output_dir / output_file
        
        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(report_content)
            
            print(f"✅ Consolidated report saved: {output_path}")
            return str(output_path)
            
        except Exception as e:
            print(f"❌ Failed to save consolidated report: {e}")
            return ""

def main():
    """Main function"""
    import sys
    
    if len(sys.argv) != 2:
        print("Usage: python consolidate_agent_sessions.py <agent_output_file>")
        print("Example: python consolidate_agent_sessions.py 'AI-agent output/test jaila ai_agent_analysis_20250627_125120.json'")
        return
    
    agent_output_file = sys.argv[1]
    
    if not os.path.exists(agent_output_file):
        print(f"❌ File not found: {agent_output_file}")
        return
    
    print("🚀 JAILA Agent Session Consolidator")
    print("=" * 50)
    print(f"📄 Processing: {agent_output_file}")
    print()
    
    consolidator = AgentSessionConsolidator()
    consolidated_file = consolidator.consolidate_sessions(agent_output_file)
    
    if consolidated_file:
        print()
        print("🎉 Consolidation Complete!")
        print(f"📖 Læs den fuldstændige agent reasoning rapport i: {consolidated_file}")
    else:
        print()
        print("❌ Consolidation failed")

if __name__ == "__main__":
    main() 