#!/usr/bin/env python3
"""
Fix Phase 5A method call in Agent Controller
Replace _execute_phase_5a_enhancement with _execute_hybrid_phase_5a
"""

def fix_agent_controller():
    file_path = "core/ai_agent/agents/agent_controller.py"
    
    # Read the file
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    print("🔧 Fixing Phase 5A method call...")
    
    # Replace method call
    content = content.replace(
        'phase_5a_analysis = self._execute_phase_5a_enhancement(',
        'phase_5a_analysis = self._execute_hybrid_phase_5a('
    )
    
    # Update result parsing
    content = content.replace(
        "phase_5a_analysis.get('analyses')",
        "phase_5a_analysis.get('hybrid_results')"
    )
    
    content = content.replace(
        "phase_5a_analysis['analyses']",
        "phase_5a_analysis['hybrid_results']"
    )
    
    # Update success message
    content = content.replace(
        "analyses', []))} analyses",
        "hybrid_results', []))} analyses"
    )
    
    # Update print messages
    content = content.replace(
        "🎯 Performing Phase 5A Enhanced Subsumption Analysis...",
        "🎯 Performing Phase 5A Hybrid Semantic Subsumption Analysis..."
    )
    
    content = content.replace(
        "✅ Phase 5A enhancement completed:",
        "✅ Phase 5A hybrid analysis completed:"
    )
    
    # Update result key for best analysis
    content = content.replace(
        "best_analysis.get('conclusion', enhanced_answer)",
        "best_analysis.get('explicit_conclusion', enhanced_answer)"
    )
    
    # Write back to file
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(content)
    
    print("✅ Agent Controller Phase 5A method call fixed!")
    print("   → Now using _execute_hybrid_phase_5a()")
    print("   → Updated result parsing for hybrid_results")
    print("   → Updated print messages")

if __name__ == "__main__":
    fix_agent_controller() 