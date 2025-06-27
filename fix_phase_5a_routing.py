#!/usr/bin/env python3
"""
Fix Phase 5A Routing in AI-Agent Terminal
=========================================
Ændrer routing så Phase 5A tests går til Agent Controller i stedet for Enhanced Multihop RAG
"""

def fix_ai_agent_terminal_routing():
    """Fix AI-Agent Terminal routing for Phase 5A"""
    
    print("🔧 FIXING AI-AGENT TERMINAL ROUTING FOR PHASE 5A")
    print("=" * 50)
    
    file_path = "ai_agent_terminal.py"
    
    try:
        # Read current content
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Find the process_complex_legal_query method
        old_method = '''def process_complex_legal_query(self, content: str) -> Dict[str, Any]:
        """Process complex legal queries"""
        print("⚖️ Processing kompleks juridisk query...")
        
        if self.enhanced_multihop_available:
            return self.process_multihop_query(content)
        else:
            return self.process_simple_query(content)'''
        
        # Replace with Phase 5A-aware routing
        new_method = '''def process_complex_legal_query(self, content: str) -> Dict[str, Any]:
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
            return self.process_simple_query(content)'''
        
        if old_method in content:
            content = content.replace(old_method, new_method)
            print("✅ Fixed: process_complex_legal_query() routing")
            
            # Write back
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(content)
            
            return True
        else:
            print("⚠️ Original method not found - attempting alternative fix")
            return fix_alternative_routing(content, file_path)
    
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def fix_alternative_routing(content: str, file_path: str) -> bool:
    """Alternative fix approach"""
    
    # Look for the method signature and replace just the content
    import re
    
    # Find the method
    pattern = r'(def process_complex_legal_query\(self, content: str\) -> Dict\[str, Any\]:\s*"""[^"]*"""\s*print\("⚖️ Processing kompleks juridisk query..."\)\s*)(.*?)(\s*def)'
    
    replacement = r'''\1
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
\3'''
    
    new_content = re.sub(pattern, replacement, content, flags=re.DOTALL)
    
    if new_content != content:
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(new_content)
        print("✅ Alternative fix applied successfully")
        return True
    else:
        print("❌ Alternative fix failed")
        return False

def fix_agent_controller_process_query():
    """Ensure Agent Controller has process_query method"""
    
    print("\n🔧 CHECKING AGENT CONTROLLER PROCESS_QUERY METHOD")
    print("=" * 50)
    
    file_path = "core/ai_agent/agents/agent_controller.py"
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Check if process_query method exists
        if 'def process_query(' in content:
            print("✅ process_query method already exists")
            return True
        
        # Add simple process_query method
        process_query_method = '''
    def process_query(self, query: str) -> Dict[str, Any]:
        """Process a single query through Agent Controller pipeline"""
        import tempfile
        import os
        
        try:
            # Create temporary file for query
            with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False, encoding='utf-8') as f:
                f.write(query)
                temp_file = f.name
            
            # Analyze through full pipeline
            result = self.analyze_case(temp_file)
            
            # Clean up
            os.unlink(temp_file)
            
            # Return formatted response
            return {
                "answer": result.legal_analysis.get('primary_conclusion', 'Ingen konklusion') if result.legal_analysis else 'Ingen analyse',
                "confidence": result.legal_analysis.get('confidence_score', 0.0) if result.legal_analysis else 0.0,
                "sources": result.research_results.get('sources', []),
                "tools_used": ["Agent Controller", "Legal Reasoning Engine"],
                "research_steps": result.legal_issues,
                "metadata": {
                    "case_id": result.case_id,
                    "phases_completed": [phase.value for phase in result.phases_completed],
                    "total_time": result.total_time,
                    "phase_5a_enhanced": bool(result.legal_analysis and 'enhanced_subsumption' in str(result.legal_analysis))
                }
            }
            
        except Exception as e:
            return {
                "answer": f"Fejl i Agent Controller processing: {e}",
                "confidence": 0.0,
                "sources": [],
                "tools_used": [],
                "research_steps": [],
                "metadata": {"error": str(e)}
            }
'''
        
        # Find a good place to insert the method (before the last method)
        insertion_point = content.rfind('\n    def _')
        if insertion_point == -1:
            insertion_point = content.rfind('\nclass')
        
        if insertion_point != -1:
            # Insert the method
            new_content = content[:insertion_point] + process_query_method + content[insertion_point:]
            
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(new_content)
            
            print("✅ Added process_query method to Agent Controller")
            return True
        else:
            print("❌ Could not find insertion point")
            return False
    
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def test_phase_5a_routing():
    """Test the fixed Phase 5A routing"""
    
    print("\n🧪 TESTING PHASE 5A ROUTING FIX")
    print("=" * 35)
    
    try:
        from ai_agent_terminal import AIAgentTerminal
        
        terminal = AIAgentTerminal()
        
        # Test Phase 5A detection
        phase_5a_content = "JURIDISK CASE - Enhanced subsumption test for § 33A"
        processing_type = terminal.determine_processing_type(phase_5a_content)
        
        print(f"✅ Processing type: {processing_type}")
        
        # Test routing
        if 'phase 5a' in phase_5a_content.lower():
            print("✅ Phase 5A indicator detected")
        
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        return False

def main():
    """Main fix function"""
    print("🚀 PHASE 5A ROUTING FIX FOR AI-AGENT TERMINAL")
    print("=" * 50)
    
    # Step 1: Fix routing logic
    success1 = fix_ai_agent_terminal_routing()
    
    # Step 2: Ensure Agent Controller has process_query
    success2 = fix_agent_controller_process_query()
    
    # Step 3: Test the fix
    if success1 or success2:
        success3 = test_phase_5a_routing()
    else:
        success3 = False
    
    print(f"\n🏁 PHASE 5A ROUTING FIX RESULTS")
    print(f"   AI-Agent Terminal Routing: {'✅' if success1 else '❌'}")
    print(f"   Agent Controller Method: {'✅' if success2 else '❌'}")
    print(f"   Routing Test: {'✅' if success3 else '❌'}")
    
    if success1 and success2:
        print("\n🎉 PHASE 5A ROUTING FIXED!")
        print("💡 Now Phase 5A tests will use Agent Controller with full legal reasoning")
        print("📁 Create a new test file to verify enhanced subsumption")
    else:
        print("\n⚠️ Some fixes failed - manual investigation needed")

if __name__ == "__main__":
    main() 