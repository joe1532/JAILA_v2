#!/usr/bin/env python3
"""
Fix Agent Controller Research Preparation
========================================
Fix the mismatch between research format and Legal Reasoning Engine expectations
"""

def fix_process_query_research_preparation():
    """Fix the research preparation in process_query method"""
    
    print("🔧 FIXING AGENT CONTROLLER RESEARCH PREPARATION")
    print("=" * 60)
    
    # Read current process_query method
    with open('core/ai_agent/agents/agent_controller.py', 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Find the problematic section in process_query
    old_section = '''            # Execute research  
            research_result = self._execute_phase_3(research_questions, temp_result)
            
            # Execute legal reasoning
            if research_result and research_result.get('sources'):
                # Prepare for legal reasoning
                prepared_facts = self._prepare_facts_from_query(query, facts, entities)
                prepared_research = self._prepare_research_for_reasoning(research_result)'''
    
    new_section = '''            # Execute research  
            research_result = self._execute_phase_3(research_questions, temp_result)
            
            # Execute legal reasoning
            if research_result and research_result.get('sources'):
                # Prepare for legal reasoning
                prepared_facts = self._prepare_facts_from_query(query, facts, entities)
                prepared_research = self._prepare_research_from_sources(research_result.get('sources', []))'''
    
    if old_section in content:
        content = content.replace(old_section, new_section)
        print("✅ Updated process_query research preparation")
    else:
        print("❌ Could not find target section in process_query")
        return False
    
    # Add the new _prepare_research_from_sources method
    new_method = '''
    def _prepare_research_from_sources(self, sources: List[Dict]) -> List[Dict]:
        """Prepare research sources directly for legal reasoning engine"""
        prepared_results = []
        
        for i, source in enumerate(sources):
            content = source.get('content', '')
            if content.strip():  # Only add if there's actual content
                prepared_results.append({
                    'content': content,
                    'confidence': source.get('relevance_score', 0.5),
                    'law_source': source.get('title', 'Unknown'),
                    'paragraph': 'Unknown',  # Extract from content if possible
                    'source_type': 'direct_source',
                    'area': source.get('legal_domain', 'general'),
                    'question': source.get('question_addressed', ''),
                    'tool_used': 'mcp_enhanced' if source.get('mcp_enhanced') else 'standard'
                })
        
        self.logger.info(f"Prepared {len(prepared_results)} sources for legal reasoning")
        return prepared_results'''
    
    # Find a good place to insert the new method (after _prepare_facts_from_query)
    insert_point = 'def _determine_reasoning_mode_from_query(self, query: str):'
    
    if insert_point in content:
        content = content.replace(insert_point, new_method + '\n\n    ' + insert_point)
        print("✅ Added _prepare_research_from_sources method")
    else:
        print("❌ Could not find insertion point for new method")
        return False
    
    # Write the updated content
    with open('core/ai_agent/agents/agent_controller.py', 'w', encoding='utf-8') as f:
        f.write(content)
    
    print("✅ Agent Controller research preparation fixed!")
    return True

def test_research_preparation_fix():
    """Test the research preparation fix"""
    
    print("\n🧪 TESTING RESEARCH PREPARATION FIX:")
    
    try:
        from core.ai_agent.agents.agent_controller import AgentController
        
        # Initialize Agent Controller
        agent_controller = AgentController(verbose=True)
        
        # Test data - same format as our diagnosis showed
        test_sources = [
            {
                'title': 'Ligningsloven',
                'content': '§ 33 A. Har en person, der er skattepligtig efter kildeskattelovens § 1, under ophold uden for riget i mindst 6 måneder erhvervet lønindkomst ved personligt arbejde i tjenesteforhold, nedsættes den samlede indkomstskat.',
                'chunk_id': 'test-chunk-1',
                'relevance_score': 0.9,
                'legal_domain': 'international_tax',
                'question_addressed': 'Hvad er betingelserne for udlandslempelse efter § 33A?',
                'mcp_enhanced': True
            }
        ]
        
        # Test the new method
        if hasattr(agent_controller, '_prepare_research_from_sources'):
            prepared = agent_controller._prepare_research_from_sources(test_sources)
            print(f"   ✅ New method works: {len(prepared)} results prepared")
            
            if prepared:
                print(f"   Sample result: {prepared[0]}")
                
                # Test with Legal Reasoning Engine
                test_facts = [
                    {
                        "content": "Person A er fuldt skattepligtig til Danmark efter KSL § 1",
                        "confidence": 0.8,
                        "type": "juridisk_fakta",
                        "source": "query_extraction"
                    }
                ]
                
                from core.ai_agent.legal_reasoning.legal_reasoning_engine import ReasoningMode
                
                reasoning_result = agent_controller.legal_reasoning_engine.perform_legal_reasoning(
                    case_facts=test_facts,
                    research_results=prepared,
                    mode=ReasoningMode.COMPREHENSIVE
                )
                
                print(f"   Legal Reasoning Result:")
                print(f"      Primary conclusion: {reasoning_result.primary_conclusion}")
                print(f"      Confidence: {reasoning_result.confidence_score}")
                print(f"      Legal rules found: {len(reasoning_result.legal_rules)}")
                print(f"      Subsumption results: {len(reasoning_result.subsumption_results)}")
                
                return "§ 33" in reasoning_result.primary_conclusion and "GÆLDER" in reasoning_result.primary_conclusion
            else:
                print(f"   ❌ No results prepared")
                return False
        else:
            print(f"   ❌ New method not found")
            return False
            
    except Exception as e:
        print(f"   ❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Main fix function"""
    
    # Apply the fix
    fix_success = fix_process_query_research_preparation()
    
    if fix_success:
        # Test the fix
        test_success = test_research_preparation_fix()
        
        print(f"\n🎯 FIX RESULTS:")
        print(f"   Applied fix: {'✅' if fix_success else '❌'}")
        print(f"   Test passed: {'✅' if test_success else '❌'}")
        
        if fix_success and test_success:
            print(f"\n🎉 AGENT CONTROLLER RESEARCH PREPARATION FIXED!")
            print(f"   Phase 5A should now work correctly with proper legal reasoning")
        else:
            print(f"\n⚠️ Fix applied but needs verification")
    else:
        print(f"\n❌ Could not apply fix")

if __name__ == "__main__":
    main() 