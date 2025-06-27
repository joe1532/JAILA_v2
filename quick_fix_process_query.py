#!/usr/bin/env python3
"""
Quick fix for Agent Controller process_query method
"""

def fix_process_query():
    file_path = "core/ai_agent/agents/agent_controller.py"
    
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Replace the problematic line
    old_line = "research_result = self._execute_phase_3(research_questions, None)"
    new_code = '''# Create temporary CaseAnalysisResult for research
            temp_result = CaseAnalysisResult(
                case_id="temp_query",
                document_path="query_text", 
                phases_completed=[],
                extracted_facts=facts,
                recognized_entities=entities,
                legal_issues=[],
                research_results={}
            )
            
            # Execute research  
            research_result = self._execute_phase_3(research_questions, temp_result)'''
    
    content = content.replace(old_line, new_code)
    
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(content)
    
    print("✅ Fixed process_query method")

if __name__ == "__main__":
    fix_process_query() 