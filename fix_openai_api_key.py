#!/usr/bin/env python3
"""
QUICK FIX: OpenAI API Key Problem i Agent Controller
Problem: Phase 5A system får openai_api_key=None hvilket forårsager fallback mode
"""

import os

def fix_openai_api_key():
    """Fix OpenAI API key problem i agent_controller.py"""
    
    print("🔧 FIXING OpenAI API Key Problem...")
    
    # Read agent_controller.py
    agent_controller_path = "core/ai_agent/agents/agent_controller.py"
    
    with open(agent_controller_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 1. Add os import if missing
    if 'import os' not in content:
        content = content.replace(
            'import logging\nimport time',
            'import logging\nimport os\nimport time'
        )
        print("   ✅ Added 'import os'")
    else:
        print("   ℹ️ 'import os' already present")
    
    # 2. Fix openai_api_key=None
    old_api_key_line = 'openai_api_key=None,  # Will be set later when needed'
    new_api_key_line = "openai_api_key=os.getenv('OPENAI_API_KEY'),  # Fixed to use actual API key"
    
    if old_api_key_line in content:
        content = content.replace(old_api_key_line, new_api_key_line)
        print("   ✅ Fixed openai_api_key=None -> os.getenv('OPENAI_API_KEY')")
    else:
        print("   ⚠️ openai_api_key=None pattern not found")
    
    # Write back
    with open(agent_controller_path, 'w', encoding='utf-8') as f:
        f.write(content)
    
    print(f"✅ FIXED: {agent_controller_path}")
    print("   Phase 5A will now use real OpenAI API key instead of fallback mode")

if __name__ == "__main__":
    fix_openai_api_key() 