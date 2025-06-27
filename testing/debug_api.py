#!/usr/bin/env python3
"""
Debug API connectivity issues
"""

import os

# Check environment
print("🔍 API KEY DEBUG")
print("=" * 30)

openai_key = os.getenv("OPENAI_API_KEY")
anthropic_key = os.getenv("ANTHROPIC_API_KEY")

print(f"OpenAI API Key: {'✅ Found' if openai_key else '❌ Missing'}")
if openai_key:
    print(f"   Length: {len(openai_key)} chars")
    print(f"   Starts with: {openai_key[:10]}...")

print(f"Anthropic API Key: {'✅ Found' if anthropic_key else '❌ Missing'}")
if anthropic_key:
    print(f"   Length: {len(anthropic_key)} chars")
    print(f"   Starts with: {anthropic_key[:10]}...")

# Test LLM config
print("\n🧪 TESTING LLM CONFIG")

try:
    from core.llm import LLMConfig, LLMManager
    
    config = LLMConfig()
    print(f"✅ LLMConfig created")
    print(f"   Model: {config.model.value}")
    print(f"   Primary: {config.primary_model.value}")
    
    # Validate
    valid = config.validate()
    print(f"   Validation: {'✅' if valid else '❌'}")
    
    if valid:
        # Test manager
        manager = LLMManager(config=config, verbose=True)
        print("✅ LLMManager created")
        
        # Test connection
        connections = manager.test_connection()
        print(f"   Connections: {connections}")
        
    else:
        print("❌ Configuration invalid")
        
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()

print("\n🎯 RECOMMENDATION:")
if not openai_key and not anthropic_key:
    print("Set environment variable:")
    print("   set OPENAI_API_KEY=sk-your-key-here")
    print("   eller")
    print("   set ANTHROPIC_API_KEY=sk-ant-your-key-here")
elif openai_key:
    print("OpenAI key found - system should work")
elif anthropic_key:
    print("Anthropic key found - system should work") 