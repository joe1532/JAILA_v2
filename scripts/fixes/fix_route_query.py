#!/usr/bin/env python3
"""
Fix main.py by adding AI-Enhanced auto-detection to route_query function
"""

print("Fixing main.py...")

# Read main.py
with open('main.py', 'r', encoding='utf-8', errors='ignore') as f:
    content = f.read()

# Add AI-Enhanced detection to route_query
old_line = '    # Use complexity analyzer if available'
new_lines = '''    # PHASE 2: AI-Enhanced Auto-Detection (FIRST PRIORITY)
    try:
        from perform_ai_enhanced import should_use_ai_enhanced, perform_ai_enhanced_query
        if should_use_ai_enhanced(query):
            print("🤖 AI-Enhanced patterns detekteret - bruger AI-Enhanced Graph Relations")
            perform_ai_enhanced_query(query)
            return
    except Exception as ai_error:
        print(f"⚠️ AI-Enhanced detection fejl: {ai_error} - fortsætter med standard routing")
    
    # Use complexity analyzer if available'''

updated_content = content.replace(old_line, new_lines)

if updated_content != content:
    with open('main.py', 'w', encoding='utf-8') as f:
        f.write(updated_content)
    print("✅ Successfully added AI-Enhanced auto-detection!")
else:
    print("⚠️ No changes made")

if __name__ == "__main__":
    success = fix_main_py()
    print(f"\n🎯 Status: {'SUCCESS' if success else 'NO CHANGES'}") 