#!/usr/bin/env python3
"""Add AI-Enhanced auto-detection to main.py"""

# Read main.py
with open('main.py', 'r', encoding='utf-8', errors='ignore') as f:
    lines = f.readlines()

# Find the insertion point (line 309: "    # Use complexity analyzer if available")
insert_index = None
for i, line in enumerate(lines):
    if "# Use complexity analyzer if available" in line and "route_query" in "".join(lines[max(0, i-10):i]):
        insert_index = i
        break

if insert_index:
    # AI-Enhanced detection code
    ai_detection = [
        "    # PHASE 2: AI-Enhanced Auto-Detection (FIRST PRIORITY)\n",
        "    try:\n",
        "        from perform_ai_enhanced import should_use_ai_enhanced, perform_ai_enhanced_query\n",
        "        if should_use_ai_enhanced(query):\n",
        "            print(\"🤖 AI-Enhanced patterns detekteret - bruger AI-Enhanced Graph Relations\")\n",
        "            perform_ai_enhanced_query(query)\n",
        "            return\n",
        "    except Exception as ai_error:\n",
        "        print(f\"⚠️ AI-Enhanced detection fejl: {ai_error} - fortsætter med standard routing\")\n",
        "    \n"
    ]
    
    # Insert the code
    for i, code_line in enumerate(ai_detection):
        lines.insert(insert_index + i, code_line)
    
    # Write back to main.py
    with open('main.py', 'w', encoding='utf-8') as f:
        f.writelines(lines)
    
    print("✅ AI-Enhanced auto-detection tilføjet til main.py!")
    print(f"📍 Indsat på linje {insert_index}")
else:
    print("❌ Kunne ikke finde insertion point") 