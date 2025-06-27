#!/usr/bin/env python3

def fix_main_import():
    print("🔧 Fikser import fejl i main.py...")
    
    with open('main.py', 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    # Find the problematic line and fix it
    for i, line in enumerate(lines):
        if 'if should_use_ai_enhanced(query):' in line:
            print(f"✅ Fandt fejl på linje {i+1}")
            
            # Replace the problematic section with proper try/except
            lines[i-1] = '    # PHASE 2: AI-Enhanced Auto-Detection (FIRST PRIORITY)\n'
            lines[i] = '    try:\n'
            lines[i+1] = '        from perform_ai_enhanced import should_use_ai_enhanced, perform_ai_enhanced_query\n'
            lines.insert(i+2, '        if should_use_ai_enhanced(query):\n')
            lines[i+3] = '            print("🤖 AI-Enhanced patterns detekteret - bruger AI-Enhanced Graph Relations")\n'
            lines[i+4] = '            perform_ai_enhanced_query(query)\n'
            lines[i+5] = '            return\n'
            lines.insert(i+6, '    except Exception as ai_error:\n')
            lines.insert(i+7, '        print(f"⚠️ AI-Enhanced detection fejl: {ai_error} - fortsætter med standard routing")\n')
            lines.insert(i+8, '\n')
            
            print("✅ Fejl rettet")
            break
    else:
        print("❌ Kunne ikke finde fejlen")
        return False
    
    # Save the file
    with open('main.py', 'w', encoding='utf-8') as f:
        f.writelines(lines)
    
    print("✅ main.py opdateret med korrekt import")
    return True

if __name__ == "__main__":
    fix_main_import() 