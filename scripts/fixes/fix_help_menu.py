#!/usr/bin/env python3

def fix_help_menu():
    print("🔧 Tilføjer manglende /ai-enhanced kommando til hjælpemenu...")
    
    with open('main.py', 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    # Find the line with enhanced command
    for i, line in enumerate(lines):
        if '• /enhanced <query> - Enhanced Multi-hop RAG (Graph Integration)' in line:
            print(f"✅ Fandt enhanced command på linje {i+1}")
            
            # Insert AI-enhanced command after enhanced command
            insert_lines = [
                '        if ai_enhanced_available:\n',
                '            print("• /ai-enhanced <query> - AI-Enhanced Graph Relations (Cross-law)")\n'
            ]
            
            # Insert after the current line
            for j, new_line in enumerate(insert_lines):
                lines.insert(i + 1 + j, new_line)
            
            print("✅ Tilføjet AI-Enhanced kommando")
            break
    else:
        print("❌ Kunne ikke finde enhanced command linje")
        return False
    
    # Save the file
    with open('main.py', 'w', encoding='utf-8') as f:
        f.writelines(lines)
    
    print("✅ main.py opdateret med /ai-enhanced kommando")
    return True

if __name__ == "__main__":
    fix_help_menu() 