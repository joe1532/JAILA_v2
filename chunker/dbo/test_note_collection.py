#!/usr/bin/env python3
"""
Test script for debugging DBO note collection
"""

import sys
import re
from pathlib import Path
from docx import Document

def test_note_patterns():
    """Test different note patterns to see which one works"""
    
    # Test patterns
    note_pattern_old = re.compile(r'^\((\d+)\)\s*(.+)', re.DOTALL)  # Old pattern
    note_pattern_new = re.compile(r'^\((\d+)\)\s*$')  # New pattern: just (X)
    
    # Sample text patterns from your example
    test_lines = [
        "(1)",  # Just the number - this should match new pattern
        "(1) Text immediately after",  # Text on same line - old pattern
        "Artikel 1 De af overenskomsten omfattede personer",  # Following line
        "Artiklen svarer til OECD-modeloverenskomstens art. 1.",  # More content
        "",  # Empty line
        "(2)",  # Next note
        "Artikel 2 Anvendelsesområde"
    ]
    
    print("🧪 Testing note patterns:")
    print("=" * 50)
    
    for i, line in enumerate(test_lines):
        print(f"Line {i}: '{line}'")
        
        old_match = note_pattern_old.match(line)
        new_match = note_pattern_new.match(line)
        
        if old_match:
            print(f"  ✅ OLD pattern matches: note_num='{old_match.group(1)}', text='{old_match.group(2) if len(old_match.groups()) > 1 else 'N/A'}'")
        else:
            print("  ❌ OLD pattern: no match")
            
        if new_match:
            print(f"  ✅ NEW pattern matches: note_num='{new_match.group(1)}'")
        else:
            print("  ❌ NEW pattern: no match")
        
        print()

def test_actual_dbo_file():
    """Test with actual DBO file to see note structure"""
    
    input_file = Path("input") / "Den nordiske dobbeltbeskatningsoverenskomst.docx"
    
    if not input_file.exists():
        print(f"❌ Input file not found: {input_file}")
        return
    
    print(f"📄 Reading DBO file: {input_file}")
    
    try:
        doc = Document(input_file)
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        
        print(f"Found {len(paragraphs)} paragraphs")
        
        # Find note patterns
        note_pattern = re.compile(r'^\((\d+)\)\s*$')
        note_found = False
        
        for i, para in enumerate(paragraphs):
            if note_pattern.match(para):
                note_found = True
                note_num = note_pattern.match(para).group(1)
                print(f"\n🎯 FOUND NOTE {note_num} at paragraph {i}:")
                print(f"   Note line: '{para}'")
                
                # Show next 5 paragraphs
                print("   Following content:")
                for j in range(1, 6):
                    if i + j < len(paragraphs):
                        content = paragraphs[i + j]
                        if content:
                            print(f"     {i+j}: '{content[:100]}{'...' if len(content) > 100 else ''}'")
                        if note_pattern.match(content):  # Stop at next note
                            break
                
                # Only show first 3 notes to avoid spam
                if int(note_num) >= 3:
                    break
        
        if not note_found:
            print("❌ No notes found with pattern ^\((\d+)\)\s*$")
            
            # Try to find any parentheses patterns
            print("\n🔍 Looking for any parentheses patterns:")
            paren_pattern = re.compile(r'\(\d+\)')
            
            for i, para in enumerate(paragraphs[:50]):  # Check first 50 paragraphs
                if paren_pattern.search(para):
                    print(f"   {i}: '{para[:100]}{'...' if len(para) > 100 else ''}'")
                    
    except Exception as e:
        print(f"❌ Error reading file: {e}")

if __name__ == "__main__":
    print("DBO NOTE COLLECTION DEBUG")
    print("=" * 50)
    
    test_note_patterns()
    
    print("\n" + "=" * 50)
    test_actual_dbo_file() 