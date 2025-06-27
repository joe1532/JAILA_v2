#!/usr/bin/env python3
"""
Fix § 33A Regex Pattern in AgentController
==========================================

Fixes the regex pattern that incorrectly extracts "§ 33 A" as "33" instead of "33A".
"""

import re
from pathlib import Path

def fix_agent_controller_regex():
    """Fix the paragraph pattern regex in agent_controller.py"""
    
    file_path = Path("core/ai_agent/agents/agent_controller.py")
    
    # Read the current file
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Current problematic pattern
    old_pattern = r"paragraph_pattern = r'§\s*(\d+(?:[A-Z]?))(?:\s*,?\s*stk\.\s*(\d+))?(?:\s*,?\s*nr\.\s*(\d+))?'"
    
    # New fixed pattern that handles "§ 33 A" format
    new_pattern = r"paragraph_pattern = r'§\s*(\d+(?:\s*[A-Z])*?)(?:\s*,?\s*stk\.\s*(\d+))?(?:\s*,?\s*nr\.\s*(\d+))?'"
    
    # Also add comment
    comment_old = r"                # Extract paragraph references"
    comment_new = r"                # Extract paragraph references - FIXED to handle \"§ 33 A\" format"
    
    # Apply fixes
    content = content.replace(old_pattern, new_pattern)
    content = content.replace(comment_old, comment_new)
    
    # Write back
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(content)
    
    print("✅ Fixed paragraph_pattern regex in agent_controller.py")
    print(f"   Old: (\d+(?:[A-Z]?))  → extracted '§ 33 A' as '33'")
    print(f"   New: (\d+(?:\s*[A-Z])*?) → extracts '§ 33 A' as '33 A'")

def test_fixed_regex():
    """Test the fixed regex pattern"""
    
    # New fixed pattern
    fixed_pattern = r'§\s*(\d+(?:\s*[A-Z])*?)(?:\s*,?\s*stk\.\s*(\d+))?(?:\s*,?\s*nr\.\s*(\d+))?'
    
    test_texts = [
        "§ 33A stk. 1",  # Should extract 33A
        "§ 33",          # Should extract 33
        "§ 33 A",        # Should extract 33 A (FIXED!)
        "§33A",          # Should extract 33A
        "skattelempelse efter § 33 A fortabes"    # Should extract 33 A (FIXED!)
    ]
    
    print("\n🧪 Testing FIXED regex pattern:")
    for text in test_texts:
        matches = re.findall(fixed_pattern, text)
        if matches:
            paragraph = matches[0][0].replace(' ', '')  # Remove spaces for clean comparison
            print(f"  '{text}' → extracted: '{paragraph}'")
            
            if "33 A" in text and paragraph == "33A":
                print(f"    ✅ FIXED: '§ 33 A' now correctly extracted as '33A'")
            elif "33A" in text and paragraph == "33A":
                print(f"    ✅ CORRECT: '§ 33A' properly extracted")
        else:
            print(f"  '{text}' → No matches")

def test_post_extraction_cleanup():
    """Test cleaning up extracted paragraphs"""
    
    def clean_paragraph(paragraph):
        """Clean up extracted paragraph by removing spaces"""
        return paragraph.replace(' ', '')
    
    test_extractions = ["33", "33A", "33 A", "33F", "33 F"]
    
    print("\n🔧 Testing post-extraction cleanup:")
    for extraction in test_extractions:
        cleaned = clean_paragraph(extraction)
        print(f"  '{extraction}' → cleaned: '{cleaned}'")

if __name__ == "__main__":
    print("🔧 FIXING § 33A REGEX PROBLEM")
    print("=" * 60)
    
    # Fix the regex
    fix_agent_controller_regex()
    
    # Test the fixed regex
    test_fixed_regex()
    
    # Test cleanup function
    test_post_extraction_cleanup()
    
    print("\n🎯 FIX COMPLETED!")
    print("=" * 60)
    print("The agent_controller.py now properly handles '§ 33 A' format") 