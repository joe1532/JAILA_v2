#!/usr/bin/env python3
"""Test the fixed regex pattern"""

import re

def test_regex_patterns():
    """Test different regex patterns to find the correct one"""
    
    test_texts = [
        "§ 33A stk. 1",
        "§ 33",
        "§ 33 A",        # Problem case!
        "§33A",
        "skattelempelse efter § 33 A fortabes"
    ]
    
    patterns = [
        ("Original (BROKEN)", r'§\s*(\d+(?:[A-Z]?))(?:\s*,?\s*stk\.\s*(\d+))?(?:\s*,?\s*nr\.\s*(\d+))?'),
        ("Fix attempt 1", r'§\s*(\d+(?:\s*[A-Z])*?)(?:\s*,?\s*stk\.\s*(\d+))?(?:\s*,?\s*nr\.\s*(\d+))?'),
        ("Fix attempt 2", r'§\s*(\d+\s*[A-Z]*)(?:\s*,?\s*stk\.\s*(\d+))?(?:\s*,?\s*nr\.\s*(\d+))?'),
        ("Fix attempt 3", r'§\s*(\d+(?:\s*[A-Z]+)?)(?:\s*,?\s*stk\.\s*(\d+))?(?:\s*,?\s*nr\.\s*(\d+))?')
    ]
    
    for pattern_name, pattern in patterns:
        print(f"\n📋 Testing {pattern_name}:")
        print(f"Pattern: {pattern}")
        
        for text in test_texts:
            matches = re.findall(pattern, text)
            if matches:
                paragraph = matches[0][0]  # First group
                print(f"  '{text}' → '{paragraph}'")
                
                # Check specific problem cases
                if "33 A" in text:
                    if "33 A" in paragraph or "33A" in paragraph:
                        print(f"    ✅ CORRECT: Found § 33 A content")
                    else:
                        print(f"    ❌ PROBLEM: Missing § 33 A, got '{paragraph}'")

if __name__ == "__main__":
    test_regex_patterns() 