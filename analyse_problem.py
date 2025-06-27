#!/usr/bin/env python3
"""
PROBLEM ANALYSE: Identificerer hovedproblemerne i JAILA AI-Agent
"""

import json

def analyze_test_output():
    """Analyserer test output for at identificere problemer"""
    
    print("🔍 PROBLEM ANALYSE AF JAILA AI-AGENT")
    print("=" * 50)
    
    # Read test output
    with open('AI-agent output/test jaila ai_enhanced_phase_5a_enhanced_20250627_003532.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print("📋 TEST RESULTAT:")
    print(f"   Response: '{data['response']}'")
    print(f"   Confidence: {data['confidence']:.3f}")
    print(f"   Processing Time: {data['metadata']['processing_time']:.2f}s")
    print()
    
    print("🚨 KRITISKE PROBLEMER IDENTIFICERET:")
    print()
    
    # Problem 1: Phase 5A ikke aktiveret
    phase_5a_status = data['metadata']['phase_5a_enhanced']
    print(f"1. PHASE 5A ENHANCED: {phase_5a_status}")
    if not phase_5a_status:
        print("   ❌ PROBLEM: Phase 5A er ikke aktiveret selvom det skal være")
        print("   💡 ÅRSAG: OpenAI API key var None (nu fixed)")
        print()
    
    # Problem 2: Ingen subsumption results
    subsumption_count = data['metadata']['subsumption_results']
    print(f"2. SUBSUMPTION RESULTS: {subsumption_count}")
    if subsumption_count == 0:
        print("   ❌ PROBLEM: Ingen subsumption analyse udført")
        print("   💡 ÅRSAG: Phase 5A system ikke kørende")
        print()
    
    # Problem 3: Forkert respons
    response = data['response']
    print(f"3. LEGAL RESPONSE: '{response}'")
    if "Ingen juridisk regel kan anvendes" in response:
        print("   ❌ PROBLEM: Komplet forkert juridisk konklusion")
        print("   💡 ÅRSAG: Dette er en klar § 33A case som burde kunne løses")
        print()
    
    # Problem 4: Dårlige sources
    sources = data['sources']
    print(f"4. RESEARCH SOURCES: {len(sources)} sources found")
    has_33a = any('§ 33A' in str(source) or '§33A' in str(source) for source in sources)
    print(f"   § 33A sources found: {has_33a}")
    
    if not has_33a:
        print("   ❌ PROBLEM: Ingen § 33A data fundet i sources")
        print("   💡 ÅRSAG: Database søgning finder ikke relevante § 33A chunks")
        print()
    
    print("📊 SOURCE RELEVANCE SCORES:")
    for i, source in enumerate(sources):
        title = source['title']
        score = source['relevance_score']
        content_snippet = source['content'][:80] + "..." if len(source['content']) > 80 else source['content']
        print(f"   Source {i+1}: {title} - Score: {score}")
        print(f"      Content: {content_snippet}")
        print()
    
    print("🎯 FIKSESTRATEGI PRIORITERET:")
    print("1. ✅ FIXED: OpenAI API key problem (done)")
    print("2. 🔧 TODO: Check if § 33A data exists in database")
    print("3. 🔧 TODO: Fix Phase 5A activation logic")
    print("4. 🔧 TODO: Improve RAG search for § 33A queries")
    print("5. 🔧 TODO: Fix legal reasoning to recognize § 33A cases")

if __name__ == "__main__":
    analyze_test_output() 