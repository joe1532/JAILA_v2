#!/usr/bin/env python3
"""
Phase 5A Enhanced Subsumption - Final Validation Test
====================================================
Validerer at Phase 5A nu virker korrekt efter fact extraction fix
"""

import time
import os
import json
from datetime import datetime

def wait_for_processing():
    """Wait for AI-Agent Terminal to process the test file"""
    
    print("⏳ Venter på AI-Agent Terminal processing...")
    
    # Watch for output file
    output_dir = "AI-agent output"
    start_time = time.time()
    max_wait = 180  # 3 minutes
    
    while time.time() - start_time < max_wait:
        files = os.listdir(output_dir)
        fixed_files = [f for f in files if "phase_5a_fixed_test" in f and f.endswith('.json')]
        
        if fixed_files:
            # Get the newest file
            fixed_files.sort(key=lambda x: os.path.getmtime(os.path.join(output_dir, x)), reverse=True)
            return os.path.join(output_dir, fixed_files[0])
        
        time.sleep(2)
    
    return None

def analyze_phase_5a_results(result_file: str):
    """Analyze Phase 5A test results"""
    
    print(f"\n🔍 ANALYZING RESULTS: {result_file}")
    print("=" * 50)
    
    try:
        with open(result_file, 'r', encoding='utf-8') as f:
            result = json.load(f)
        
        # Check key indicators
        response = result.get('response', '')
        confidence = result.get('confidence', 0.0)
        research_steps = result.get('research_steps', [])
        metadata = result.get('metadata', {})
        
        print(f"📊 PHASE 5A VALIDATION RESULTS:")
        print(f"   Response length: {len(response)} characters")
        print(f"   Confidence: {confidence}")
        print(f"   Research steps: {len(research_steps)}")
        
        # Key validation checks
        validation_results = {}
        
        # 1. Check if response is improved
        if response != "Ingen juridisk regel kan anvendes på de foreliggende fakta.":
            validation_results['improved_response'] = True
            print("   ✅ Response is improved (not generic failure)")
        else:
            validation_results['improved_response'] = False
            print("   ❌ Still getting generic failure response")
        
        # 2. Check for Phase 5A indicators in metadata
        if metadata.get('phase_5a_enhanced', False):
            validation_results['phase_5a_detected'] = True
            print("   ✅ Phase 5A enhanced metadata detected")
        else:
            validation_results['phase_5a_detected'] = False
            print("   ⚠️ Phase 5A enhanced metadata not detected")
        
        # 3. Check research steps for facts
        non_empty_facts = False
        for step in research_steps:
            if isinstance(step, dict):
                facts = step.get('relevant_facts', [])
                if facts and any(fact.strip() for fact in facts):
                    non_empty_facts = True
                    break
        
        validation_results['facts_extracted'] = non_empty_facts
        if non_empty_facts:
            print("   ✅ Non-empty facts found in research steps")
        else:
            print("   ❌ Still getting empty facts")
        
        # 4. Check confidence level
        if confidence > 0.5:
            validation_results['good_confidence'] = True
            print(f"   ✅ Good confidence level: {confidence}")
        else:
            validation_results['good_confidence'] = False
            print(f"   ⚠️ Low confidence level: {confidence}")
        
        # 5. Check for subsumption keywords in response
        subsumption_keywords = ['§ 33A', 'udlandslempelse', 'betingelser', 'opfyldt', 'regel', 'fakta']
        found_keywords = [kw for kw in subsumption_keywords if kw in response]
        
        if found_keywords:
            validation_results['subsumption_content'] = True
            print(f"   ✅ Subsumption keywords found: {found_keywords}")
        else:
            validation_results['subsumption_content'] = False
            print("   ❌ No subsumption keywords in response")
        
        # Overall score
        score = sum(validation_results.values()) / len(validation_results)
        
        print(f"\n🏆 PHASE 5A VALIDATION SCORE: {score:.1%}")
        
        if score >= 0.8:
            print("🎉 PHASE 5A ENHANCED SUBSUMPTION IS WORKING CORRECTLY!")
            status = "WORKING"
        elif score >= 0.6:
            print("⚠️ Phase 5A partially working - needs refinement")
            status = "PARTIAL"
        else:
            print("❌ Phase 5A still not working correctly")
            status = "BROKEN"
        
        return {
            "status": status,
            "score": score,
            "validation_results": validation_results,
            "response_sample": response[:200] + "..." if len(response) > 200 else response
        }
        
    except Exception as e:
        print(f"❌ Error analyzing results: {e}")
        return {"status": "ERROR", "error": str(e)}

def main():
    """Main validation function"""
    
    print("🚀 PHASE 5A ENHANCED SUBSUMPTION - FINAL VALIDATION")
    print("=" * 55)
    
    print("📝 Test file created: phase_5a_fixed_test.txt")
    print("⏳ AI-Agent Terminal should be processing...")
    
    # Wait for processing
    result_file = wait_for_processing()
    
    if result_file:
        # Analyze results
        analysis = analyze_phase_5a_results(result_file)
        
        # Save analysis report
        report = {
            "timestamp": datetime.now().isoformat(),
            "test_file": "phase_5a_fixed_test.txt",
            "result_file": result_file,
            "analysis": analysis
        }
        
        with open("phase_5a_validation_report.json", 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        
        print(f"\n📄 Validation report saved: phase_5a_validation_report.json")
        
        return analysis["status"] == "WORKING"
        
    else:
        print("❌ No output file found - AI-Agent Terminal might not be running")
        return False

if __name__ == "__main__":
    main() 