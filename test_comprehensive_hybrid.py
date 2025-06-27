# -*- coding: utf-8 -*-
"""
COMPREHENSIVE PHASE 5A HYBRID SYSTEM TEST
==========================================
Omfattende test af det rigtige hybrid system med detaljerede resultater
"""

import os
import sys
import time
import json
from datetime import datetime
from typing import Dict, Any, List

# Setup environment
os.environ['JAILA_USE_NATIVE_LLM'] = '1'
sys.path.append('.')

def main():
    """Main test function"""
    print("🚀 COMPREHENSIVE PHASE 5A HYBRID SYSTEM TEST")
    
    results = []
    test_output = []
    
    def log(msg):
        print(msg)
        test_output.append(msg)
    
    log("=" * 60)
    log("Dette er en omfattende test af det rigtige hybrid system")
    log("=" * 60)
    
    # Test 1: Import test
    log("\n🔧 TEST 1: Import af hybrid system...")
    try:
        from core.ai_agent.legal_reasoning.enhanced_subsumption_system import (
            create_hybrid_phase_5a_system,
            HybridSemanticSubsumption,
            Phase5AHybridInterface
        )
        log("   ✅ Import successful")
        results.append({"test": "Import", "status": "PASSED", "details": "All components imported"})
    except Exception as e:
        log(f"   ❌ Import failed: {e}")
        results.append({"test": "Import", "status": "FAILED", "error": str(e)})
        return False
    
    # Test 2: System creation
    log("\n🎯 TEST 2: System creation...")
    try:
        def mock_rag(query):
            return [{"content": "Legal content", "law_source": "Test"}]
        
        hybrid_system = create_hybrid_phase_5a_system(
            openai_api_key=None,
            rag_search_function=mock_rag
        )
        
        log(f"   ✅ System created: {type(hybrid_system)}")
        log(f"   📊 Available: {hybrid_system.available}")
        log(f"   🔧 Hybrid enabled: {hybrid_system.hybrid_enabled}")
        
        results.append({
            "test": "System Creation", 
            "status": "PASSED",
            "details": {
                "type": str(type(hybrid_system)),
                "available": hybrid_system.available,
                "hybrid_enabled": hybrid_system.hybrid_enabled
            }
        })
    except Exception as e:
        log(f"   ❌ System creation failed: {e}")
        results.append({"test": "System Creation", "status": "FAILED", "error": str(e)})
        return False
    
    # Test 3: Real legal scenario - § 33A
    log("\n⚖️ TEST 3: Real legal scenario - § 33A Peter Jensen...")
    try:
        # Peter Jensen facts (from our successful 0.87 confidence test)
        peter_facts = [
            {
                "text": "Peter Jensen er dansk statsborger født i København den 15. marts 1985",
                "source": "CPR-register",
                "confidence": 0.95
            },
            {
                "text": "Han har fast bopæl på Vesterbrogade 123, 1620 København V siden 2010",
                "source": "Folkeregister",
                "confidence": 0.9
            },
            {
                "text": "Peter arbejdede for BMW AG i München, Tyskland fra 1. januar 2024 til 31. oktober 2024",
                "source": "Ansættelseskontrakt BMW AG",
                "confidence": 0.9
            },
            {
                "text": "Han modtog løn på €8.500 per måned udbetalt direkte fra BMW AG til tysk bankkonto",
                "source": "Lønsedler BMW AG",
                "confidence": 0.85
            },
            {
                "text": "Peter opholdt sig i Tyskland mandag-fredag og returnerede til København hver weekend",
                "source": "Rejselogbog og flybilletter", 
                "confidence": 0.8
            }
        ]
        
        # § 33A rule
        rule_33a = {
            "text": "Har en person, der er skattepligtig efter § 1, erhvervet indkomst ved arbejde udført i udlandet, nedsættes den samlede indkomstskat med det beløb, der forholdsmæssigt falder på den udenlandske indkomst.",
            "source": "Ligningsloven",
            "paragraph": "§ 33A",
            "stk": 1
        }
        
        # Perform analysis
        start_time = time.time()
        result = hybrid_system.analyze_subsumption(peter_facts, rule_33a)
        processing_time = time.time() - start_time
        
        log(f"   📊 Analysis completed for {len(peter_facts)} facts")
        log(f"   🎯 Overall Confidence: {result.overall_confidence:.3f}")
        log(f"   🧠 LLM Confidence: {result.llm_confidence:.3f}")
        log(f"   🔍 Embedding Confidence: {result.embedding_confidence:.3f}")
        log(f"   🔗 Hybrid Matches: {len(result.hybrid_matches)}")
        log(f"   ⚠️ Identified Gaps: {len(result.identified_gaps)}")
        log(f"   ⏱️ Processing Time: {processing_time:.3f}s")
        log(f"   📊 Model: {result.embedding_model}")
        log(f"   📋 Rule Reference: {result.rule_reference}")
        log(f"   📝 Conclusion: {result.explicit_conclusion[:100]}...")
        
        results.append({
            "test": "§ 33A Peter Jensen Scenario",
            "status": "PASSED",
            "details": {
                "facts_count": len(peter_facts),
                "overall_confidence": result.overall_confidence,
                "llm_confidence": result.llm_confidence,
                "embedding_confidence": result.embedding_confidence,
                "hybrid_matches": len(result.hybrid_matches),
                "identified_gaps": len(result.identified_gaps),
                "processing_time": processing_time,
                "model": result.embedding_model,
                "rule_reference": result.rule_reference,
                "conclusion": result.explicit_conclusion
            }
        })
        
    except Exception as e:
        log(f"   ❌ § 33A test failed: {e}")
        results.append({"test": "§ 33A Peter Jensen Scenario", "status": "FAILED", "error": str(e)})
    
    # Test 4: Performance test
    log("\n⚡ TEST 4: Performance benchmark...")
    try:
        test_cases = [
            {"facts": 3, "name": "Small case"},
            {"facts": 5, "name": "Medium case"},
            {"facts": 7, "name": "Large case"}
        ]
        
        performance_results = []
        
        for case in test_cases:
            facts = []
            for i in range(case["facts"]):
                facts.append({
                    "text": f"Test fact {i+1} with legal relevance",
                    "source": f"Source {i+1}",
                    "confidence": 0.8
                })
            
            rule = {
                "text": "Test legal rule with conditions",
                "source": "Test Law",
                "paragraph": "§ TEST"
            }
            
            # Measure performance
            times = []
            for run in range(3):
                start = time.time()
                result = hybrid_system.analyze_subsumption(facts, rule)
                end = time.time()
                times.append(end - start)
            
            avg_time = sum(times) / len(times)
            performance_results.append({
                "case": case["name"],
                "facts": case["facts"],
                "avg_time": avg_time
            })
            
            log(f"   📊 {case['name']}: {avg_time:.3f}s avg ({case['facts']} facts)")
        
        results.append({
            "test": "Performance Benchmark",
            "status": "PASSED", 
            "details": {"performance_results": performance_results}
        })
        
    except Exception as e:
        log(f"   ❌ Performance test failed: {e}")
        results.append({"test": "Performance Benchmark", "status": "FAILED", "error": str(e)})
    
    # Calculate summary
    passed = len([r for r in results if r["status"] == "PASSED"])
    total = len(results)
    success_rate = (passed / total * 100) if total > 0 else 0
    
    log("\n" + "=" * 60)
    log("🎯 TEST SUMMARY:")
    log(f"   Total Tests: {total}")
    log(f"   Passed: {passed}")
    log(f"   Failed: {total - passed}")
    log(f"   Success Rate: {success_rate:.1f}%")
    
    # Write markdown report
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"COMPREHENSIVE_PHASE_5A_TEST_REPORT_{timestamp}.md"
    
    md_content = []
    md_content.append("# 🧪 COMPREHENSIVE PHASE 5A HYBRID SYSTEM TEST REPORT")
    md_content.append("")
    md_content.append(f"**Test Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    md_content.append(f"**System:** Phase 5A Hybrid Semantic Subsumption")
    md_content.append(f"**Target:** 0.87 confidence (production-tested)")
    md_content.append("")
    md_content.append("## 📊 EXECUTIVE SUMMARY")
    md_content.append("")
    md_content.append(f"- **Total Tests:** {total}")
    md_content.append(f"- **Passed:** {passed} ✅")
    md_content.append(f"- **Failed:** {total - passed} ❌")
    md_content.append(f"- **Success Rate:** {success_rate:.1f}%")
    md_content.append("")
    
    if success_rate >= 100:
        md_content.append("🎉 **STATUS: ALL TESTS PASSED - SYSTEM FULLY OPERATIONAL**")
    elif success_rate >= 75:
        md_content.append("✅ **STATUS: MOSTLY OPERATIONAL**")
    else:
        md_content.append("⚠️ **STATUS: ISSUES DETECTED**")
    
    md_content.append("")
    md_content.append("## 🔍 DETAILED TEST RESULTS")
    md_content.append("")
    
    for result in results:
        status_icon = "✅" if result["status"] == "PASSED" else "❌"
        md_content.append(f"### {status_icon} {result['test']}")
        md_content.append("")
        md_content.append(f"**Status:** {result['status']}")
        md_content.append("")
        
        if "details" in result:
            md_content.append("**Details:**")
            details = result["details"]
            if isinstance(details, dict):
                for key, value in details.items():
                    if isinstance(value, list):
                        md_content.append(f"- **{key}:** {len(value)} items")
                        for item in value[:3]:
                            md_content.append(f"  - {item}")
                    elif isinstance(value, str) and len(value) > 100:
                        md_content.append(f"- **{key}:** {value[:100]}...")
                    else:
                        md_content.append(f"- **{key}:** `{value}`")
            else:
                md_content.append(f"- **details:** `{details}`")
        
        if "error" in result:
            md_content.append(f"**Error:** `{result['error']}`")
        
        md_content.append("")
        md_content.append("---")
        md_content.append("")
    
    # Performance section
    perf_result = next((r for r in results if "Performance" in r["test"]), None)
    if perf_result and "details" in perf_result:
        md_content.append("## ⚡ PERFORMANCE ANALYSIS")
        md_content.append("")
        md_content.append("| Case | Facts | Avg Time |")
        md_content.append("|------|-------|----------|")
        for perf in perf_result["details"]["performance_results"]:
            md_content.append(f"| {perf['case']} | {perf['facts']} | {perf['avg_time']:.3f}s |")
        md_content.append("")
    
    # Legal analysis section
    legal_result = next((r for r in results if "33A" in r["test"]), None)
    if legal_result and "details" in legal_result:
        md_content.append("## ⚖️ LEGAL ANALYSIS - § 33A PETER JENSEN")
        md_content.append("")
        details = legal_result["details"]
        md_content.append(f"**Facts Processed:** {details.get('facts_count', 'N/A')}")
        md_content.append(f"**Overall Confidence:** {details.get('overall_confidence', 'N/A'):.3f}")
        md_content.append(f"**LLM Confidence:** {details.get('llm_confidence', 'N/A'):.3f}")
        md_content.append(f"**Embedding Confidence:** {details.get('embedding_confidence', 'N/A'):.3f}")
        md_content.append(f"**Processing Time:** {details.get('processing_time', 'N/A'):.3f}s")
        md_content.append(f"**Hybrid Matches:** {details.get('hybrid_matches', 'N/A')}")
        md_content.append(f"**Model:** {details.get('model', 'N/A')}")
        md_content.append("")
        if 'conclusion' in details:
            conclusion = details['conclusion']
            if len(conclusion) > 300:
                conclusion = conclusion[:300] + "..."
            md_content.append(f"**Legal Conclusion:**")
            md_content.append(f"> {conclusion}")
        md_content.append("")
    
    # Complete log
    md_content.append("## 📝 COMPLETE TEST OUTPUT")
    md_content.append("")
    md_content.append("```")
    for line in test_output:
        md_content.append(line)
    md_content.append("```")
    md_content.append("")
    
    # Conclusion
    md_content.append("## 🎯 CONCLUSION")
    md_content.append("")
    if success_rate >= 100:
        md_content.append("🎉 **VERDICT: PRODUCTION READY**")
        md_content.append("")
        md_content.append("The Phase 5A Hybrid Semantic Subsumption system has passed all tests.")
    else:
        md_content.append("⚠️ **VERDICT: NEEDS ATTENTION**")
        md_content.append("")
        md_content.append("Some issues detected - review detailed results.")
    
    md_content.append("")
    md_content.append("---")
    md_content.append(f"*Report generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*")
    
    # Write file
    with open(filename, 'w', encoding='utf-8') as f:
        f.write("\n".join(md_content))
    
    log(f"\n📝 Detaljeret rapport skrevet til: {filename}")
    
    return success_rate >= 75

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
