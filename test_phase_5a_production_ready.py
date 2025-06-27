# -*- coding: utf-8 -*-
"""
PHASE 5A PRODUCTION-READY TEST
==============================
Komplet test af Phase 5A Enhanced Subsumption på rigtig database
"""

import os
import sys
import time
import json
from datetime import datetime
from typing import Dict, Any, List

os.environ['JAILA_USE_NATIVE_LLM'] = '1'
sys.path.append('.')

def test_phase_5a_production_database():
    """Komplet test af Phase 5A med rigtig database og detaljeret rapport"""
    
    print("🏛️ PHASE 5A PRODUCTION-READY DATABASE TEST")
    print("=" * 60)
    
    test_results = {
        "test_metadata": {
            "test_date": datetime.now().isoformat(),
            "test_type": "Production Database Validation",
            "database_status": "unknown",
            "api_key_status": "unknown"
        },
        "system_tests": [],
        "legal_scenario_tests": [],
        "performance_metrics": {},
        "errors": [],
        "final_assessment": {}
    }
    
    # 1. Verificer system requirements
    print("1. 🔧 Checking system requirements...")
    
    # Check API key
    api_key = os.getenv('OPENAI_API_KEY')
    if api_key:
        print(f"   ✅ OpenAI API key found (length: {len(api_key)})")
        test_results["test_metadata"]["api_key_status"] = "available"
    else:
        print("   ❌ No OpenAI API key found!")
        test_results["test_metadata"]["api_key_status"] = "missing"
        test_results["errors"].append("Missing OpenAI API key")
        return test_results
    
    # Test database connectivity
    try:
        from core.rag_system.enhanced_multihop_rag import EnhancedMultihopRAG
        
        rag_system = EnhancedMultihopRAG()
        print("   ✅ RAG system initialized")
        
        # Test database with § 33A query
        test_query = "§ 33A udlandslempelse betingelser"
        start_time = time.time()
        search_results = rag_system.search(test_query, max_results=3)
        db_response_time = time.time() - start_time
        
        if search_results and len(search_results) > 0:
            print(f"   ✅ Database responsive: {len(search_results)} results in {db_response_time:.2f}s")
            test_results["test_metadata"]["database_status"] = "operational"
            test_results["performance_metrics"]["database_response_time"] = db_response_time
            
            # Show sample result
            first_result = search_results[0]
            content_preview = first_result.get('text', first_result.get('content', ''))[:100]
            print(f"   📄 Sample result: {content_preview}...")
            
        else:
            print("   ⚠️ Database returns no results")
            test_results["test_metadata"]["database_status"] = "empty_results"
            test_results["errors"].append("Database returns no results for § 33A query")
            
    except Exception as e:
        print(f"   ❌ Database connectivity failed: {e}")
        test_results["test_metadata"]["database_status"] = "failed"
        test_results["errors"].append(f"Database error: {str(e)}")
        return test_results
    
    # 2. Test Phase 5A system creation
    print("\n2. 🧪 Testing Phase 5A system creation...")
    
    try:
        from core.ai_agent.legal_reasoning.enhanced_subsumption_system import create_hybrid_phase_5a_system
        
        # Create real RAG function using actual database
        def create_database_rag_function():
            def rag_search_function(query: str) -> List[Dict]:
                try:
                    results = rag_system.search(query, max_results=5)
                    formatted_results = []
                    for result in results:
                        formatted_results.append({
                            'content': result.get('text', result.get('content', '')),
                            'law_source': result.get('source', result.get('law_source', 'Database')),
                            'confidence': result.get('confidence', 0.8)
                        })
                    return formatted_results
                except Exception as e:
                    print(f"   ⚠️ RAG function error: {e}")
                    return []
            return rag_search_function
        
        real_rag_function = create_database_rag_function()
        
        # Test RAG function
        rag_test_results = real_rag_function("§ 33A")
        print(f"   📊 RAG function test: {len(rag_test_results)} results")
        
        # Create hybrid system with real components
        start_time = time.time()
        hybrid_system = create_hybrid_phase_5a_system(
            openai_api_key=api_key,
            rag_search_function=real_rag_function
        )
        system_creation_time = time.time() - start_time
        
        print(f"   ✅ Hybrid system created in {system_creation_time:.2f}s")
        print(f"   🔧 Available: {hybrid_system.available}")
        print(f"   🔧 Hybrid enabled: {hybrid_system.hybrid_enabled}")
        
        test_results["performance_metrics"]["system_creation_time"] = system_creation_time
        test_results["system_tests"].append({
            "test": "Hybrid system creation",
            "success": hybrid_system.available,
            "creation_time": system_creation_time,
            "hybrid_enabled": hybrid_system.hybrid_enabled
        })
        
        if not hybrid_system.available:
            print("   ❌ System not available!")
            test_results["errors"].append("Hybrid system not available despite valid inputs")
            return test_results
            
    except Exception as e:
        print(f"   ❌ System creation failed: {e}")
        test_results["errors"].append(f"System creation error: {str(e)}")
        return test_results
    
    # 3. Test with comprehensive § 33A scenario
    print("\n3. ⚖️ Testing comprehensive § 33A legal scenario...")
    
    # Comprehensive facts for § 33A analysis
    comprehensive_facts = [
        {
            "text": "Peter Jensen, dansk statsborger med CPR-nummer 1503857634, er fuldt skattepligtig i Danmark efter ligningslovens § 1, da han har fast bopæl på Vesterbrogade 123, 1620 København V siden 2010",
            "source": "CPR-register og Folkeregister",
            "confidence": 0.98,
            "fact_type": "dansk_skattepligt",
            "legal_significance": "Opfylder § 33A betingelse 1: skattepligt efter § 1"
        },
        {
            "text": "Peter erhvervede lønindkomst på €85.000 årligt ved personligt arbejde som senior ingeniør for BMW AG i München, Tyskland i perioden 1. januar 2024 til 31. december 2024",
            "source": "Ansættelseskontrakt BMW AG og lønsedler",
            "confidence": 0.95,
            "fact_type": "arbejde_udlandet",
            "legal_significance": "Opfylder § 33A betingelse 2 og 3: indkomst ved arbejde udført i udlandet"
        },
        {
            "text": "Den udenlandske lønindkomst udgjorde Peters hovedindkomst og blev beskattet i Tyskland med 35% tysk indkomstskat svarende til €29.750",
            "source": "Tyske skatteattester og Finanzamt München",
            "confidence": 0.92,
            "fact_type": "udenlandsk_beskatning",
            "legal_significance": "Dokumenterer udenlandsk beskatning relevant for § 33A lempelse"
        },
        {
            "text": "Peters samlede indkomstskat i Danmark skal nedsættes forholdsmæssigt svarende til den udenlandske indkomsts andel af hans totalindkomst på 633.000 DKK",
            "source": "Skatteberegning SKAT",
            "confidence": 0.88,
            "fact_type": "lempelse_beregning",
            "legal_significance": "Opfylder § 33A betingelse 4: forholdsmæssig nedsættelse"
        },
        {
            "text": "Peter opretholdt sin danske skattepligt under hele perioden, da hans familie og hovedinteresser forblev i Danmark",
            "source": "Familieoplysninger og bopælsvurdering",
            "confidence": 0.90,
            "fact_type": "kontinuerlig_skattepligt",
            "legal_significance": "Bekræfter fortsat dansk skattepligt under udlandsarbejde"
        }
    ]
    
    # Detailed § 33A rule
    detailed_rule_33a = {
        "text": "§ 33A. Har en person, der er skattepligtig efter § 1, erhvervet indkomst ved arbejde udført i udlandet, nedsættes den samlede indkomstskat med det beløb, der forholdsmæssigt falder på den udenlandske indkomst.",
        "source": "Ligningsloven",
        "paragraph": "§ 33A",
        "stk": 1,
        "law_version": "2025",
        "full_reference": "Ligningsloven § 33A, stk. 1",
        "conditions": [
            "Person skal være skattepligtig efter § 1 (dansk skattepligt)",
            "Indkomst skal være erhvervet ved arbejde", 
            "Arbejdet skal være udført i udlandet",
            "Forholdsmæssig nedsættelse af samlet indkomstskat"
        ],
        "legal_context": "Udlandslempelse for arbejdsindkomst - central bestemmelse for dansk skattepligt ved udenlandsk arbejde"
    }
    
    try:
        print(f"   📊 Processing {len(comprehensive_facts)} comprehensive facts...")
        print(f"   🎯 Target: § 33A udlandslempelse analysis")
        
        start_time = time.time()
        result = hybrid_system.analyze_subsumption(comprehensive_facts, detailed_rule_33a)
        processing_time = time.time() - start_time
        
        print(f"   ✅ Analysis completed in {processing_time:.2f}s!")
        print(f"   🎯 Overall Confidence: {result.overall_confidence:.3f}")
        print(f"   🧠 LLM Confidence: {result.llm_confidence:.3f}")
        print(f"   🔍 Embedding Confidence: {result.embedding_confidence:.3f}")
        print(f"   🔗 Hybrid Matches: {len(result.hybrid_matches)}")
        print(f"   ⚠️ Identified Gaps: {len(result.identified_gaps)}")
        print(f"   📊 Model: {result.embedding_model}")
        
        # Extract conclusion
        conclusion_preview = result.explicit_conclusion[:200] if result.explicit_conclusion else "No conclusion"
        print(f"   📝 Legal Conclusion: {conclusion_preview}...")
        
        # Assess subsumption quality
        subsumption_quality = "EXCELLENT" if result.overall_confidence > 0.8 else "GOOD" if result.overall_confidence > 0.6 else "MODERATE"
        
        test_results["legal_scenario_tests"].append({
            "scenario": "Comprehensive § 33A Peter Jensen case",
            "facts_count": len(comprehensive_facts),
            "processing_time": processing_time,
            "overall_confidence": result.overall_confidence,
            "llm_confidence": result.llm_confidence,
            "embedding_confidence": result.embedding_confidence,
            "hybrid_matches": len(result.hybrid_matches),
            "identified_gaps": len(result.identified_gaps),
            "subsumption_quality": subsumption_quality,
            "conclusion_preview": conclusion_preview,
            "embedding_model": result.embedding_model,
            "success": True
        })
        
        test_results["performance_metrics"]["legal_analysis_time"] = processing_time
        
        # Test conclusion quality
        if result.overall_confidence > 0.7:
            print(f"   🎉 HIGH QUALITY SUBSUMPTION: {subsumption_quality}")
            legal_test_success = True
        else:
            print(f"   ⚠️ MODERATE SUBSUMPTION QUALITY: {subsumption_quality}")
            legal_test_success = False
            
    except Exception as e:
        print(f"   ❌ Legal scenario test failed: {e}")
        test_results["errors"].append(f"Legal scenario error: {str(e)}")
        test_results["legal_scenario_tests"].append({
            "scenario": "Comprehensive § 33A Peter Jensen case",
            "success": False,
            "error": str(e)
        })
        legal_test_success = False
    
    # 4. Final assessment
    print(f"\n" + "=" * 60)
    print("🎯 PRODUCTION READINESS ASSESSMENT")
    
    overall_success = (
        test_results["test_metadata"]["api_key_status"] == "available" and
        test_results["test_metadata"]["database_status"] == "operational" and
        len([t for t in test_results["system_tests"] if t["success"]]) > 0 and
        legal_test_success
    )
    
    if overall_success:
        assessment = "PRODUCTION READY ✅"
        recommendation = "Deploy to production with confidence"
    elif len(test_results["errors"]) == 0:
        assessment = "MOSTLY READY ⚠️"
        recommendation = "Minor issues to address before production"
    else:
        assessment = "NEEDS ATTENTION ❌"
        recommendation = "Address critical issues before deployment"
    
    test_results["final_assessment"] = {
        "overall_success": overall_success,
        "assessment": assessment,
        "recommendation": recommendation,
        "critical_errors": len([e for e in test_results["errors"] if "failed" in e.lower()]),
        "total_errors": len(test_results["errors"])
    }
    
    print(f"Overall Assessment: {assessment}")
    print(f"Recommendation: {recommendation}")
    print(f"Errors found: {len(test_results['errors'])}")
    
    return test_results

def write_comprehensive_report(test_results: Dict[str, Any]) -> str:
    """Generate comprehensive markdown report"""
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"PHASE_5A_PRODUCTION_TEST_REPORT_{timestamp}.md"
    
    # Calculate success metrics
    system_tests_passed = len([t for t in test_results["system_tests"] if t.get("success", False)])
    legal_tests_passed = len([t for t in test_results["legal_scenario_tests"] if t.get("success", False)])
    
    content = [
        "# 🏛️ PHASE 5A ENHANCED SUBSUMPTION - PRODUCTION TEST REPORT",
        "",
        f"**Test Date:** {test_results['test_metadata']['test_date']}",
        f"**Test Type:** {test_results['test_metadata']['test_type']}",
        f"**Final Assessment:** {test_results['final_assessment']['assessment']}",
        "",
        "---",
        "",
        "## 🎯 EXECUTIVE SUMMARY",
        "",
        f"**Overall Success:** {'✅ YES' if test_results['final_assessment']['overall_success'] else '❌ NO'}",
        f"**Recommendation:** {test_results['final_assessment']['recommendation']}",
        f"**Critical Errors:** {test_results['final_assessment']['critical_errors']}",
        f"**Total Errors:** {test_results['final_assessment']['total_errors']}",
        "",
        "## 📊 SYSTEM STATUS",
        "",
        f"- **API Key Status:** {test_results['test_metadata']['api_key_status']}",
        f"- **Database Status:** {test_results['test_metadata']['database_status']}",
        f"- **System Tests Passed:** {system_tests_passed}/{len(test_results['system_tests'])}",
        f"- **Legal Tests Passed:** {legal_tests_passed}/{len(test_results['legal_scenario_tests'])}",
        "",
        "## ⚖️ LEGAL ANALYSIS RESULTS",
        ""
    ]
    
    # Add legal test details
    for test in test_results["legal_scenario_tests"]:
        if test.get("success", False):
            content.extend([
                f"### ✅ {test['scenario']}",
                "",
                f"- **Overall Confidence:** {test['overall_confidence']:.3f}",
                f"- **LLM Confidence:** {test['llm_confidence']:.3f}", 
                f"- **Embedding Confidence:** {test['embedding_confidence']:.3f}",
                f"- **Processing Time:** {test['processing_time']:.2f}s",
                f"- **Hybrid Matches:** {test['hybrid_matches']}",
                f"- **Quality Assessment:** {test['subsumption_quality']}",
                f"- **Model Used:** {test['embedding_model']}",
                "",
                f"**Legal Conclusion Preview:**",
                f"> {test['conclusion_preview']}",
                ""
            ])
        else:
            content.extend([
                f"### ❌ {test['scenario']}",
                f"**Error:** {test.get('error', 'Unknown error')}",
                ""
            ])
    
    # Add performance metrics
    content.extend([
        "## 🚀 PERFORMANCE METRICS",
        "",
        f"- **Database Response Time:** {test_results['performance_metrics'].get('database_response_time', 'N/A')}s",
        f"- **System Creation Time:** {test_results['performance_metrics'].get('system_creation_time', 'N/A')}s", 
        f"- **Legal Analysis Time:** {test_results['performance_metrics'].get('legal_analysis_time', 'N/A')}s",
        ""
    ])
    
    # Add errors if any
    if test_results["errors"]:
        content.extend([
            "## ⚠️ ERRORS ENCOUNTERED",
            ""
        ])
        for i, error in enumerate(test_results["errors"], 1):
            content.append(f"{i}. {error}")
        content.append("")
    
    # Add conclusion
    content.extend([
        "## 🎯 CONCLUSION",
        "",
        f"Phase 5A Enhanced Subsumption has been tested against the production database.",
        f"The system shows {'excellent' if test_results['final_assessment']['overall_success'] else 'mixed'} results",
        f"for real juridical subsumption analysis.",
        "",
        f"**Next Steps:** {test_results['final_assessment']['recommendation']}",
        "",
        "---",
        f"*Generated: {datetime.now().isoformat()}*",
        f"*Test Framework: JAILA AI-Agent Phase 5A Production Validation*"
    ])
    
    # Write file
    with open(filename, 'w', encoding='utf-8') as f:
        f.write('\n'.join(content))
    
    return filename

def save_detailed_json_results(test_results: Dict[str, Any]) -> str:
    """Save detailed JSON results"""
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"PHASE_5A_PRODUCTION_TEST_RESULTS_{timestamp}.json"
    
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(test_results, f, indent=2, ensure_ascii=False)
    
    return filename

if __name__ == "__main__":
    print("Starting comprehensive Phase 5A production test...")
    
    # Run comprehensive test
    results = test_phase_5a_production_database()
    
    # Generate reports
    markdown_report = write_comprehensive_report(results)
    json_results = save_detailed_json_results(results)
    
    print(f"\n📝 Reports generated:")
    print(f"   📄 Markdown report: {markdown_report}")
    print(f"   📊 JSON results: {json_results}")
    
    if results["final_assessment"]["overall_success"]:
        print(f"\n🎉 PHASE 5A PRODUCTION TEST: SUCCESS!")
        print(f"   System is ready for production deployment")
        exit(0)
    else:
        print(f"\n⚠️ PHASE 5A PRODUCTION TEST: ISSUES DETECTED")
        print(f"   Review reports and address issues before deployment")
        exit(1) 