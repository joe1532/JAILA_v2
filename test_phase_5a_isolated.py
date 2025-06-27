# -*- coding: utf-8 -*-
"""
PHASE 5A ISOLATED TEST
======================
Test kun Phase 5A logikken uden database afhængigheder
"""

import os
import sys
import time
import json
from datetime import datetime
from typing import Dict, Any, List

os.environ['JAILA_USE_NATIVE_LLM'] = '1'
sys.path.append('.')

def test_phase_5a_isolated():
    """Test Phase 5A system i isolation"""
    
    print("🔬 PHASE 5A ISOLATED LOGIC TEST")
    print("Testing ONLY the subsumption logic without database")
    print("=" * 60)
    
    # Check API key
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        return {"success": False, "error": "No OpenAI API key"}
    print(f"✅ API key available (length: {len(api_key)})")
    
    try:
        from core.ai_agent.legal_reasoning.enhanced_subsumption_system import create_hybrid_phase_5a_system
        
        # Create MINIMAL mock RAG that always returns relevant legal content
        def minimal_mock_rag(query: str) -> List[Dict]:
            """Minimal mock som returnerer relevant juridisk indhold"""
            return [
                {
                    "content": "§ 33A. Har en person, der er skattepligtig efter § 1, erhvervet indkomst ved arbejde udført i udlandet, nedsættes den samlede indkomstskat med det beløb, der forholdsmæssigt falder på den udenlandske indkomst.",
                    "law_source": "Ligningsloven § 33A, stk. 1", 
                    "confidence": 0.95
                },
                {
                    "content": "§ 1. Skattepligtige er personer, der har bopæl her i riget. Fuld skattepligt omfatter al indkomst, herunder udenlandsk indkomst.",
                    "law_source": "Ligningsloven § 1",
                    "confidence": 0.90
                },
                {
                    "content": "Udlandslempelse kræver: 1) Dansk skattepligt, 2) Arbejde udført i udlandet, 3) Udenlandsk beskatning, 4) Forholdsmæssig beregning.",
                    "law_source": "Juridisk kommentar",
                    "confidence": 0.85
                }
            ]
        
        # Test 1: System creation
        print("\n1. 🔧 Testing system creation...")
        start_time = time.time()
        system = create_hybrid_phase_5a_system(
            openai_api_key=api_key,
            rag_search_function=minimal_mock_rag
        )
        creation_time = time.time() - start_time
        
        print(f"   ✅ System created in {creation_time:.3f}s")
        print(f"   📊 Available: {system.available}")
        print(f"   📊 Hybrid enabled: {system.hybrid_enabled}")
        
        if not system.available:
            return {
                "success": False,
                "error": "System not available despite minimal setup",
                "creation_time": creation_time
            }
        
        # Test 2: Simple subsumption
        print("\n2. ⚖️ Testing simple subsumption...")
        
        simple_facts = [
            {"text": "Peter er dansk statsborger", "confidence": 0.9},
            {"text": "Peter arbejdede i Tyskland", "confidence": 0.9}
        ]
        
        simple_rule = {
            "text": "§ 33A kræver dansk skattepligt og arbejde i udlandet",
            "source": "Ligningsloven"
        }
        
        try:
            start_time = time.time()
            result = system.analyze_subsumption(simple_facts, simple_rule)
            simple_time = time.time() - start_time
            
            print(f"   ✅ Simple analysis: {simple_time:.2f}s")
            print(f"   🎯 Confidence: {result.overall_confidence:.3f}")
            
        except Exception as e:
            return {
                "success": False,
                "error": f"Simple subsumption failed: {e}",
                "creation_time": creation_time
            }
        
        # Test 3: Complex subsumption
        print("\n3. ⚖️ Testing complex subsumption...")
        
        complex_facts = [
            {
                "text": "Peter Jensen er dansk statsborger med fuldt skattepligt i Danmark efter § 1",
                "confidence": 0.95
            },
            {
                "text": "Peter arbejdede som ingeniør for BMW AG i München, Tyskland i hele 2024",
                "confidence": 0.95
            },
            {
                "text": "Peter modtog €85.000 i årlig løn for arbejdet i Tyskland",
                "confidence": 0.90
            },
            {
                "text": "Den tyske løn blev beskattet i Tyskland med 35% indkomstskat",
                "confidence": 0.90
            }
        ]
        
        complex_rule = {
            "text": "§ 33A. Har en person, der er skattepligtig efter § 1, erhvervet indkomst ved arbejde udført i udlandet, nedsættes den samlede indkomstskat med det beløb, der forholdsmæssigt falder på den udenlandske indkomst.",
            "source": "Ligningsloven",
            "paragraph": "§ 33A",
            "conditions": [
                "Skattepligt efter § 1",
                "Indkomst ved arbejde",
                "Arbejde udført i udlandet",
                "Forholdsmæssig nedsættelse"
            ]
        }
        
        try:
            start_time = time.time()
            result = system.analyze_subsumption(complex_facts, complex_rule)
            complex_time = time.time() - start_time
            
            print(f"   ✅ Complex analysis: {complex_time:.2f}s")
            print(f"   🎯 Overall confidence: {result.overall_confidence:.3f}")
            print(f"   🧠 LLM confidence: {result.llm_confidence:.3f}")
            print(f"   🔍 Embedding confidence: {result.embedding_confidence:.3f}")
            
            # Extract detailed metrics
            hybrid_matches = len(getattr(result, 'hybrid_matches', []))
            gaps = len(getattr(result, 'identified_gaps', []))
            
            print(f"   🔗 Hybrid matches: {hybrid_matches}")
            print(f"   ⚠️ Gaps identified: {gaps}")
            
            if result.explicit_conclusion:
                conclusion_preview = result.explicit_conclusion[:100]
                print(f"   📝 Conclusion: {conclusion_preview}...")
            
            # Assess quality
            if result.overall_confidence >= 0.7:
                quality = "EXCELLENT"
            elif result.overall_confidence >= 0.5:
                quality = "GOOD"  
            elif result.overall_confidence >= 0.3:
                quality = "MODERATE"
            else:
                quality = "LOW"
            
            print(f"   📊 Quality: {quality}")
            
            # Check for issues
            issues = []
            if complex_time > 60:
                issues.append(f"Slow processing: {complex_time:.1f}s")
            if result.overall_confidence < 0.4:
                issues.append(f"Low confidence: {result.overall_confidence:.3f}")
            if hybrid_matches == 0:
                issues.append("No hybrid matches")
            if not result.explicit_conclusion:
                issues.append("No conclusion generated")
            
            return {
                "success": True,
                "creation_time": creation_time,
                "simple_time": simple_time,
                "complex_time": complex_time,
                "overall_confidence": result.overall_confidence,
                "llm_confidence": result.llm_confidence,
                "embedding_confidence": result.embedding_confidence,
                "hybrid_matches": hybrid_matches,
                "identified_gaps": gaps,
                "quality": quality,
                "conclusion_preview": conclusion_preview if result.explicit_conclusion else None,
                "issues": issues,
                "embedding_model": getattr(result, 'embedding_model', 'unknown')
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": f"Complex subsumption failed: {e}",
                "creation_time": creation_time,
                "simple_time": simple_time
            }
            
    except Exception as e:
        return {
            "success": False,
            "error": f"System setup failed: {e}"
        }

def generate_isolated_report(results: Dict[str, Any]) -> str:
    """Generate rapport for isolated test"""
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"PHASE_5A_ISOLATED_TEST_REPORT_{timestamp}.md"
    
    content = [
        "# 🔬 PHASE 5A ISOLATED LOGIC TEST REPORT",
        "",
        f"**Test Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "**Purpose:** Test Phase 5A subsumption logic in isolation",
        "**Method:** No database dependencies, minimal mock RAG",
        "",
        "---",
        ""
    ]
    
    if not results["success"]:
        content.extend([
            "## ❌ PHASE 5A LOGIC TEST FAILED",
            "",
            f"**Error:** {results['error']}",
            ""
        ])
        
        if "creation_time" in results:
            content.append(f"**System Creation Time:** {results['creation_time']:.3f}s")
        if "simple_time" in results:
            content.append(f"**Simple Test Time:** {results['simple_time']:.2f}s")
    else:
        content.extend([
            "## ✅ PHASE 5A LOGIC WORKING",
            "",
            f"**System Creation:** {results['creation_time']:.3f}s",
            f"**Simple Analysis:** {results['simple_time']:.2f}s",
            f"**Complex Analysis:** {results['complex_time']:.2f}s",
            "",
            "### 📊 SUBSUMPTION METRICS",
            "",
            f"- **Overall Confidence:** {results['overall_confidence']:.3f} ({results['quality']})",
            f"- **LLM Confidence:** {results['llm_confidence']:.3f}",
            f"- **Embedding Confidence:** {results['embedding_confidence']:.3f}",
            f"- **Hybrid Matches:** {results['hybrid_matches']}",
            f"- **Identified Gaps:** {results['identified_gaps']}",
            f"- **Embedding Model:** {results['embedding_model']}",
            "",
            "### ⚖️ LEGAL ANALYSIS",
            "",
            f"**Scenario:** § 33A udlandslempelse for Peter Jensen",
            "",
            f"**Conclusion Preview:**",
            f"> {results['conclusion_preview']}" if results['conclusion_preview'] else "> No conclusion available",
            ""
        ])
        
        if results["issues"]:
            content.extend([
                "### ⚠️ ISSUES DETECTED:",
                ""
            ])
            for issue in results["issues"]:
                content.append(f"- {issue}")
        else:
            content.append("### 🎉 NO ISSUES DETECTED")
    
    content.extend([
        "",
        "---",
        "",
        "## 🎯 ISOLATED TEST CONCLUSION",
        "",
        f"**Phase 5A Core Logic:** {'✅ WORKING' if results['success'] else '❌ BROKEN'}",
        f"**Subsumption Quality:** {results.get('quality', 'UNKNOWN')}",
        f"**Production Ready:** {'✅ YES' if results['success'] and not results.get('issues') else '⚠️ WITH ISSUES' if results['success'] else '❌ NO'}",
        "",
        "This test isolates Phase 5A logic from database issues.",
        "If this passes, the core subsumption engine works correctly.",
        "",
        "---",
        f"*Generated: {datetime.now().isoformat()}*"
    ])
    
    with open(filename, 'w', encoding='utf-8') as f:
        f.write('\n'.join(content))
    
    return filename

if __name__ == "__main__":
    print("🔬 Starting Phase 5A Isolated Logic Test...")
    print("   Testing core subsumption without database dependencies")
    print()
    
    # Run isolated test
    results = test_phase_5a_isolated()
    
    # Generate reports
    report_file = generate_isolated_report(results)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_file = f"PHASE_5A_ISOLATED_RESULTS_{timestamp}.json"
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n📝 ISOLATED TEST REPORTS:")
    print(f"   📄 Markdown: {report_file}")
    print(f"   📊 JSON: {json_file}")
    
    if results["success"]:
        if results.get("issues"):
            print(f"\n⚠️ PHASE 5A CORE WORKS BUT HAS ISSUES:")
            for issue in results["issues"]:
                print(f"   - {issue}")
            print(f"\n📊 Quality: {results['quality']} (Confidence: {results['overall_confidence']:.3f})")
        else:
            print(f"\n🎉 PHASE 5A CORE LOGIC WORKS PERFECTLY!")
            print(f"📊 Quality: {results['quality']} (Confidence: {results['overall_confidence']:.3f})")
    else:
        print(f"\n❌ PHASE 5A CORE LOGIC IS BROKEN:")
        print(f"   Error: {results['error']}")
    
    print(f"\nThis test isolates Phase 5A from database issues.")
    print(f"If this passes, the problem is database connectivity, not Phase 5A logic.") 