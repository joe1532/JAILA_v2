# -*- coding: utf-8 -*-
"""
REAL PHASE 5A ISSUES TEST
=========================
Test Phase 5A med den RIGTIGE database og find RIGTIGE problemer
"""

import os
import sys
import time
import json
from datetime import datetime
from typing import Dict, Any, List

os.environ['JAILA_USE_NATIVE_LLM'] = '1'
sys.path.append('.')

def test_real_database_connectivity():
    """Test om vi overhovedet kan få adgang til databasen"""
    
    print("🔍 TESTING REAL DATABASE CONNECTIVITY")
    print("-" * 50)
    
    try:
        # Test basic imports first
        print("1. Testing imports...")
        from core.rag_system.enhanced_multihop_rag import EnhancedMultihopRAG
        print("   ✅ EnhancedMultihopRAG import OK")
        
        # Try to create RAG system
        print("2. Creating RAG system...")
        start_time = time.time()
        rag_system = EnhancedMultihopRAG()
        creation_time = time.time() - start_time
        print(f"   ✅ RAG system created in {creation_time:.2f}s")
        
        # Test simple search
        print("3. Testing database search...")
        test_queries = [
            "§ 33A",
            "udlandslempelse", 
            "ligningsloven",
            "skattepligt"
        ]
        
        search_results = {}
        for query in test_queries:
            try:
                start_time = time.time()
                results = rag_system.search(query, max_results=2)
                search_time = time.time() - start_time
                
                search_results[query] = {
                    "count": len(results),
                    "time": search_time,
                    "success": len(results) > 0
                }
                
                if len(results) > 0:
                    first_result = results[0]
                    content = first_result.get('text', first_result.get('content', ''))[:100]
                    print(f"   ✅ '{query}': {len(results)} results in {search_time:.2f}s")
                    print(f"      Sample: {content}...")
                else:
                    print(f"   ❌ '{query}': No results in {search_time:.2f}s")
                    
            except Exception as e:
                print(f"   ❌ '{query}': Search failed - {e}")
                search_results[query] = {
                    "count": 0,
                    "time": 0,
                    "success": False,
                    "error": str(e)
                }
        
        # Summary
        successful_searches = len([r for r in search_results.values() if r["success"]])
        total_searches = len(search_results)
        
        print(f"\n📊 Database connectivity: {successful_searches}/{total_searches} queries successful")
        
        if successful_searches == 0:
            print("❌ CRITICAL: Database completely inaccessible!")
            return False, search_results
        elif successful_searches < total_searches:
            print("⚠️ WARNING: Partial database access issues")
            return True, search_results
        else:
            print("✅ Database fully accessible")
            return True, search_results
            
    except Exception as e:
        print(f"❌ CRITICAL DATABASE ERROR: {e}")
        return False, {"error": str(e)}

def test_phase_5a_with_real_rag():
    """Test Phase 5A med den RIGTIGE RAG system"""
    
    print("\n🧪 TESTING PHASE 5A WITH REAL RAG")
    print("-" * 50)
    
    # First check database
    db_ok, db_results = test_real_database_connectivity()
    if not db_ok:
        return {
            "success": False,
            "error": "Database connectivity failed",
            "db_results": db_results
        }
    
    # Check API key
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        return {
            "success": False,
            "error": "No OpenAI API key"
        }
    
    try:
        from core.rag_system.enhanced_multihop_rag import EnhancedMultihopRAG
        from core.ai_agent.legal_reasoning.enhanced_subsumption_system import create_hybrid_phase_5a_system
        
        # Create REAL RAG system
        rag_system = EnhancedMultihopRAG()
        
        # Create REAL RAG function
        def real_rag_function(query: str) -> List[Dict]:
            """RIGTIG RAG function der faktisk søger i databasen"""
            try:
                print(f"      🔍 RAG search: '{query}'")
                start_time = time.time()
                results = rag_system.search(query, max_results=3)
                search_time = time.time() - start_time
                print(f"      📊 Found {len(results)} results in {search_time:.2f}s")
                
                formatted_results = []
                for result in results:
                    formatted_results.append({
                        'content': result.get('text', result.get('content', '')),
                        'law_source': result.get('source', result.get('law_source', 'Database')),
                        'confidence': result.get('confidence', 0.8)
                    })
                return formatted_results
            except Exception as e:
                print(f"      ❌ RAG search failed: {e}")
                return []
        
        # Test RAG function
        print("1. Testing real RAG function...")
        rag_test = real_rag_function("§ 33A udlandslempelse")
        if len(rag_test) == 0:
            return {
                "success": False,
                "error": "RAG function returns no results for § 33A"
            }
        print(f"   ✅ RAG function working: {len(rag_test)} results")
        
        # Create Phase 5A system with REAL RAG
        print("2. Creating Phase 5A with real RAG...")
        start_time = time.time()
        system = create_hybrid_phase_5a_system(
            openai_api_key=api_key,
            rag_search_function=real_rag_function
        )
        creation_time = time.time() - start_time
        
        print(f"   ✅ System created in {creation_time:.2f}s")
        print(f"   📊 Available: {system.available}")
        print(f"   📊 Hybrid enabled: {system.hybrid_enabled}")
        
        if not system.available:
            return {
                "success": False,
                "error": "Phase 5A system not available despite real components"
            }
        
        # Test with REAL legal scenario
        print("3. Testing real legal scenario...")
        
        # SIMPLE facts først
        simple_facts = [
            {
                "text": "Peter er dansk statsborger med fast bopæl i Danmark",
                "confidence": 0.9
            },
            {
                "text": "Peter arbejdede i Tyskland i 2024",
                "confidence": 0.9
            },
            {
                "text": "Peter modtog løn for arbejdet i Tyskland",
                "confidence": 0.9
            }
        ]
        
        simple_rule = {
            "text": "§ 33A. Har en person, der er skattepligtig efter § 1, erhvervet indkomst ved arbejde udført i udlandet, nedsættes den samlede indkomstskat",
            "source": "Ligningsloven"
        }
        
        print(f"   📊 Testing with {len(simple_facts)} simple facts...")
        
        try:
            start_time = time.time()
            result = system.analyze_subsumption(simple_facts, simple_rule)
            analysis_time = time.time() - start_time
            
            print(f"   ✅ Analysis completed in {analysis_time:.2f}s")
            print(f"   🎯 Overall confidence: {result.overall_confidence:.3f}")
            print(f"   🧠 LLM confidence: {result.llm_confidence:.3f}")
            print(f"   🔍 Embedding confidence: {result.embedding_confidence:.3f}")
            
            # Check for real issues
            issues = []
            
            if analysis_time > 60:
                issues.append(f"Analysis too slow: {analysis_time:.1f}s")
            
            if result.overall_confidence < 0.3:
                issues.append(f"Very low confidence: {result.overall_confidence:.3f}")
            
            if not hasattr(result, 'hybrid_matches') or len(result.hybrid_matches) == 0:
                issues.append("No hybrid matches found")
            
            if not result.explicit_conclusion or len(result.explicit_conclusion) < 50:
                issues.append("No meaningful conclusion generated")
            
            return {
                "success": len(issues) == 0,
                "analysis_time": analysis_time,
                "overall_confidence": result.overall_confidence,
                "llm_confidence": result.llm_confidence,
                "embedding_confidence": result.embedding_confidence,
                "hybrid_matches": len(getattr(result, 'hybrid_matches', [])),
                "conclusion_length": len(result.explicit_conclusion) if result.explicit_conclusion else 0,
                "issues": issues,
                "db_results": db_results
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": f"Analysis failed: {str(e)}",
                "db_results": db_results
            }
            
    except Exception as e:
        return {
            "success": False,
            "error": f"System setup failed: {str(e)}",
            "db_results": db_results
        }

def generate_honest_report(results: Dict[str, Any]) -> str:
    """Generate an HONEST report that shows real problems"""
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"PHASE_5A_REAL_ISSUES_REPORT_{timestamp}.md"
    
    content = [
        "# 🔍 PHASE 5A REAL ISSUES ANALYSIS REPORT",
        "",
        f"**Test Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "**Purpose:** Find REAL problems with Phase 5A system",
        "",
        "---",
        ""
    ]
    
    if not results["success"]:
        content.extend([
            "## ❌ CRITICAL ISSUES DETECTED",
            "",
            f"**Main Error:** {results['error']}",
            "",
            "### Database Status:"
        ])
        
        if "db_results" in results:
            db_results = results["db_results"]
            if isinstance(db_results, dict) and "error" in db_results:
                content.append(f"- ❌ Database Error: {db_results['error']}")
            else:
                for query, result in db_results.items():
                    status = "✅" if result.get("success", False) else "❌"
                    content.append(f"- {status} '{query}': {result.get('count', 0)} results in {result.get('time', 0):.2f}s")
        
        content.extend([
            "",
            "## 🚨 IMMEDIATE ACTIONS NEEDED:",
            "",
            "1. Fix database connectivity issues",
            "2. Verify API key configuration", 
            "3. Check system dependencies",
            "4. Test basic RAG functionality"
        ])
    else:
        # Success but check for issues
        content.extend([
            "## ✅ SYSTEM FUNCTIONAL BUT ISSUES DETECTED",
            "",
            f"**Analysis Time:** {results['analysis_time']:.1f}s",
            f"**Overall Confidence:** {results['overall_confidence']:.3f}",
            f"**LLM Confidence:** {results['llm_confidence']:.3f}",
            f"**Embedding Confidence:** {results['embedding_confidence']:.3f}",
            f"**Hybrid Matches:** {results['hybrid_matches']}",
            f"**Conclusion Length:** {results['conclusion_length']} characters",
            ""
        ])
        
        if results["issues"]:
            content.extend([
                "### ⚠️ ISSUES IDENTIFIED:",
                ""
            ])
            for i, issue in enumerate(results["issues"], 1):
                content.append(f"{i}. {issue}")
            content.append("")
        else:
            content.extend([
                "### 🎉 NO CRITICAL ISSUES FOUND",
                "",
                "System appears to be working correctly."
            ])
    
    content.extend([
        "",
        "---",
        "",
        "## 📊 HONEST ASSESSMENT",
        "",
        "This test connects to the REAL database and tests ACTUAL functionality,",
        "unlike previous tests that used mock data.",
        "",
        f"**Current Status:** {'BROKEN - NEEDS FIXING' if not results['success'] else 'WORKING WITH ISSUES' if results.get('issues') else 'WORKING CORRECTLY'}",
        "",
        "---",
        f"*Generated: {datetime.now().isoformat()}*"
    ])
    
    with open(filename, 'w', encoding='utf-8') as f:
        f.write('\n'.join(content))
    
    return filename

if __name__ == "__main__":
    print("🔍 REAL PHASE 5A ISSUES TEST")
    print("Testing against ACTUAL database to find REAL problems")
    print("=" * 60)
    
    # Run real test
    results = test_phase_5a_with_real_rag()
    
    # Generate honest report
    report_file = generate_honest_report(results)
    
    # Save detailed results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_file = f"PHASE_5A_REAL_ISSUES_RESULTS_{timestamp}.json"
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n📝 HONEST REPORTS GENERATED:")
    print(f"   📄 Markdown: {report_file}")
    print(f"   📊 JSON: {json_file}")
    
    if results["success"]:
        if results.get("issues"):
            print(f"\n⚠️ SYSTEM WORKS BUT HAS ISSUES:")
            for issue in results["issues"]:
                print(f"   - {issue}")
        else:
            print(f"\n✅ SYSTEM ACTUALLY WORKS CORRECTLY")
    else:
        print(f"\n❌ SYSTEM IS BROKEN:")
        print(f"   Error: {results['error']}")
    
    print(f"\nCheck reports for full details of REAL problems.") 