# -*- coding: utf-8 -*-
"""
PHASE 5A FIXED REAL TEST
========================
Test Phase 5A med KORREKTE RAG metoder
"""

import os
import sys
import time
import json
from datetime import datetime
from typing import Dict, Any, List

os.environ['JAILA_USE_NATIVE_LLM'] = '1'
sys.path.append('.')

def test_database_connectivity_fixed():
    """Test database med KORREKTE metoder"""
    
    print("🔍 TESTING REAL DATABASE (FIXED METHODS)")
    print("-" * 50)
    
    try:
        from core.rag_system.enhanced_multihop_rag import EnhancedMultihopRAG
        
        # Create RAG system
        rag_system = EnhancedMultihopRAG()
        print("✅ RAG system created")
        
        # Test with CORRECT method: ask() not search()
        test_queries = ["§ 33A", "udlandslempelse", "ligningsloven"]
        
        results = {}
        for query in test_queries:
            try:
                print(f"   Testing: '{query}'")
                start_time = time.time()
                
                # Use ask() method instead of search()
                response = rag_system.ask(query)
                search_time = time.time() - start_time
                
                # Check response structure
                has_answer = hasattr(response, 'final_answer') and response.final_answer
                has_sources = hasattr(response, 'hop_results') and len(response.hop_results) > 0
                
                results[query] = {
                    "time": search_time,
                    "has_answer": has_answer,
                    "has_sources": has_sources,
                    "answer_length": len(response.final_answer) if has_answer else 0,
                    "hops": len(response.hop_results) if has_sources else 0,
                    "success": has_answer and has_sources
                }
                
                if has_answer:
                    answer_preview = response.final_answer[:100]
                    print(f"      ✅ Answer ({len(response.final_answer)} chars): {answer_preview}...")
                    print(f"      📊 Sources: {len(response.hop_results)} hops in {search_time:.2f}s")
                else:
                    print(f"      ❌ No answer in {search_time:.2f}s")
                    
            except Exception as e:
                print(f"      ❌ Failed: {e}")
                results[query] = {
                    "time": 0,
                    "success": False,
                    "error": str(e)
                }
        
        # Summary
        successful = len([r for r in results.values() if r.get("success", False)])
        total = len(results)
        
        print(f"\n📊 Database test: {successful}/{total} queries successful")
        
        return successful > 0, results
        
    except Exception as e:
        print(f"❌ Database setup failed: {e}")
        return False, {"setup_error": str(e)}

def test_phase_5a_with_fixed_rag():
    """Test Phase 5A med fixed RAG connectivity"""
    
    print("\n🧪 TESTING PHASE 5A WITH FIXED RAG")
    print("-" * 50)
    
    # Test database first
    db_ok, db_results = test_database_connectivity_fixed()
    if not db_ok:
        return {
            "success": False,
            "error": "Database not working",
            "db_results": db_results
        }
    
    # Check API key
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        return {"success": False, "error": "No API key"}
    
    try:
        from core.rag_system.enhanced_multihop_rag import EnhancedMultihopRAG
        from core.ai_agent.legal_reasoning.enhanced_subsumption_system import create_hybrid_phase_5a_system
        
        # Create REAL RAG system
        rag_system = EnhancedMultihopRAG()
        
        # Create FIXED RAG function using ask() method
        def fixed_rag_function(query: str) -> List[Dict]:
            """FIXED RAG function der bruger ask() metoden korrekt"""
            try:
                print(f"      🔍 RAG ask: '{query}'")
                start_time = time.time()
                
                # Use ask() method correctly
                response = rag_system.ask(query)
                search_time = time.time() - start_time
                
                # Extract sources from hop_results
                sources = []
                if hasattr(response, 'hop_results'):
                    for hop in response.hop_results:
                        if hasattr(hop, 'documents'):
                            for doc in hop.documents:
                                if isinstance(doc, dict):
                                    sources.append({
                                        'content': doc.get('content', doc.get('text', '')),
                                        'law_source': doc.get('metadata', {}).get('source', 'Database'),
                                        'confidence': doc.get('score', 0.8)
                                    })
                                else:
                                    # Handle non-dict documents
                                    content = getattr(doc, 'content', getattr(doc, 'text', str(doc)))
                                    sources.append({
                                        'content': content,
                                        'law_source': 'Database',
                                        'confidence': 0.8
                                    })
                
                print(f"      ✅ Found {len(sources)} sources in {search_time:.2f}s")
                return sources[:5]  # Limit to 5 sources
                
            except Exception as e:
                print(f"      ❌ RAG ask failed: {e}")
                return []
        
        # Test RAG function
        print("1. Testing fixed RAG function...")
        test_sources = fixed_rag_function("§ 33A udlandslempelse")
        if len(test_sources) == 0:
            return {
                "success": False,
                "error": "Fixed RAG function returns no sources"
            }
        print(f"   ✅ RAG function working: {len(test_sources)} sources")
        
        # Create Phase 5A with fixed RAG
        print("2. Creating Phase 5A with fixed RAG...")
        start_time = time.time()
        system = create_hybrid_phase_5a_system(
            openai_api_key=api_key,
            rag_search_function=fixed_rag_function
        )
        creation_time = time.time() - start_time
        
        print(f"   ✅ System created in {creation_time:.2f}s")
        print(f"   📊 Available: {system.available}")
        
        if not system.available:
            return {
                "success": False,
                "error": "Phase 5A system not available"
            }
        
        # Test with real scenario
        print("3. Testing real legal scenario...")
        
        facts = [
            {
                "text": "Peter Jensen er dansk statsborger og fuldt skattepligtig i Danmark efter § 1",
                "confidence": 0.9
            },
            {
                "text": "Peter arbejdede som ingeniør i Tyskland i hele 2024 for BMW AG",
                "confidence": 0.9
            },
            {
                "text": "Peter modtog €85.000 i årlig løn for arbejdet i Tyskland",
                "confidence": 0.9
            },
            {
                "text": "Den tyske løn blev beskattet i Tyskland med 35% indkomstskat",
                "confidence": 0.9
            }
        ]
        
        rule = {
            "text": "§ 33A. Har en person, der er skattepligtig efter § 1, erhvervet indkomst ved arbejde udført i udlandet, nedsættes den samlede indkomstskat med det beløb, der forholdsmæssigt falder på den udenlandske indkomst.",
            "source": "Ligningsloven"
        }
        
        print(f"   📊 Testing with {len(facts)} facts...")
        
        start_time = time.time()
        result = system.analyze_subsumption(facts, rule)
        analysis_time = time.time() - start_time
        
        print(f"   ✅ Analysis completed in {analysis_time:.2f}s")
        print(f"   🎯 Overall confidence: {result.overall_confidence:.3f}")
        print(f"   🧠 LLM confidence: {result.llm_confidence:.3f}")
        print(f"   🔍 Embedding confidence: {result.embedding_confidence:.3f}")
        
        # Check for issues
        issues = []
        
        if analysis_time > 120:
            issues.append(f"Analysis too slow: {analysis_time:.1f}s")
        
        if result.overall_confidence < 0.3:
            issues.append(f"Very low confidence: {result.overall_confidence:.3f}")
        
        if not result.explicit_conclusion or len(result.explicit_conclusion) < 50:
            issues.append("Weak conclusion")
        
        # Extract metrics
        hybrid_matches = len(getattr(result, 'hybrid_matches', []))
        gaps = len(getattr(result, 'identified_gaps', []))
        
        conclusion_preview = result.explicit_conclusion[:150] if result.explicit_conclusion else "No conclusion"
        
        return {
            "success": len(issues) == 0,
            "analysis_time": analysis_time,
            "overall_confidence": result.overall_confidence,
            "llm_confidence": result.llm_confidence,
            "embedding_confidence": result.embedding_confidence,
            "hybrid_matches": hybrid_matches,
            "identified_gaps": gaps,
            "conclusion_preview": conclusion_preview,
            "issues": issues,
            "db_results": db_results,
            "creation_time": creation_time
        }
        
    except Exception as e:
        return {
            "success": False,
            "error": f"Test failed: {str(e)}",
            "db_results": db_results
        }

def generate_fixed_report(results: Dict[str, Any]) -> str:
    """Generate report med real results"""
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"PHASE_5A_FIXED_REAL_REPORT_{timestamp}.md"
    
    content = [
        "# 🔧 PHASE 5A FIXED REAL TEST REPORT",
        "",
        f"**Test Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "**Purpose:** Test Phase 5A med KORREKTE RAG metoder",
        "",
        "---",
        ""
    ]
    
    if not results["success"]:
        content.extend([
            "## ❌ SYSTEM ISSUES DETECTED",
            "",
            f"**Main Error:** {results['error']}",
            ""
        ])
        
        if "db_results" in results:
            content.extend([
                "### Database Test Results:"
            ])
            for query, result in results["db_results"].items():
                if result.get("success", False):
                    content.append(f"- ✅ '{query}': {result.get('hops', 0)} hops, {result.get('answer_length', 0)} chars")
                else:
                    content.append(f"- ❌ '{query}': {result.get('error', 'Failed')}")
    else:
        content.extend([
            "## ✅ SYSTEM WORKING WITH REAL DATABASE",
            "",
            f"**System Creation Time:** {results['creation_time']:.2f}s",
            f"**Analysis Time:** {results['analysis_time']:.2f}s",
            f"**Overall Confidence:** {results['overall_confidence']:.3f}",
            f"**LLM Confidence:** {results['llm_confidence']:.3f}",
            f"**Embedding Confidence:** {results['embedding_confidence']:.3f}",
            f"**Hybrid Matches:** {results['hybrid_matches']}",
            f"**Identified Gaps:** {results['identified_gaps']}",
            "",
            "### Legal Conclusion:",
            f"> {results['conclusion_preview']}",
            ""
        ])
        
        if results["issues"]:
            content.extend([
                "### ⚠️ PERFORMANCE ISSUES:",
                ""
            ])
            for issue in results["issues"]:
                content.append(f"- {issue}")
        else:
            content.append("### 🎉 NO PERFORMANCE ISSUES DETECTED")
    
    content.extend([
        "",
        "---",
        "",
        "## 📊 HONEST ASSESSMENT",
        "",
        f"**Database Connectivity:** {'✅ WORKING' if results.get('db_results') else '❌ FAILED'}",
        f"**Phase 5A System:** {'✅ WORKING' if results['success'] else '❌ FAILED'}",
        f"**Real Legal Analysis:** {'✅ CONFIRMED' if results['success'] else '❌ NOT WORKING'}",
        "",
        f"**Overall Status:** {'🎉 PRODUCTION READY' if results['success'] and not results.get('issues') else '⚠️ NEEDS OPTIMIZATION' if results['success'] else '❌ BROKEN'}",
        "",
        "---",
        f"*Generated: {datetime.now().isoformat()}*"
    ])
    
    with open(filename, 'w', encoding='utf-8') as f:
        f.write('\n'.join(content))
    
    return filename

if __name__ == "__main__":
    print("🔧 PHASE 5A FIXED REAL TEST")
    print("Using CORRECT RAG methods (ask() not search())")
    print("=" * 60)
    
    # Run fixed test
    results = test_phase_5a_with_fixed_rag()
    
    # Generate reports
    report_file = generate_fixed_report(results)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_file = f"PHASE_5A_FIXED_RESULTS_{timestamp}.json"
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n📝 FIXED TEST REPORTS:")
    print(f"   📄 Markdown: {report_file}")
    print(f"   📊 JSON: {json_file}")
    
    if results["success"]:
        if results.get("issues"):
            print(f"\n⚠️ SYSTEM WORKS BUT HAS PERFORMANCE ISSUES:")
            for issue in results["issues"]:
                print(f"   - {issue}")
        else:
            print(f"\n🎉 SYSTEM WORKS CORRECTLY WITH REAL DATABASE!")
    else:
        print(f"\n❌ SYSTEM STILL HAS ISSUES:")
        print(f"   Error: {results['error']}")
    
    print(f"\nThis test uses the CORRECT RAG methods and real database.") 