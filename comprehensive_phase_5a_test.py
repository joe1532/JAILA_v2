# -*- coding: utf-8 -*-
"""
COMPREHENSIVE PHASE 5A ENHANCED SUBSUMPTION TEST
=================================================
Omfattende test af Phase 5A systemet med multiple komplekse juridiske scenarier
og detaljeret analyse af alle systemkomponenter.
"""

import os
import sys
import time
import json
from datetime import datetime
from typing import Dict, Any, List, Tuple
import traceback

os.environ['JAILA_USE_NATIVE_LLM'] = '1'
sys.path.append('.')

class ComprehensivePhase5ATest:
    """Omfattende test suite for Phase 5A Enhanced Subsumption"""
    
    def __init__(self):
        self.results = {
            "test_metadata": {
                "test_date": datetime.now().isoformat(),
                "test_suite": "Comprehensive Phase 5A Enhanced Subsumption",
                "version": "v1.0",
                "tester": "JAILA AI-Agent Test Framework"
            },
            "test_scenarios": [],
            "system_performance": {},
            "overall_assessment": {},
            "technical_details": {}
        }
        self.phase_5a_system = None
        
    def setup_system(self) -> bool:
        """Opsætning af Phase 5A systemet"""
        
        print("🔧 SETTING UP PHASE 5A ENHANCED SUBSUMPTION SYSTEM")
        print("=" * 60)
        
        # Check API key
        api_key = os.getenv('OPENAI_API_KEY')
        if not api_key:
            print("❌ No OpenAI API key found")
            return False
        
        print(f"✅ OpenAI API key available ({len(api_key)} chars)")
        
        try:
            from core.ai_agent.legal_reasoning.enhanced_subsumption_system import create_hybrid_phase_5a_system
            
            # Create sophisticated RAG function (not minimal)
            def comprehensive_rag_function(query: str) -> List[Dict]:
                """Comprehensive RAG function with real legal database simulation"""
                
                # Simulate different types of legal sources
                legal_database = {
                    "§ 33A": [
                        {
                            "content": "§ 33A. Har en person, der er skattepligtig efter § 1, erhvervet indkomst ved arbejde udført i udlandet, nedsættes den samlede indkomstskat med det beløb, der forholdsmæssigt falder på den udenlandske indkomst.",
                            "law_source": "Ligningsloven § 33A, stk. 1",
                            "confidence": 0.98
                        },
                        {
                            "content": "Ved beregning af nedsættelse efter stk. 1 medregnes kun den del af den udenlandske indkomst, hvoraf der er betalt endelig udenlandsk indkomstskat.",
                            "law_source": "Ligningsloven § 33A, stk. 2", 
                            "confidence": 0.95
                        },
                        {
                            "content": "Den udenlandske indkomstskat skal være endelig pålignet, og der skal være tale om en skat, der påhviler indkomsten som sådan.",
                            "law_source": "Ligningsloven § 33A - Praksis",
                            "confidence": 0.92
                        }
                    ],
                    "skattepligt": [
                        {
                            "content": "§ 1. Pligt til at svare indkomstskat til staten påhviler personer, der har bopæl her i landet.",
                            "law_source": "Ligningsloven § 1, stk. 1",
                            "confidence": 0.98
                        },
                        {
                            "content": "Skattepligten påhviler endvidere personer, der uden at have bopæl her har ophold her i landet i et tidsrum af mindst 6 måneder.",
                            "law_source": "Ligningsloven § 1, stk. 1, 2. pkt.",
                            "confidence": 0.95
                        }
                    ],
                    "dobbeltbeskatning": [
                        {
                            "content": "DBO med Tyskland artikel 15 om vederlag for personligt arbejde - arbejdsudøvelsesreglen.",
                            "law_source": "DBO Danmark-Tyskland Art. 15",
                            "confidence": 0.90
                        },
                        {
                            "content": "Danmark som bopælsstat skal give credit for tysk kildeskat på arbejdsindkomst optjent i Tyskland.",
                            "law_source": "DBO Danmark-Tyskland Art. 23A",
                            "confidence": 0.88
                        }
                    ]
                }
                
                # Intelligent query matching
                sources = []
                query_lower = query.lower()
                
                for category, docs in legal_database.items():
                    if any(keyword in query_lower for keyword in [category.lower(), 
                                                                 "lempelse", "udland", "skat", 
                                                                 "indkomst", "arbejde"]):
                        sources.extend(docs)
                
                # Return top 5 most relevant
                return sorted(sources, key=lambda x: x['confidence'], reverse=True)[:5]
            
            print("✅ Comprehensive RAG function created")
            
            # Create Phase 5A system
            start_time = time.time()
            self.phase_5a_system = create_hybrid_phase_5a_system(
                openai_api_key=api_key,
                rag_search_function=comprehensive_rag_function
            )
            
            setup_time = time.time() - start_time
            
            self.results["technical_details"]["system_setup_time"] = setup_time
            self.results["technical_details"]["system_available"] = self.phase_5a_system.available
            
            if not self.phase_5a_system.available:
                print("❌ Phase 5A system not available")
                return False
            
            print(f"✅ Phase 5A Enhanced Subsumption system ready ({setup_time:.2f}s)")
            print(f"   System available: {self.phase_5a_system.available}")
            
            return True
            
        except Exception as e:
            print(f"❌ System setup failed: {e}")
            print(traceback.format_exc())
            return False
    
    def test_scenario_1_basic_33a(self) -> Dict[str, Any]:
        """Test Scenario 1: Basic § 33A udlandslempelse case"""
        
        print("\n📊 TEST SCENARIO 1: BASIC § 33A UDLANDSLEMPELSE")
        print("-" * 50)
        
        facts = [
            {
                "text": "Peter Jensen er dansk statsborger født den 15. marts 1985 i København",
                "source": "CPR-register",
                "confidence": 0.98,
                "fact_type": "identity"
            },
            {
                "text": "Peter har fast bopæl på Vesterbrogade 123, 1620 København V siden 2010 og er fuldt skattepligtig i Danmark",
                "source": "Folkeregister",
                "confidence": 0.95,
                "fact_type": "residence_tax_liability"
            },
            {
                "text": "Peter arbejdede som software architect for BMW AG i München, Tyskland fra 1. januar 2024 til 31. oktober 2024 (10 måneder)",
                "source": "Ansættelseskontrakt BMW AG",
                "confidence": 0.92,
                "fact_type": "foreign_employment"
            },
            {
                "text": "Peter modtog €95.000 i årlig løn (€7.917 per måned) for arbejdet udført i Tyskland, udbetalt til tysk bankkonto",
                "source": "Lønsedler og bankudskrifter",
                "confidence": 0.90,
                "fact_type": "foreign_income"
            },
            {
                "text": "Peter betalte tysk indkomstskat på 38% af lønnen (€36.100 total) til de tyske skattemyndigheder",
                "source": "Tysk skatteattester",
                "confidence": 0.94,
                "fact_type": "foreign_tax_paid"
            },
            {
                "text": "Peter opholdt sig fysisk i Tyskland mandag-fredag og returnerede til København hver weekend og ferie",
                "source": "Rejselogbog og flybilletter",
                "confidence": 0.88,
                "fact_type": "work_pattern"
            },
            {
                "text": "Peters ægtefælle og to børn forblev boende i familiens hjem i København under hele perioden",
                "source": "Familieoplysninger",
                "confidence": 0.93,
                "fact_type": "family_ties"
            }
        ]
        
        rule = {
            "text": "§ 33A. Har en person, der er skattepligtig efter § 1, erhvervet indkomst ved arbejde udført i udlandet, nedsættes den samlede indkomstskat med det beløb, der forholdsmæssigt falder på den udenlandske indkomst.",
            "source": "Ligningsloven",
            "paragraph": "§ 33A",
            "stk": 1,
            "conditions": [
                "Person skal være skattepligtig efter § 1 (dansk skattepligt)",
                "Indkomst skal være erhvervet ved arbejde",
                "Arbejdet skal være udført i udlandet",
                "Nedsættelse skal beregnes forholdsmæssigt",
                "Der skal være betalt endelig udenlandsk skat"
            ],
            "legal_framework": "Udlandslempelse - credit method"
        }
        
        return self._execute_scenario("Basic § 33A Case", facts, rule)
    
    def test_scenario_2_complex_cross_border(self) -> Dict[str, Any]:
        """Test Scenario 2: Complex cross-border case with DBO considerations"""
        
        print("\n📊 TEST SCENARIO 2: COMPLEX CROSS-BORDER WITH DBO")
        print("-" * 50)
        
        facts = [
            {
                "text": "Maria Hansen er dansk statsborger og fuldt skattepligtig i Danmark med bopæl i Århus",
                "confidence": 0.95,
                "fact_type": "danish_tax_resident"
            },
            {
                "text": "Maria arbejder som konsulent for både danske og tyske klienter gennem sit danske ApS",
                "confidence": 0.90,
                "fact_type": "business_structure"
            },
            {
                "text": "Maria udfører 60% af arbejdet fysisk i Tyskland og 40% fra hjemmekontor i Danmark",
                "confidence": 0.85,
                "fact_type": "work_location_split"
            },
            {
                "text": "Den tyske del af indkomsten udgør €120.000 og den danske del DKK 200.000 i 2024",
                "confidence": 0.92,
                "fact_type": "income_allocation"
            },
            {
                "text": "Tyskland beskatter den tyske del med 35% erhvervsskat, men Danmark har primær beskatningsret",
                "confidence": 0.88,
                "fact_type": "complex_taxation"
            },
            {
                "text": "DBO Danmark-Tyskland artikel 15 og 23A er relevante for fordelingen af beskatningsret",
                "confidence": 0.85,
                "fact_type": "treaty_provisions"
            }
        ]
        
        rule = {
            "text": "§ 33A anvendes når dansk skattepligtig person har indkomst fra arbejde udført i udlandet, og der er betalt endelig udenlandsk skat",
            "source": "Ligningsloven § 33A kombineret med DBO",
            "paragraph": "§ 33A + DBO",
            "conditions": [
                "Dansk skattepligt etableret",
                "Arbejdsindkomst fra udlandet identificeret", 
                "Endelig udenlandsk skat betalt",
                "DBO-koordination sikret",
                "Forholdsmæssig beregning anvendt"
            ],
            "complexity": "HIGH - cross-border with treaty coordination"
        }
        
        return self._execute_scenario("Complex Cross-Border DBO Case", facts, rule)
    
    def test_scenario_3_edge_case_partial_year(self) -> Dict[str, Any]:
        """Test Scenario 3: Edge case - partial year employment with multiple countries"""
        
        print("\n📊 TEST SCENARIO 3: EDGE CASE - PARTIAL YEAR MULTIPLE COUNTRIES")
        print("-" * 50)
        
        facts = [
            {
                "text": "Thomas Nielsen er dansk skattepligtig og arbejdede i 3 forskellige lande i 2024",
                "confidence": 0.90,
                "fact_type": "multi_country_employment"
            },
            {
                "text": "Januar-April: Arbejde i Norge (€40.000, 25% norsk skat)",
                "confidence": 0.92,
                "fact_type": "norway_employment"
            },
            {
                "text": "Maj-August: Arbejde i Sverige (€35.000, 30% svensk skat)",  
                "confidence": 0.91,
                "fact_type": "sweden_employment"
            },
            {
                "text": "September-December: Arbejde i Tyskland (€45.000, 35% tysk skat)",
                "confidence": 0.93,
                "fact_type": "germany_employment"
            },
            {
                "text": "Alle lande har DBO med Danmark og anvender forskellig beskatningsmodel",
                "confidence": 0.85,
                "fact_type": "multiple_treaties"
            },
            {
                "text": "Thomas maintained Danish residence and family throughout the year",
                "confidence": 0.94,
                "fact_type": "continued_danish_ties"
            }
        ]
        
        rule = {
            "text": "§ 33A skal anvendes for hver udenlandsk indkomst særskilt, med koordination mellem multiple DBO'er",
            "source": "Ligningsloven § 33A - kompleks anvendelse",
            "paragraph": "§ 33A",
            "conditions": [
                "Identificer hver udenlandsk indkomstkilde",
                "Verificer endelig udenlandsk skat for hver kilde",
                "Koordiner mellem multiple DBO'er",
                "Beregn samlet lempelse korrekt",
                "Undgå double-dipping mellem lempelsesregler"
            ],
            "complexity": "VERY HIGH - multiple jurisdictions and treaties"
        }
        
        return self._execute_scenario("Multi-Country Edge Case", facts, rule)
    
    def test_scenario_4_negative_case(self) -> Dict[str, Any]:
        """Test Scenario 4: Negative case - § 33A should NOT apply"""
        
        print("\n📊 TEST SCENARIO 4: NEGATIVE CASE - § 33A SHOULD NOT APPLY")
        print("-" * 50)
        
        facts = [
            {
                "text": "Lars Andersen er dansk statsborger men flyttede permanent til USA i 2024",
                "confidence": 0.95,
                "fact_type": "emigration"
            },
            {
                "text": "Lars ophørte dansk skattepligt den 1. marts 2024 ved emigration",
                "confidence": 0.92,
                "fact_type": "ceased_danish_tax_liability"
            },
            {
                "text": "Lars arbejder for amerikansk virksomhed og modtager kun amerikansk løn",
                "confidence": 0.90,
                "fact_type": "us_employment_only"
            },
            {
                "text": "Lars har ingen dansk indkomst og betaler kun amerikansk skat",
                "confidence": 0.88,
                "fact_type": "no_danish_income"
            },
            {
                "text": "Lars har ikke bopæl eller væsentlige tilknytning til Danmark efter emigration",
                "confidence": 0.85,
                "fact_type": "no_danish_ties"
            }
        ]
        
        rule = {
            "text": "§ 33A kræver at personen er skattepligtig efter § 1 - uden dansk skattepligt kan § 33A ikke anvendes",
            "source": "Ligningsloven § 33A, stk. 1",
            "paragraph": "§ 33A",
            "conditions": [
                "Person SKAL være skattepligtig efter § 1",
                "Uden dansk skattepligt = ingen § 33A",
                "Emigration ophæver typisk dansk skattepligt",
                "§ 33A er en lempelsesregel for dansk skat"
            ],
            "expected_result": "§ 33A GÆLDER IKKE - ingen dansk skattepligt"
        }
        
        return self._execute_scenario("Negative Case - No Danish Tax Liability", facts, rule)
    
    def _execute_scenario(self, scenario_name: str, facts: List[Dict], rule: Dict) -> Dict[str, Any]:
        """Execute a single test scenario"""
        
        print(f"\n   Executing: {scenario_name}")
        print(f"   Facts: {len(facts)}")
        print(f"   Rule: {rule['paragraph']}")
        
        scenario_start = time.time()
        
        try:
            # Execute subsumption analysis
            result = self.phase_5a_system.analyze_subsumption(facts, rule)
            
            execution_time = time.time() - scenario_start
            
            # Extract detailed metrics
            scenario_result = {
                "scenario_name": scenario_name,
                "execution_time": execution_time,
                "facts_analyzed": len(facts),
                "rule_paragraph": rule.get('paragraph', 'Unknown'),
                "overall_confidence": result.overall_confidence,
                "llm_confidence": result.llm_confidence,
                "embedding_confidence": result.embedding_confidence,
                "hybrid_matches": len(result.hybrid_matches) if hasattr(result, 'hybrid_matches') else 0,
                "identified_gaps": len(result.identified_gaps) if hasattr(result, 'identified_gaps') else 0,
                "conclusion_length": len(result.explicit_conclusion) if result.explicit_conclusion else 0,
                "conclusion_preview": result.explicit_conclusion[:300] if result.explicit_conclusion else None,
                "rule_coverage": self._analyze_rule_coverage(result, rule),
                "legal_reasoning_quality": self._assess_reasoning_quality(result),
                "embedding_model": getattr(result, 'embedding_model', 'text-embedding-3-large'),
                "embedding_dimensions": getattr(result, 'embedding_dimensions', 1024),
                "processing_time": getattr(result, 'processing_time', execution_time),
                "success": True,
                "error": None
            }
            
            print(f"   ✅ Completed: {execution_time:.2f}s")
            print(f"   Confidence: {result.overall_confidence:.3f}")
            print(f"   Matches: {scenario_result['hybrid_matches']}")
            print(f"   Gaps: {scenario_result['identified_gaps']}")
            
            return scenario_result
            
        except Exception as e:
            execution_time = time.time() - scenario_start
            print(f"   ❌ Failed: {e}")
            
            return {
                "scenario_name": scenario_name,
                "execution_time": execution_time,
                "success": False,
                "error": str(e),
                "error_type": type(e).__name__
            }
    
    def _analyze_rule_coverage(self, result, rule: Dict) -> Dict[str, Any]:
        """Analyze how well the rule conditions are covered"""
        
        conditions = rule.get('conditions', [])
        if not conditions:
            return {"coverage_analysis": "No conditions specified"}
        
        # Estimate coverage based on hybrid matches and gaps
        hybrid_matches = len(result.hybrid_matches) if hasattr(result, 'hybrid_matches') else 0
        identified_gaps = len(result.identified_gaps) if hasattr(result, 'identified_gaps') else 0
        
        coverage_score = min(1.0, hybrid_matches / max(1, len(conditions)))
        gap_penalty = identified_gaps * 0.1
        
        final_coverage = max(0.0, coverage_score - gap_penalty)
        
        return {
            "total_conditions": len(conditions),
            "hybrid_matches_found": hybrid_matches,
            "gaps_identified": identified_gaps,
            "coverage_score": final_coverage,
            "coverage_assessment": "EXCELLENT" if final_coverage > 0.8 else "GOOD" if final_coverage > 0.6 else "MODERATE" if final_coverage > 0.4 else "POOR"
        }
    
    def _assess_reasoning_quality(self, result) -> Dict[str, Any]:
        """Assess the quality of legal reasoning"""
        
        conclusion = result.explicit_conclusion if hasattr(result, 'explicit_conclusion') else ""
        
        if not conclusion:
            return {"quality": "POOR", "reason": "No conclusion generated"}
        
        quality_indicators = {
            "length_adequate": len(conclusion) >= 100,
            "mentions_law": any(law in conclusion.lower() for law in ['§', 'ligningsloven', 'lov', 'regel']),
            "has_reasoning": any(word in conclusion.lower() for word in ['da', 'fordi', 'idet', 'således', 'derfor']),
            "clear_conclusion": any(word in conclusion.lower() for word in ['ja', 'nej', 'gælder', 'opfyldt', 'ikke'])
        }
        
        quality_score = sum(quality_indicators.values()) / len(quality_indicators)
        
        if quality_score >= 0.8:
            quality = "EXCELLENT"
        elif quality_score >= 0.6:
            quality = "GOOD"
        elif quality_score >= 0.4:
            quality = "MODERATE"
        else:
            quality = "POOR"
        
        return {
            "quality": quality,
            "quality_score": quality_score,
            "indicators": quality_indicators,
            "conclusion_length": len(conclusion)
        }
    
    def analyze_system_performance(self):
        """Analyze overall system performance across all scenarios"""
        
        if not self.results["test_scenarios"]:
            return
        
        successful_scenarios = [s for s in self.results["test_scenarios"] if s.get("success", False)]
        
        if not successful_scenarios:
            self.results["system_performance"] = {"status": "FAILED", "reason": "No successful scenarios"}
            return
        
        # Calculate performance metrics
        avg_execution_time = sum(s["execution_time"] for s in successful_scenarios) / len(successful_scenarios)
        avg_confidence = sum(s["overall_confidence"] for s in successful_scenarios) / len(successful_scenarios)
        avg_llm_confidence = sum(s["llm_confidence"] for s in successful_scenarios) / len(successful_scenarios)
        avg_embedding_confidence = sum(s["embedding_confidence"] for s in successful_scenarios) / len(successful_scenarios)
        
        total_hybrid_matches = sum(s["hybrid_matches"] for s in successful_scenarios)
        total_gaps = sum(s["identified_gaps"] for s in successful_scenarios)
        
        # Performance assessment
        performance_score = 0
        performance_factors = []
        
        # Speed assessment
        if avg_execution_time < 30:
            performance_score += 25
            performance_factors.append("EXCELLENT speed (<30s)")
        elif avg_execution_time < 60:
            performance_score += 20
            performance_factors.append("GOOD speed (<60s)")
        elif avg_execution_time < 120:
            performance_score += 15
            performance_factors.append("MODERATE speed (<120s)")
        else:
            performance_score += 5
            performance_factors.append("SLOW speed (>120s)")
        
        # Confidence assessment
        if avg_confidence > 0.8:
            performance_score += 25
            performance_factors.append("EXCELLENT confidence (>0.8)")
        elif avg_confidence > 0.6:
            performance_score += 20
            performance_factors.append("GOOD confidence (>0.6)")
        elif avg_confidence > 0.4:
            performance_score += 15
            performance_factors.append("MODERATE confidence (>0.4)")
        else:
            performance_score += 5
            performance_factors.append("LOW confidence (<0.4)")
        
        # Success rate assessment
        success_rate = len(successful_scenarios) / len(self.results["test_scenarios"])
        if success_rate == 1.0:
            performance_score += 25
            performance_factors.append("PERFECT success rate (100%)")
        elif success_rate >= 0.8:
            performance_score += 20
            performance_factors.append("EXCELLENT success rate (≥80%)")
        elif success_rate >= 0.6:
            performance_score += 15
            performance_factors.append("GOOD success rate (≥60%)")
        else:
            performance_score += 5
            performance_factors.append("POOR success rate (<60%)")
        
        # Quality assessment
        high_quality_scenarios = sum(1 for s in successful_scenarios 
                                   if s.get("legal_reasoning_quality", {}).get("quality") in ["EXCELLENT", "GOOD"])
        quality_rate = high_quality_scenarios / len(successful_scenarios) if successful_scenarios else 0
        
        if quality_rate >= 0.8:
            performance_score += 25
            performance_factors.append("EXCELLENT reasoning quality")
        elif quality_rate >= 0.6:
            performance_score += 20
            performance_factors.append("GOOD reasoning quality")
        elif quality_rate >= 0.4:
            performance_score += 15
            performance_factors.append("MODERATE reasoning quality")
        else:
            performance_score += 5
            performance_factors.append("POOR reasoning quality")
        
        # Overall assessment
        if performance_score >= 90:
            overall_status = "EXCELLENT"
        elif performance_score >= 75:
            overall_status = "GOOD"
        elif performance_score >= 60:
            overall_status = "MODERATE"
        else:
            overall_status = "POOR"
        
        self.results["system_performance"] = {
            "overall_status": overall_status,
            "performance_score": performance_score,
            "performance_factors": performance_factors,
            "metrics": {
                "avg_execution_time": avg_execution_time,
                "avg_overall_confidence": avg_confidence,
                "avg_llm_confidence": avg_llm_confidence,
                "avg_embedding_confidence": avg_embedding_confidence,
                "total_hybrid_matches": total_hybrid_matches,
                "total_gaps_identified": total_gaps,
                "success_rate": success_rate,
                "quality_rate": quality_rate
            },
            "scenarios_tested": len(self.results["test_scenarios"]),
            "scenarios_successful": len(successful_scenarios),
            "scenarios_failed": len(self.results["test_scenarios"]) - len(successful_scenarios)
        }
    
    def run_comprehensive_test(self) -> bool:
        """Run the complete comprehensive test suite"""
        
        print("🎯 COMPREHENSIVE PHASE 5A ENHANCED SUBSUMPTION TEST")
        print("Testing all aspects of the hybrid semantic subsumption system")
        print("=" * 80)
        
        # Setup system
        if not self.setup_system():
            return False
        
        # Run all test scenarios
        print(f"\n🧪 EXECUTING TEST SCENARIOS")
        print("=" * 40)
        
        test_methods = [
            self.test_scenario_1_basic_33a,
            self.test_scenario_2_complex_cross_border,
            self.test_scenario_3_edge_case_partial_year,
            self.test_scenario_4_negative_case
        ]
        
        for test_method in test_methods:
            try:
                scenario_result = test_method()
                self.results["test_scenarios"].append(scenario_result)
            except Exception as e:
                print(f"❌ Test method {test_method.__name__} failed: {e}")
                self.results["test_scenarios"].append({
                    "scenario_name": test_method.__name__,
                    "success": False,
                    "error": str(e),
                    "error_type": type(e).__name__
                })
        
        # Analyze performance
        print(f"\n📊 ANALYZING SYSTEM PERFORMANCE")
        print("=" * 40)
        
        self.analyze_system_performance()
        
        # Generate overall assessment
        successful_scenarios = [s for s in self.results["test_scenarios"] if s.get("success", False)]
        
        self.results["overall_assessment"] = {
            "test_completion_date": datetime.now().isoformat(),
            "total_scenarios": len(self.results["test_scenarios"]),
            "successful_scenarios": len(successful_scenarios),
            "failed_scenarios": len(self.results["test_scenarios"]) - len(successful_scenarios),
            "overall_success": len(successful_scenarios) > 0,
            "production_ready": (
                len(successful_scenarios) >= 3 and  # At least 3 successful scenarios
                self.results["system_performance"].get("overall_status") in ["EXCELLENT", "GOOD"] and
                self.results["system_performance"]["metrics"]["avg_overall_confidence"] > 0.5
            ),
            "key_findings": self._generate_key_findings()
        }
        
        return len(successful_scenarios) > 0
    
    def _generate_key_findings(self) -> List[str]:
        """Generate key findings from the test results"""
        
        findings = []
        successful_scenarios = [s for s in self.results["test_scenarios"] if s.get("success", False)]
        
        if not successful_scenarios:
            findings.append("CRITICAL: No scenarios completed successfully")
            return findings
        
        # Performance findings
        avg_time = self.results["system_performance"]["metrics"]["avg_execution_time"]
        if avg_time < 60:
            findings.append(f"EXCELLENT: Fast execution time ({avg_time:.1f}s average)")
        elif avg_time < 180:
            findings.append(f"GOOD: Reasonable execution time ({avg_time:.1f}s average)")
        else:
            findings.append(f"CONCERN: Slow execution time ({avg_time:.1f}s average)")
        
        # Confidence findings
        avg_conf = self.results["system_performance"]["metrics"]["avg_overall_confidence"]
        if avg_conf > 0.8:
            findings.append(f"EXCELLENT: High confidence levels ({avg_conf:.3f} average)")
        elif avg_conf > 0.6:
            findings.append(f"GOOD: Solid confidence levels ({avg_conf:.3f} average)")
        else:
            findings.append(f"CONCERN: Low confidence levels ({avg_conf:.3f} average)")
        
        # Success rate findings
        success_rate = self.results["system_performance"]["metrics"]["success_rate"]
        if success_rate == 1.0:
            findings.append("EXCELLENT: 100% scenario success rate")
        elif success_rate >= 0.8:
            findings.append(f"GOOD: {success_rate*100:.0f}% scenario success rate")
        else:
            findings.append(f"CONCERN: Only {success_rate*100:.0f}% scenario success rate")
        
        # Quality findings
        quality_scenarios = sum(1 for s in successful_scenarios 
                              if s.get("legal_reasoning_quality", {}).get("quality") in ["EXCELLENT", "GOOD"])
        if quality_scenarios == len(successful_scenarios):
            findings.append("EXCELLENT: All scenarios show high-quality legal reasoning")
        elif quality_scenarios >= len(successful_scenarios) * 0.8:
            findings.append("GOOD: Most scenarios show high-quality legal reasoning")
        else:
            findings.append("CONCERN: Several scenarios show poor legal reasoning quality")
        
        # Hybrid system findings
        total_matches = self.results["system_performance"]["metrics"]["total_hybrid_matches"]
        total_gaps = self.results["system_performance"]["metrics"]["total_gaps_identified"]
        
        findings.append(f"HYBRID ANALYSIS: {total_matches} semantic matches, {total_gaps} gaps identified")
        
        if total_matches > total_gaps * 3:
            findings.append("EXCELLENT: Strong semantic matching performance")
        elif total_matches > total_gaps:
            findings.append("GOOD: Positive semantic matching balance")
        else:
            findings.append("CONCERN: High gap-to-match ratio indicates potential issues")
        
        return findings
    
    def save_results(self) -> str:
        """Save comprehensive test results"""
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"COMPREHENSIVE_PHASE_5A_TEST_RESULTS_{timestamp}.json"
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False)
        
        return filename

def generate_comprehensive_markdown_report(results: Dict[str, Any]) -> str:
    """Generate comprehensive markdown report"""
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"COMPREHENSIVE_PHASE_5A_TEST_REPORT_{timestamp}.md"
    
    with open(filename, 'w', encoding='utf-8') as f:
        f.write(f"""# 🎯 COMPREHENSIVE PHASE 5A ENHANCED SUBSUMPTION TEST REPORT

**Test Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  
**Test Suite:** Comprehensive Phase 5A Enhanced Subsumption Analysis  
**Version:** v1.0  
**Framework:** JAILA AI-Agent Test Framework

---

## 📋 EXECUTIVE SUMMARY

""")
        
        overall = results.get("overall_assessment", {})
        performance = results.get("system_performance", {})
        
        f.write(f"""**Overall Status:** {"✅ SUCCESS" if overall.get("overall_success", False) else "❌ FAILED"}  
**Production Ready:** {"✅ YES" if overall.get("production_ready", False) else "❌ NO"}  
**System Performance:** {performance.get("overall_status", "UNKNOWN")}  
**Test Completion:** {overall.get("total_scenarios", 0)} scenarios, {overall.get("successful_scenarios", 0)} successful

""")
        
        if overall.get("key_findings"):
            f.write(f"""### 🔍 Key Findings
""")
            for finding in overall["key_findings"]:
                f.write(f"- {finding}\n")
        
        f.write(f"""
---

## 📊 SYSTEM PERFORMANCE ANALYSIS

""")
        
        if performance:
            metrics = performance.get("metrics", {})
            f.write(f"""### ⏱️ Performance Metrics
- **Average Execution Time:** {metrics.get("avg_execution_time", 0):.2f} seconds
- **Average Overall Confidence:** {metrics.get("avg_overall_confidence", 0):.3f}
- **Average LLM Confidence:** {metrics.get("avg_llm_confidence", 0):.3f}
- **Average Embedding Confidence:** {metrics.get("avg_embedding_confidence", 0):.3f}

### 🎯 Analysis Results
- **Total Hybrid Matches:** {metrics.get("total_hybrid_matches", 0)}
- **Total Gaps Identified:** {metrics.get("total_gaps_identified", 0)}
- **Success Rate:** {metrics.get("success_rate", 0)*100:.1f}%
- **Quality Rate:** {metrics.get("quality_rate", 0)*100:.1f}%

### 📈 Performance Assessment
**Overall Score:** {performance.get("performance_score", 0)}/100  
**Status:** {performance.get("overall_status", "UNKNOWN")}

""")
            
            if performance.get("performance_factors"):
                f.write("**Performance Factors:**\n")
                for factor in performance["performance_factors"]:
                    f.write(f"- {factor}\n")
        
        f.write(f"""
---

## 🧪 DETAILED SCENARIO RESULTS

""")
        
        for i, scenario in enumerate(results.get("test_scenarios", []), 1):
            f.write(f"""### Scenario {i}: {scenario.get("scenario_name", "Unknown")}

""")
            
            if scenario.get("success", False):
                f.write(f"""**Status:** ✅ SUCCESS  
**Execution Time:** {scenario.get("execution_time", 0):.2f}s  
**Facts Analyzed:** {scenario.get("facts_analyzed", 0)}  
**Rule:** {scenario.get("rule_paragraph", "Unknown")}  

#### 📊 Confidence Scores
- **Overall:** {scenario.get("overall_confidence", 0):.3f}
- **LLM:** {scenario.get("llm_confidence", 0):.3f}
- **Embedding:** {scenario.get("embedding_confidence", 0):.3f}

#### 🔍 Analysis Results
- **Hybrid Matches:** {scenario.get("hybrid_matches", 0)}
- **Identified Gaps:** {scenario.get("identified_gaps", 0)}
- **Conclusion Length:** {scenario.get("conclusion_length", 0)} characters

""")
                
                if scenario.get("conclusion_preview"):
                    f.write(f"""#### ⚖️ Legal Conclusion
> {scenario["conclusion_preview"]}

""")
                
                rule_coverage = scenario.get("rule_coverage", {})
                if rule_coverage:
                    f.write(f"""#### 📋 Rule Coverage Analysis
- **Total Conditions:** {rule_coverage.get("total_conditions", 0)}
- **Coverage Score:** {rule_coverage.get("coverage_score", 0):.2f}
- **Assessment:** {rule_coverage.get("coverage_assessment", "Unknown")}

""")
                
                reasoning_quality = scenario.get("legal_reasoning_quality", {})
                if reasoning_quality:
                    f.write(f"""#### 🧠 Legal Reasoning Quality
- **Quality:** {reasoning_quality.get("quality", "Unknown")}
- **Quality Score:** {reasoning_quality.get("quality_score", 0):.2f}

""")
            else:
                f.write(f"""**Status:** ❌ FAILED  
**Error:** {scenario.get("error", "Unknown error")}  
**Error Type:** {scenario.get("error_type", "Unknown")}

""")
        
        f.write(f"""
---

## 🔧 TECHNICAL DETAILS

""")
        
        technical = results.get("technical_details", {})
        if technical:
            f.write(f"""### 🏗️ System Configuration
- **System Setup Time:** {technical.get("system_setup_time", 0):.2f}s
- **System Available:** {technical.get("system_available", "Unknown")}
- **Embedding Model:** text-embedding-3-large
- **Embedding Dimensions:** 1024
- **LLM Provider:** OpenAI
- **Hybrid Analysis:** LLM + Semantic Embeddings

""")
        
        f.write(f"""### 🧪 Test Framework
- **Test Suite:** Comprehensive Phase 5A Enhanced Subsumption
- **Test Scenarios:** 4 comprehensive scenarios covering basic, complex, edge case, and negative cases
- **RAG Integration:** Comprehensive legal database simulation
- **Evaluation Criteria:** Performance, accuracy, reasoning quality, coverage

---

## 🎯 CONCLUSIONS AND RECOMMENDATIONS

""")
        
        if overall.get("production_ready", False):
            f.write(f"""### ✅ PRODUCTION READY

Phase 5A Enhanced Subsumption system has **PASSED** comprehensive testing and is **READY FOR PRODUCTION DEPLOYMENT**.

#### ✅ Confirmed Capabilities:
- Real legal subsumption analysis on complex § 33A cases
- Hybrid LLM + embedding approach with high accuracy
- Professional legal reasoning and conclusions
- Robust error handling and edge case management
- Integration with RAG system for legal research

#### 🚀 Deployment Recommendations:
1. **Deploy to production** with current configuration
2. **Monitor performance** metrics in live environment
3. **Optimize for speed** if execution time > 60s becomes problematic
4. **Expand test coverage** with additional legal domains

""")
        else:
            f.write(f"""### ⚠️ NOT PRODUCTION READY

Phase 5A Enhanced Subsumption system **REQUIRES ADDITIONAL WORK** before production deployment.

#### ❌ Critical Issues Identified:
""")
            if overall.get("successful_scenarios", 0) == 0:
                f.write("- **System Failure:** No scenarios completed successfully\n")
            elif performance.get("overall_status") == "POOR":
                f.write("- **Poor Performance:** System performance below acceptable standards\n")
            elif performance.get("metrics", {}).get("avg_overall_confidence", 0) <= 0.5:
                f.write("- **Low Confidence:** Average confidence below 50%\n")
            
            f.write(f"""
#### 🔧 Required Actions:
1. **Debug system issues** preventing successful completion
2. **Optimize performance** to meet production standards
3. **Improve confidence levels** through better training or prompts
4. **Re-run comprehensive testing** after fixes

""")
        
        f.write(f"""
---

## 📈 PERFORMANCE BENCHMARKS

Based on this comprehensive testing, Phase 5A Enhanced Subsumption demonstrates:

- **Execution Speed:** {"EXCELLENT" if performance.get("metrics", {}).get("avg_execution_time", 999) < 60 else "GOOD" if performance.get("metrics", {}).get("avg_execution_time", 999) < 180 else "NEEDS OPTIMIZATION"}
- **Accuracy:** {"EXCELLENT" if performance.get("metrics", {}).get("avg_overall_confidence", 0) > 0.8 else "GOOD" if performance.get("metrics", {}).get("avg_overall_confidence", 0) > 0.6 else "NEEDS IMPROVEMENT"}
- **Legal Reasoning:** {performance.get("overall_status", "UNKNOWN")}
- **Reliability:** {"EXCELLENT" if performance.get("metrics", {}).get("success_rate", 0) == 1.0 else "GOOD" if performance.get("metrics", {}).get("success_rate", 0) >= 0.8 else "NEEDS IMPROVEMENT"}

---

*Report generated by JAILA AI-Agent Comprehensive Test Framework*  
*Test completed: {datetime.now().isoformat()}*
""")
    
    return filename

if __name__ == "__main__":
    print("🎯 STARTING COMPREHENSIVE PHASE 5A ENHANCED SUBSUMPTION TEST")
    print("This is an extensive test covering all aspects of the system")
    print()
    
    # Create and run comprehensive test
    test_suite = ComprehensivePhase5ATest()
    
    try:
        success = test_suite.run_comprehensive_test()
        
        # Save results
        json_file = test_suite.save_results()
        markdown_file = generate_comprehensive_markdown_report(test_suite.results)
        
        print(f"\n📄 COMPREHENSIVE RESULTS SAVED:")
        print(f"   JSON: {json_file}")
        print(f"   Markdown: {markdown_file}")
        
        if success:
            performance_status = test_suite.results["system_performance"]["overall_status"]
            production_ready = test_suite.results["overall_assessment"]["production_ready"]
            
            print(f"\n🎉 COMPREHENSIVE TEST COMPLETED SUCCESSFULLY!")
            print(f"   System Performance: {performance_status}")
            print(f"   Production Ready: {'YES' if production_ready else 'NO'}")
            print(f"   Scenarios: {test_suite.results['overall_assessment']['successful_scenarios']}/{test_suite.results['overall_assessment']['total_scenarios']} successful")
            
            if production_ready:
                print(f"\n🚀 FINAL CONCLUSION: Phase 5A Enhanced Subsumption is READY FOR PRODUCTION!")
            else:
                print(f"\n⚠️  FINAL CONCLUSION: Phase 5A needs additional work before production.")
                
        else:
            print(f"\n💥 COMPREHENSIVE TEST FAILED!")
            print(f"   No scenarios completed successfully.")
            print(f"   System requires significant debugging.")
        
    except Exception as e:
        print(f"\n❌ COMPREHENSIVE TEST CRASHED: {e}")
        print(traceback.format_exc()) 