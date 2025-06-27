#!/usr/bin/env python3
"""
Comprehensive Retrieval Quality Benchmark
=========================================

Focus on QUALITY of retrieval rather than just speed.
Measures semantic accuracy, legal correctness, completeness, and relevance.

Quality Metrics:
1. Semantic Relevance Accuracy
2. Legal Entity Coverage & Accuracy  
3. Relation Type Precision
4. Completeness Score (coverage of all relevant aspects)
5. Citation Accuracy (correct legal references)
6. Answer Quality when used in RAG pipeline
7. Legal Correctness (juridisk korrekthed)
8. Contextual Understanding
9. Multihop Reasoning Quality
10. Edge Case Handling
"""

import sys
import json
from pathlib import Path
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass
import numpy as np

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

@dataclass
class QualityTestCase:
    """Comprehensive quality test case with detailed ground truth"""
    query: str
    category: str  # "definition", "calculation", "comparison", "procedure", "edge_case"
    complexity: str  # "SIMPLE", "MEDIUM", "COMPLEX"
    
    # Expected semantic content
    expected_concepts: List[str]  # Legal concepts that should be covered
    expected_entities: List[str]  # Specific legal entities (§15P, §2, etc.)
    expected_relations: List[str]  # Relation types (BEREGNING, BETINGELSE, etc.)
    
    # Quality requirements
    minimum_relevant_docs: int  # Minimum number of relevant documents
    required_legal_accuracy: float  # 0.0-1.0 legal correctness requirement
    required_completeness: float  # 0.0-1.0 coverage of all relevant aspects
    
    # Context and edge cases
    potential_pitfalls: List[str]  # Common mistakes or confusions
    edge_cases: List[str]  # Special cases that should be handled
    
    # Expected citations/references
    expected_citations: List[str]  # Specific legal references that should appear
    forbidden_content: List[str]  # Content that should NOT appear (wrong law, etc.)

@dataclass
class QualityScore:
    """Detailed quality scoring"""
    semantic_relevance: float  # 0-1: How semantically relevant are results
    legal_accuracy: float  # 0-1: Legal correctness
    entity_coverage: float  # 0-1: Coverage of expected legal entities
    relation_accuracy: float  # 0-1: Accuracy of relation types
    completeness: float  # 0-1: Coverage of all relevant aspects
    citation_accuracy: float  # 0-1: Accuracy of legal citations
    contextual_understanding: float  # 0-1: Understanding of context
    edge_case_handling: float  # 0-1: Handling of edge cases
    
    # Derived scores
    overall_quality: float  # Weighted average
    legal_expert_rating: float  # Simulated expert evaluation

class RetrievalQualityBenchmark:
    """Comprehensive retrieval quality benchmark suite"""
    
    def __init__(self):
        """Initialize quality benchmark"""
        print("🎯 Comprehensive Retrieval Quality Benchmark")
        print("=" * 60)
        print("Focus: KVALITET over hastighed!")
        print("Måler semantic accuracy, legal correctness, completeness")
        
        # Create comprehensive test cases
        self.quality_test_cases = self._create_quality_test_cases()
        
        # Quality weights for overall scoring
        self.quality_weights = {
            'semantic_relevance': 0.20,
            'legal_accuracy': 0.25,  # Highest weight - legal correctness is critical
            'entity_coverage': 0.15,
            'relation_accuracy': 0.10,
            'completeness': 0.15,
            'citation_accuracy': 0.10,
            'contextual_understanding': 0.05
        }
    
    def _create_quality_test_cases(self) -> List[QualityTestCase]:
        """Create comprehensive quality test cases with detailed ground truth"""
        return [
            # Simple definition - high accuracy requirement
            QualityTestCase(
                query="Hvad er interesseforbindelse efter skattereglerne?",
                category="definition",
                complexity="SIMPLE",
                expected_concepts=["interesseforbindelse", "definition", "ejerforhold", "indflydelse"],
                expected_entities=["§2"],
                expected_relations=["DEFINITION"],
                minimum_relevant_docs=3,
                required_legal_accuracy=0.95,
                required_completeness=0.85,
                potential_pitfalls=["forveksling med andre relationstyper", "manglende præcision"],
                edge_cases=["grænsetilfælde ved 50% ejerskab", "indirekte ejerskab"],
                expected_citations=["§2", "ligningsloven"],
                forbidden_content=["personalegoder", "værelsesudleje"]
            ),
            
            # Complex calculation - precision requirement
            QualityTestCase(
                query="Hvordan beregnes firmabil beskatning med miljøtillæg 2025?",
                category="calculation", 
                complexity="COMPLEX",
                expected_concepts=["firmabil", "beskatning", "beregning", "miljøtillæg", "personalegoder", "værdi"],
                expected_entities=["§16"],
                expected_relations=["BEREGNING", "BETINGELSE"],
                minimum_relevant_docs=4,
                required_legal_accuracy=0.90,
                required_completeness=0.80,
                potential_pitfalls=["forkert beregningsgrundlag", "manglende miljøtillæg", "forældet satser"],
                edge_cases=["elbiler", "hybridbiler", "delt privat/erhverv brug"],
                expected_citations=["§16", "personalegoder", "beregning"],
                forbidden_content=["rejseudgifter", "befordringsfradrag"]
            ),
            
            # Complex comparison - comprehensive coverage requirement
            QualityTestCase(
                query="Hvad er forskellen på § 15P fremleje og § 15Q bundgrænse regler?",
                category="comparison",
                complexity="COMPLEX", 
                expected_concepts=["fremleje", "bundgrænse", "værelsesudleje", "sammenligning", "forskelle"],
                expected_entities=["§15P", "§15Q"],
                expected_relations=["KOORDINATION", "UNDTAGELSE", "BEREGNING"],
                minimum_relevant_docs=5,
                required_legal_accuracy=0.92,
                required_completeness=0.88,
                potential_pitfalls=["forveksling af reglerne", "manglende forskel-highlighting"],
                edge_cases=["grænseområder mellem reglerne", "særlige undtagelser"],
                expected_citations=["§15P", "§15Q", "ligningsloven"],
                forbidden_content=["firmabil", "interesseforbindelse"]
            ),
            
            # Edge case scenario - robustness test
            QualityTestCase(
                query="Hvordan håndteres værelsesudleje når lejeren også er ansat?",
                category="edge_case",
                complexity="COMPLEX",
                expected_concepts=["værelsesudleje", "ansættelsesforhold", "dobbeltbeskatning", "koordination"],
                expected_entities=["§15P", "§16"],
                expected_relations=["KOORDINATION", "UNDTAGELSE"],
                minimum_relevant_docs=4,
                required_legal_accuracy=0.85,
                required_completeness=0.75,
                potential_pitfalls=["manglende edge case håndtering", "for simple svar"],
                edge_cases=["ansat lejer", "familiemedlem", "delvis erhverv"],
                expected_citations=["§15P", "koordinationsregler"],
                forbidden_content=["standard værelsesudleje regler"]
            ),
            
            # Procedure query - step-by-step accuracy
            QualityTestCase(
                query="Hvilke trin skal følges for at opgøre rejseudgifter korrekt?",
                category="procedure",
                complexity="MEDIUM",
                expected_concepts=["rejseudgifter", "opgørelse", "procedure", "dokumentation", "fradrag"],
                expected_entities=["§5", "§9A"],
                expected_relations=["BETINGELSE", "BEREGNING"],
                minimum_relevant_docs=4,
                required_legal_accuracy=0.88,
                required_completeness=0.82,
                potential_pitfalls=["manglende trin", "forkert rækkefølge"],
                edge_cases=["udlandet", "blandet formål", "selvstændig vs ansat"],
                expected_citations=["§5", "§9A", "rejseudgifter"],
                forbidden_content=["befordringsfradrag alene"]
            ),
            
            # Legal interpretation - nuance requirement
            QualityTestCase(
                query="Hvornår anses en bil for at være stillet til rådighed som personalegode?",
                category="interpretation",
                complexity="COMPLEX",
                expected_concepts=["bil", "stillet til rådighed", "personalegode", "kriterier", "rådighed"],
                expected_entities=["§16"],
                expected_relations=["DEFINITION", "BETINGELSE"],
                minimum_relevant_docs=4,
                required_legal_accuracy=0.93,
                required_completeness=0.85,
                potential_pitfalls=["for bred definition", "manglende nuancer"],
                edge_cases=["delvis privat brug", "hjemkørsel", "standby biler"],
                expected_citations=["§16", "personalegoder", "til rådighed"],
                forbidden_content=["værelsesudleje", "interesseforbindelse"]
            )
        ]
    
    def run_quality_benchmark(self):
        """Run comprehensive quality benchmark"""
        print("\n🎯 Starting Retrieval Quality Benchmark")
        print("Focus: KVALITET over hastighed!")
        print("-" * 60)
        
        try:
            # Import components for testing
            from core.retrieval.enhanced_graph_retriever_v2 import EnhancedGraphRetrieverV2
            from core.search.search_engines import WeaviateSearchEngine
            from core.orchestrator.rag_orchestrator import RAGOrchestrator, RAGConfig
            
            # Initialize components
            enhanced_retriever = EnhancedGraphRetrieverV2()
            if not enhanced_retriever.connect_to_database():
                print("❌ Enhanced Graph Retriever v2 not available")
                return
            
            search_engine = WeaviateSearchEngine()
            orchestrator = RAGOrchestrator(search_engine=search_engine, config=RAGConfig(verbose=False))
            
            # Test different retrieval methods
            methods = {
                "Enhanced Graph v2": lambda q: enhanced_retriever.enhanced_graph_search(q),
                "Traditional Search": lambda q: search_engine.search(q, limit=10),
                "Full RAG Pipeline": lambda q: orchestrator.process_query(q).sources
            }
            
            quality_results = {}
            
            # Test each method
            for method_name, method_func in methods.items():
                print(f"\n📊 Testing {method_name}:")
                print("-" * 40)
                
                method_scores = []
                
                for test_case in self.quality_test_cases:
                    print(f"\n  🔍 Query: {test_case.query[:60]}...")
                    
                    try:
                        # Get retrieval results
                        results = method_func(test_case.query)
                        
                        # Evaluate quality
                        quality_score = self._evaluate_quality(results, test_case)
                        method_scores.append(quality_score)
                        
                        # Print detailed results
                        self._print_quality_details(test_case, quality_score)
                        
                    except Exception as e:
                        print(f"    ❌ Error: {e}")
                        # Add zero score for failed cases
                        method_scores.append(QualityScore(0,0,0,0,0,0,0,0,0,0))
                
                # Calculate overall method quality
                quality_results[method_name] = self._calculate_method_quality(method_scores)
            
            # Generate quality comparison report
            self._generate_quality_report(quality_results)
            
        except ImportError as e:
            print(f"❌ Import error: {e}")
            print("Running quality methodology demonstration instead...")
            self._demonstrate_quality_methodology()
    
    def _evaluate_quality(self, results: List[Any], test_case: QualityTestCase) -> QualityScore:
        """Evaluate quality of retrieval results against test case"""
        
        # 1. Semantic Relevance
        semantic_relevance = self._evaluate_semantic_relevance(results, test_case)
        
        # 2. Legal Accuracy  
        legal_accuracy = self._evaluate_legal_accuracy(results, test_case)
        
        # 3. Entity Coverage
        entity_coverage = self._evaluate_entity_coverage(results, test_case)
        
        # 4. Relation Accuracy
        relation_accuracy = self._evaluate_relation_accuracy(results, test_case)
        
        # 5. Completeness
        completeness = self._evaluate_completeness(results, test_case)
        
        # 6. Citation Accuracy
        citation_accuracy = self._evaluate_citation_accuracy(results, test_case)
        
        # 7. Contextual Understanding
        contextual_understanding = self._evaluate_contextual_understanding(results, test_case)
        
        # 8. Edge Case Handling
        edge_case_handling = self._evaluate_edge_case_handling(results, test_case)
        
        # Calculate overall quality score
        overall_quality = (
            semantic_relevance * self.quality_weights['semantic_relevance'] +
            legal_accuracy * self.quality_weights['legal_accuracy'] +
            entity_coverage * self.quality_weights['entity_coverage'] +
            relation_accuracy * self.quality_weights['relation_accuracy'] +
            completeness * self.quality_weights['completeness'] +
            citation_accuracy * self.quality_weights['citation_accuracy'] +
            contextual_understanding * self.quality_weights['contextual_understanding']
        )
        
        # Simulated legal expert rating (weighted towards legal accuracy and completeness)
        legal_expert_rating = (legal_accuracy * 0.4 + completeness * 0.3 + 
                             semantic_relevance * 0.2 + citation_accuracy * 0.1)
        
        return QualityScore(
            semantic_relevance=semantic_relevance,
            legal_accuracy=legal_accuracy,
            entity_coverage=entity_coverage,
            relation_accuracy=relation_accuracy,
            completeness=completeness,
            citation_accuracy=citation_accuracy,
            contextual_understanding=contextual_understanding,
            edge_case_handling=edge_case_handling,
            overall_quality=overall_quality,
            legal_expert_rating=legal_expert_rating
        )
    
    def _evaluate_semantic_relevance(self, results: List[Any], test_case: QualityTestCase) -> float:
        """Evaluate semantic relevance of results"""
        if not results:
            return 0.0
        
        relevance_scores = []
        
        for result in results[:10]:  # Top 10 results
            result_text = ""
            if hasattr(result, 'content'):
                result_text = result.content.lower()
            else:
                result_text = result.get('text', '').lower()
            
            # Check coverage of expected concepts
            concept_coverage = 0
            for concept in test_case.expected_concepts:
                if concept.lower() in result_text:
                    concept_coverage += 1
            
            # Normalize by number of expected concepts
            concept_score = concept_coverage / len(test_case.expected_concepts) if test_case.expected_concepts else 0
            
            # Check for forbidden content (penalize)
            forbidden_penalty = 0
            for forbidden in test_case.forbidden_content:
                if forbidden.lower() in result_text:
                    forbidden_penalty += 0.2
            
            final_score = max(0, concept_score - forbidden_penalty)
            relevance_scores.append(final_score)
        
        return np.mean(relevance_scores) if relevance_scores else 0.0
    
    def _evaluate_legal_accuracy(self, results: List[Any], test_case: QualityTestCase) -> float:
        """Evaluate legal accuracy and correctness"""
        if not results:
            return 0.0
        
        accuracy_scores = []
        
        for result in results[:5]:  # Focus on top 5 for accuracy
            accuracy_score = 0.5  # Base score
            
            # Check for correct legal entities
            entity_matches = 0
            result_text = ""
            if hasattr(result, 'content'):
                result_text = result.content.lower()
            elif hasattr(result, 'entity_id'):
                result_text = result.entity_id.lower()
            else:
                result_text = result.get('text', '').lower()
            
            for entity in test_case.expected_entities:
                if entity.lower() in result_text:
                    entity_matches += 1
            
            if test_case.expected_entities:
                accuracy_score += 0.3 * (entity_matches / len(test_case.expected_entities))
            
            # Check for correct citations
            citation_matches = 0
            for citation in test_case.expected_citations:
                if citation.lower() in result_text:
                    citation_matches += 1
            
            if test_case.expected_citations:
                accuracy_score += 0.2 * (citation_matches / len(test_case.expected_citations))
            
            accuracy_scores.append(min(1.0, accuracy_score))
        
        return np.mean(accuracy_scores) if accuracy_scores else 0.0
    
    def _evaluate_entity_coverage(self, results: List[Any], test_case: QualityTestCase) -> float:
        """Evaluate coverage of expected legal entities"""
        if not test_case.expected_entities:
            return 1.0
        
        found_entities = set()
        
        for result in results:
            if hasattr(result, 'entity_id'):
                entity_id = result.entity_id
            elif hasattr(result, 'paragraph_id'):
                entity_id = result.paragraph_id
            else:
                entity_id = result.get('chunk_id', '')
            
            for expected_entity in test_case.expected_entities:
                if expected_entity in str(entity_id):
                    found_entities.add(expected_entity)
        
        return len(found_entities) / len(test_case.expected_entities)
    
    def _evaluate_relation_accuracy(self, results: List[Any], test_case: QualityTestCase) -> float:
        """Evaluate accuracy of relation types"""
        if not test_case.expected_relations:
            return 1.0
        
        found_relations = set()
        
        for result in results:
            if hasattr(result, 'relation_types'):
                for relation in result.relation_types:
                    if relation in test_case.expected_relations:
                        found_relations.add(relation)
        
        return len(found_relations) / len(test_case.expected_relations)
    
    def _evaluate_completeness(self, results: List[Any], test_case: QualityTestCase) -> float:
        """Evaluate completeness of coverage"""
        completeness_score = 0.0
        
        # Check if minimum number of relevant docs found
        if len(results) >= test_case.minimum_relevant_docs:
            completeness_score += 0.4
        else:
            completeness_score += 0.4 * (len(results) / test_case.minimum_relevant_docs)
        
        # Check concept coverage
        covered_concepts = 0
        all_text = ""
        for result in results:
            if hasattr(result, 'content'):
                all_text += " " + result.content.lower()
            else:
                all_text += " " + result.get('text', '').lower()
        
        for concept in test_case.expected_concepts:
            if concept.lower() in all_text:
                covered_concepts += 1
        
        if test_case.expected_concepts:
            completeness_score += 0.6 * (covered_concepts / len(test_case.expected_concepts))
        
        return min(1.0, completeness_score)
    
    def _evaluate_citation_accuracy(self, results: List[Any], test_case: QualityTestCase) -> float:
        """Evaluate accuracy of legal citations"""
        if not test_case.expected_citations:
            return 1.0
        
        found_citations = 0
        all_text = ""
        
        for result in results:
            if hasattr(result, 'content'):
                all_text += " " + result.content.lower()
            else:
                all_text += " " + result.get('text', '').lower()
        
        for citation in test_case.expected_citations:
            if citation.lower() in all_text:
                found_citations += 1
        
        return found_citations / len(test_case.expected_citations)
    
    def _evaluate_contextual_understanding(self, results: List[Any], test_case: QualityTestCase) -> float:
        """Evaluate contextual understanding"""
        # Simplified heuristic - check for presence of contextual keywords
        context_score = 0.5  # Base score
        
        if test_case.category == "comparison":
            # Should have both entities for comparison
            if len(test_case.expected_entities) >= 2:
                found_count = 0
                for result in results[:3]:
                    result_text = ""
                    if hasattr(result, 'content'):
                        result_text = result.content.lower()
                    else:
                        result_text = result.get('text', '').lower()
                    
                    entity_count = sum(1 for entity in test_case.expected_entities 
                                     if entity.lower() in result_text)
                    if entity_count >= 2:
                        found_count += 1
                
                if found_count > 0:
                    context_score += 0.5
        
        return min(1.0, context_score)
    
    def _evaluate_edge_case_handling(self, results: List[Any], test_case: QualityTestCase) -> float:
        """Evaluate handling of edge cases"""
        if not test_case.edge_cases:
            return 1.0
        
        edge_case_coverage = 0
        all_text = ""
        
        for result in results:
            if hasattr(result, 'content'):
                all_text += " " + result.content.lower()
            else:
                all_text += " " + result.get('text', '').lower()
        
        for edge_case in test_case.edge_cases:
            # Check for keywords related to edge case
            edge_keywords = edge_case.lower().split()
            if any(keyword in all_text for keyword in edge_keywords):
                edge_case_coverage += 1
        
        return edge_case_coverage / len(test_case.edge_cases)
    
    def _print_quality_details(self, test_case: QualityTestCase, quality_score: QualityScore):
        """Print detailed quality evaluation"""
        print(f"    Category: {test_case.category} | Complexity: {test_case.complexity}")
        print(f"    📊 Quality Scores:")
        print(f"      Semantic Relevance: {quality_score.semantic_relevance:.2f}")
        print(f"      Legal Accuracy:     {quality_score.legal_accuracy:.2f}")
        print(f"      Entity Coverage:    {quality_score.entity_coverage:.2f}")
        print(f"      Completeness:       {quality_score.completeness:.2f}")
        print(f"      Citation Accuracy:  {quality_score.citation_accuracy:.2f}")
        print(f"      Overall Quality:    {quality_score.overall_quality:.2f}")
        print(f"      Legal Expert Rating:{quality_score.legal_expert_rating:.2f}")
        
        # Quality assessment
        if quality_score.overall_quality >= 0.85:
            print(f"    ✅ EXCELLENT quality")
        elif quality_score.overall_quality >= 0.70:
            print(f"    ✅ GOOD quality")
        elif quality_score.overall_quality >= 0.55:
            print(f"    ⚠️  MODERATE quality")
        else:
            print(f"    ❌ POOR quality")
    
    def _calculate_method_quality(self, scores: List[QualityScore]) -> Dict[str, float]:
        """Calculate overall quality metrics for a method"""
        if not scores:
            return {}
        
        return {
            'avg_semantic_relevance': np.mean([s.semantic_relevance for s in scores]),
            'avg_legal_accuracy': np.mean([s.legal_accuracy for s in scores]),
            'avg_entity_coverage': np.mean([s.entity_coverage for s in scores]),
            'avg_completeness': np.mean([s.completeness for s in scores]),
            'avg_overall_quality': np.mean([s.overall_quality for s in scores]),
            'avg_legal_expert_rating': np.mean([s.legal_expert_rating for s in scores]),
            'consistency': 1.0 - np.std([s.overall_quality for s in scores]),  # Lower std = higher consistency
            'excellence_rate': sum(1 for s in scores if s.overall_quality >= 0.85) / len(scores)
        }
    
    def _generate_quality_report(self, quality_results: Dict[str, Dict[str, float]]):
        """Generate comprehensive quality comparison report"""
        print("\n" + "=" * 80)
        print("📊 COMPREHENSIVE RETRIEVAL QUALITY REPORT")
        print("=" * 80)
        
        print(f"\n🎯 Quality Focus Areas Tested:")
        print(f"  ✅ Semantic Relevance (konceptuel præcision)")
        print(f"  ⚖️  Legal Accuracy (juridisk korrekthed)")
        print(f"  📋 Entity Coverage (coverage af juridiske entiteter)")
        print(f"  📊 Completeness (fuldstændighed)")
        print(f"  📖 Citation Accuracy (korrekte juridiske referencer)")
        print(f"  🧠 Contextual Understanding (kontekstuel forståelse)")
        print(f"  🔍 Edge Case Handling (håndtering af special cases)")
        
        print(f"\n📊 Quality Comparison Results:")
        print("-" * 60)
        
        for method_name, metrics in quality_results.items():
            print(f"\n🔍 {method_name}:")
            print(f"  📊 Overall Quality Score:    {metrics.get('avg_overall_quality', 0):.3f}")
            print(f"  ⚖️  Legal Accuracy:          {metrics.get('avg_legal_accuracy', 0):.3f}")
            print(f"  🎯 Semantic Relevance:      {metrics.get('avg_semantic_relevance', 0):.3f}")
            print(f"  📋 Entity Coverage:         {metrics.get('avg_entity_coverage', 0):.3f}")
            print(f"  📊 Completeness:            {metrics.get('avg_completeness', 0):.3f}")
            print(f"  👨‍⚖️ Legal Expert Rating:     {metrics.get('avg_legal_expert_rating', 0):.3f}")
            print(f"  🎯 Consistency:             {metrics.get('consistency', 0):.3f}")
            print(f"  ⭐ Excellence Rate:         {metrics.get('excellence_rate', 0):.1%}")
        
        # Find best performer in each category
        if quality_results:
            best_overall = max(quality_results.items(), 
                             key=lambda x: x[1].get('avg_overall_quality', 0))
            best_legal = max(quality_results.items(), 
                           key=lambda x: x[1].get('avg_legal_accuracy', 0))
            best_completeness = max(quality_results.items(), 
                                  key=lambda x: x[1].get('avg_completeness', 0))
            
            print(f"\n🏆 Quality Champions:")
            print(f"  🥇 Best Overall Quality:  {best_overall[0]} ({best_overall[1].get('avg_overall_quality', 0):.3f})")
            print(f"  ⚖️  Best Legal Accuracy:   {best_legal[0]} ({best_legal[1].get('avg_legal_accuracy', 0):.3f})")
            print(f"  📊 Best Completeness:     {best_completeness[0]} ({best_completeness[1].get('avg_completeness', 0):.3f})")
        
        print(f"\n💡 Quality Insights:")
        print(f"  🎯 Retrieval quality er vigtigere end hastighed for juridiske systemer")
        print(f"  ⚖️  Legal accuracy skal være >90% for produktion")
        print(f"  📊 Completeness sikrer ingen vigtige aspekter overses")
        print(f"  🔍 Edge case handling er kritisk for robuste systemer")
        print(f"  👨‍⚖️ Legal expert rating simulerer advokat-evaluering")
        
        print("\n" + "=" * 80)
    
    def _demonstrate_quality_methodology(self):
        """Demonstrate quality methodology when components not available"""
        print("\n🎯 QUALITY BENCHMARKING METHODOLOGY DEMONSTRATION")
        print("=" * 60)
        
        print(f"\n📊 Mine Quality Metrics går LANGT ud over hastighed:")
        
        print(f"\n1. 🎯 SEMANTIC RELEVANCE ACCURACY:")
        print(f"   - Måler hvor semantisk relevante results er")
        print(f"   - Tjekker coverage af expected concepts")
        print(f"   - Straffer for forbidden content")
        print(f"   - Beregner: concept_coverage / expected_concepts")
        
        print(f"\n2. ⚖️ LEGAL ACCURACY (Vigtigste!):")
        print(f"   - Juridisk korrekthed af resultater")
        print(f"   - Korrekte juridiske entiteter (§15P, §2, etc.)")
        print(f"   - Korrekte juridiske referencer")
        print(f"   - Vægt: 25% (højeste i overall score)")
        
        print(f"\n3. 📋 ENTITY COVERAGE:")
        print(f"   - Coverage af forventede juridiske entiteter")
        print(f"   - found_entities / expected_entities")
        print(f"   - Sikrer alle relevante love/paragraffer dækkes")
        
        print(f"\n4. 📊 COMPLETENESS SCORE:")
        print(f"   - Fuldstændighed af coverage")
        print(f"   - Minimum antal relevante dokumenter")
        print(f"   - Coverage af alle aspecter af spørgsmålet")
        
        print(f"\n5. 📖 CITATION ACCURACY:")
        print(f"   - Korrekte juridiske henvisninger")
        print(f"   - Præcise lovhenvisninger")
        print(f"   - Ingen fejlcitationer")
        
        print(f"\n6. 🧠 CONTEXTUAL UNDERSTANDING:")
        print(f"   - Forståelse af kontekst og nuancer")
        print(f"   - Special handling for comparison queries")
        print(f"   - Kontekstuel relevans")
        
        print(f"\n7. 🔍 EDGE CASE HANDLING:")
        print(f"   - Håndtering af special cases")
        print(f"   - Robusthed over for komplekse scenarier")
        print(f"   - Coverage af edge_cases i test cases")
        
        print(f"\n📝 EKSEMPEL PÅ QUALITY TEST CASE:")
        print("-" * 40)
        
        example = self.quality_test_cases[2]  # Complex comparison
        print(f"Query: {example.query}")
        print(f"Expected Entities: {', '.join(example.expected_entities)}")
        print(f"Expected Relations: {', '.join(example.expected_relations)}")
        print(f"Required Legal Accuracy: {example.required_legal_accuracy:.0%}")
        print(f"Required Completeness: {example.required_completeness:.0%}")
        print(f"Edge Cases: {', '.join(example.edge_cases)}")
        print(f"Forbidden Content: {', '.join(example.forbidden_content)}")
        
        print(f"\n📊 QUALITY SCORING WEIGHTS:")
        print("-" * 40)
        for metric, weight in self.quality_weights.items():
            print(f"  {metric}: {weight:.0%}")
        
        print(f"\n🎯 QUALITY vs SPEED FOCUS:")
        print("-" * 40)
        print(f"  ❌ Traditional benchmarking: Kun execution time")
        print(f"  ✅ Quality benchmarking: 8 quality dimensions")
        print(f"  ❌ Før: Hastighed over kvalitet")
        print(f"  ✅ Nu: Kvalitet FØRST, så hastighed")
        print(f"  ❌ Før: Ingen ground truth")
        print(f"  ✅ Nu: Detailed expected results")
        print(f"  ❌ Før: Ingen legal accuracy måling")
        print(f"  ✅ Nu: Legal correctness som primary metric")
        
        print(f"\n💡 HVORFOR KVALITET ER VIGTIGERE:")
        print("-" * 40)
        print(f"  ⚖️  Juridiske fejl kan have alvorlige konsekvenser")
        print(f"  🎯 Bedre at have korrekte resultater end hurtige fejl")
        print(f"  📊 Completeness sikrer ingen aspekter overses")
        print(f"  🔍 Edge cases er hvor systemer ofte fejler")
        print(f"  👨‍⚖️ Legal expert rating simulerer advokat-evaluering")
        
        print("\n" + "=" * 60)

def main():
    """Main quality benchmark execution"""
    benchmark = RetrievalQualityBenchmark()
    
    try:
        benchmark.run_quality_benchmark()
    except KeyboardInterrupt:
        print("\n\n⚠️ Quality benchmark interrupted by user")
    except Exception as e:
        print(f"\n\n❌ Quality benchmark failed: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n🏁 Retrieval Quality Benchmark completed")

if __name__ == "__main__":
    main()