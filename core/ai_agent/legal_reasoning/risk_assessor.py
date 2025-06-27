# Legal Reasoning - Risk Assessment
"""
Risk assessment component for legal case analysis.
Evaluates legal risks, outcome probabilities, and strategic considerations.
"""

from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple, Any
from enum import Enum
import statistics

class RiskLevel(Enum):
    """Risk level classification"""
    VERY_LOW = "very_low"       # 0-20% risk
    LOW = "low"                 # 20-40% risk
    MEDIUM = "medium"           # 40-60% risk
    HIGH = "high"               # 60-80% risk
    VERY_HIGH = "very_high"     # 80-100% risk

class RiskCategory(Enum):
    """Categories of legal risk"""
    FACTUAL = "factual"                 # Fact-related risks
    LEGAL = "legal"                     # Legal interpretation risks
    PROCEDURAL = "procedural"           # Procedural risks
    EVIDENTIAL = "evidential"           # Evidence-related risks
    STRATEGIC = "strategic"             # Strategic decision risks
    COMPLIANCE = "compliance"           # Compliance risks

class OutcomeType(Enum):
    """Types of legal outcomes"""
    FAVORABLE = "favorable"             # Positive outcome
    UNFAVORABLE = "unfavorable"         # Negative outcome
    MIXED = "mixed"                     # Mixed results
    UNCERTAIN = "uncertain"             # Highly uncertain

@dataclass
class RiskFactor:
    """Individual risk factor"""
    risk_id: str
    category: RiskCategory
    description: str
    risk_level: RiskLevel
    probability: float              # 0.0 to 1.0
    impact_score: float            # 0.0 to 1.0 (severity)
    mitigation_strategies: List[str]
    evidence_gaps: List[str]
    legal_precedents: List[str]
    confidence: float

@dataclass
class OutcomePrediction:
    """Prediction of legal outcome"""
    outcome_type: OutcomeType
    probability: float
    confidence: float
    reasoning: List[str]
    key_factors: List[str]
    assumptions: List[str]
    alternative_scenarios: List[str]

@dataclass
class RiskAssessment:
    """Comprehensive risk assessment"""
    overall_risk_level: RiskLevel
    risk_factors: List[RiskFactor]
    outcome_predictions: List[OutcomePrediction]
    critical_issues: List[str]
    recommended_actions: List[str]
    confidence_score: float
    assessment_summary: str

class RiskAssessor:
    """
    Legal risk assessment engine
    Evaluates risks and predicts outcomes based on case analysis
    """
    
    def __init__(self):
        self.risk_patterns = self._load_risk_patterns()
        self.outcome_indicators = self._load_outcome_indicators()
        
    def _load_risk_patterns(self) -> Dict[str, List[str]]:
        """Load risk identification patterns"""
        return {
            'factual_risks': [
                'manglende dokumentation',
                'modstridende oplysninger',
                'usikre datoer',
                'uklare beløb',
                'manglende vidner'
            ],
            'legal_risks': [
                'fortolkningstvivl',
                'modstridende praksis',
                'lovændringer',
                'retspraksis udvikling',
                'analogisk anvendelse'
            ],
            'procedural_risks': [
                'frister',
                'kompetence',
                'sagsanlæg',
                'bevisbyrde',
                'processuelle fejl'
            ],
            'evidential_risks': [
                'beviskvalitet',
                'bevismængde',
                'troværdighed',
                'tilgængelighed',
                'bevisførelse'
            ]
        }
    
    def _load_outcome_indicators(self) -> Dict[str, Dict[str, float]]:
        """Load outcome prediction indicators"""
        return {
            'favorable_indicators': {
                'klar lovhjemmel': 0.8,
                'ensartet praksis': 0.7,
                'stærk dokumentation': 0.8,
                'præcedens støtte': 0.7,
                'faktisk klarhed': 0.6
            },
            'unfavorable_indicators': {
                'manglende hjemmel': 0.9,
                'modstridende praksis': 0.6,
                'svag dokumentation': 0.7,
                'negative præcedenser': 0.8,
                'faktisk usikkerhed': 0.5
            },
            'uncertainty_indicators': {
                'fortolkningsspørgsmål': 0.6,
                'retspraksis udvikling': 0.7,
                'lovændringer': 0.8,
                'kompleks faktum': 0.5,
                'nye juridiske spørgsmål': 0.9
            }
        }
    
    def assess_risks(self, 
                    subsumption_results: List[Any],
                    research_results: List[Dict],
                    case_facts: List[Dict]) -> RiskAssessment:
        """
        Perform comprehensive risk assessment
        
        Args:
            subsumption_results: Results from subsumption analysis
            research_results: Results from legal research
            case_facts: Extracted case facts
            
        Returns:
            Comprehensive risk assessment
        """
        # Identify individual risk factors
        risk_factors = self._identify_risk_factors(subsumption_results, research_results, case_facts)
        
        # Predict outcomes
        outcome_predictions = self._predict_outcomes(subsumption_results, research_results, risk_factors)
        
        # Determine overall risk level
        overall_risk = self._calculate_overall_risk(risk_factors)
        
        # Identify critical issues
        critical_issues = self._identify_critical_issues(risk_factors, outcome_predictions)
        
        # Generate recommendations
        recommendations = self._generate_recommendations(risk_factors, outcome_predictions)
        
        # Calculate confidence
        confidence = self._calculate_assessment_confidence(risk_factors, outcome_predictions)
        
        # Create summary
        summary = self._create_assessment_summary(overall_risk, risk_factors, outcome_predictions)
        
        return RiskAssessment(
            overall_risk_level=overall_risk,
            risk_factors=risk_factors,
            outcome_predictions=outcome_predictions,
            critical_issues=critical_issues,
            recommended_actions=recommendations,
            confidence_score=confidence,
            assessment_summary=summary
        )
    
    def _identify_risk_factors(self, 
                             subsumption_results: List[Any],
                             research_results: List[Dict],
                             case_facts: List[Dict]) -> List[RiskFactor]:
        """Identify individual risk factors"""
        risk_factors = []
        
        # Analyze subsumption results for risks
        for result in subsumption_results:
            # Missing elements risk
            if result.missing_elements:
                risk_factors.append(self._create_missing_elements_risk(result))
            
            # Low confidence risk
            if result.confidence < 0.6:
                risk_factors.append(self._create_low_confidence_risk(result))
            
            # Rule complexity risk
            if len(result.rule.conditions) > 3:
                risk_factors.append(self._create_complexity_risk(result))
        
        # Analyze research results for risks
        conflicting_sources = self._find_conflicting_sources(research_results)
        if conflicting_sources:
            risk_factors.append(self._create_conflict_risk(conflicting_sources))
        
        # Analyze case facts for risks
        fact_risks = self._analyze_fact_quality(case_facts)
        risk_factors.extend(fact_risks)
        
        return risk_factors
    
    def _create_missing_elements_risk(self, subsumption_result: Any) -> RiskFactor:
        """Create risk factor for missing rule elements"""
        missing_count = len(subsumption_result.missing_elements)
        total_count = len(subsumption_result.rule.elements)
        
        risk_level = self._calculate_risk_level(missing_count / total_count)
        
        return RiskFactor(
            risk_id=f"missing_elements_{subsumption_result.rule.rule_id}",
            category=RiskCategory.FACTUAL,
            description=f"Manglende dokumentation for {missing_count} af {total_count} regelkrav",
            risk_level=risk_level,
            probability=0.8,
            impact_score=0.7,
            mitigation_strategies=[
                "Indhent yderligere dokumentation",
                "Søg alternative beviser",
                "Vurder analogisk anvendelse"
            ],
            evidence_gaps=subsumption_result.missing_elements,
            legal_precedents=[],
            confidence=0.85
        )
    
    def _create_low_confidence_risk(self, subsumption_result: Any) -> RiskFactor:
        """Create risk factor for low confidence subsumption"""
        return RiskFactor(
            risk_id=f"low_confidence_{subsumption_result.rule.rule_id}",
            category=RiskCategory.LEGAL,
            description=f"Lav sikkerhed i anvendelse af {subsumption_result.rule.paragraph}",
            risk_level=RiskLevel.MEDIUM,
            probability=0.6,
            impact_score=0.6,
            mitigation_strategies=[
                "Søg yderligere retspraksis",
                "Konsulter specialist",
                "Overvej alternative tolkninger"
            ],
            evidence_gaps=[],
            legal_precedents=[],
            confidence=subsumption_result.confidence
        )
    
    def _create_complexity_risk(self, subsumption_result: Any) -> RiskFactor:
        """Create risk factor for complex rules"""
        return RiskFactor(
            risk_id=f"complexity_{subsumption_result.rule.rule_id}",
            category=RiskCategory.LEGAL,
            description=f"Kompleks regel med {len(subsumption_result.rule.conditions)} betingelser",
            risk_level=RiskLevel.MEDIUM,
            probability=0.5,
            impact_score=0.5,
            mitigation_strategies=[
                "Grundig analyse af hver betingelse",
                "Søg vejledende praksis",
                "Struktureret argumentation"
            ],
            evidence_gaps=[],
            legal_precedents=[],
            confidence=0.7
        )
    
    def _create_conflict_risk(self, conflicting_sources: List[Dict]) -> RiskFactor:
        """Create risk factor for conflicting legal sources"""
        return RiskFactor(
            risk_id="conflicting_sources",
            category=RiskCategory.LEGAL,
            description=f"Modstridende kilder identificeret: {len(conflicting_sources)} konflikter",
            risk_level=RiskLevel.HIGH,
            probability=0.8,
            impact_score=0.8,
            mitigation_strategies=[
                "Prioriter nyere kilder",
                "Søg afklarende praksis",
                "Vurder kildernes autoritet"
            ],
            evidence_gaps=[],
            legal_precedents=[],
            confidence=0.9
        )
    
    def _analyze_fact_quality(self, case_facts: List[Dict]) -> List[RiskFactor]:
        """Analyze quality of case facts"""
        risks = []
        
        # Check for date inconsistencies
        dates = [f for f in case_facts if 'dato' in f.get('type', '').lower()]
        if len(dates) > 1:
            # Simple date consistency check
            risks.append(RiskFactor(
                risk_id="date_consistency",
                category=RiskCategory.FACTUAL,
                description="Potentielle datoinkonsistenser identificeret",
                risk_level=RiskLevel.LOW,
                probability=0.3,
                impact_score=0.4,
                mitigation_strategies=["Verificer datoer", "Søg yderligere dokumentation"],
                evidence_gaps=[],
                legal_precedents=[],
                confidence=0.6
            ))
        
        # Check for missing critical facts
        critical_fact_types = ['party', 'amount', 'date', 'action']
        present_types = set(f.get('type', '').lower() for f in case_facts)
        missing_types = [t for t in critical_fact_types if t not in present_types]
        
        if missing_types:
            risks.append(RiskFactor(
                risk_id="missing_critical_facts",
                category=RiskCategory.FACTUAL,
                description=f"Manglende kritiske faktatyper: {', '.join(missing_types)}",
                risk_level=self._calculate_risk_level(len(missing_types) / len(critical_fact_types)),
                probability=0.7,
                impact_score=0.6,
                mitigation_strategies=["Indhent manglende oplysninger"],
                evidence_gaps=missing_types,
                legal_precedents=[],
                confidence=0.8
            ))
        
        return risks
    
    def _find_conflicting_sources(self, research_results: List[Dict]) -> List[Dict]:
        """Find conflicting sources in research results"""
        conflicts = []
        
        # Simple conflict detection - look for contradictory statements
        conflict_indicators = [
            ('skal', 'skal ikke'),
            ('kan', 'kan ikke'),
            ('er', 'er ikke'),
            ('gælder', 'gælder ikke')
        ]
        
        for i, result1 in enumerate(research_results):
            content1 = result1.get('content', '').lower()
            for j, result2 in enumerate(research_results[i+1:], i+1):
                content2 = result2.get('content', '').lower()
                
                for pos, neg in conflict_indicators:
                    if pos in content1 and neg in content2:
                        conflicts.append({
                            'source1': result1,
                            'source2': result2,
                            'conflict_type': f"{pos} vs {neg}"
                        })
        
        return conflicts
    
    def _predict_outcomes(self, 
                         subsumption_results: List[Any],
                         research_results: List[Dict],
                         risk_factors: List[RiskFactor]) -> List[OutcomePrediction]:
        """Predict legal outcomes"""
        predictions = []
        
        # Primary outcome based on strongest subsumption
        if subsumption_results:
            best_result = max(subsumption_results, key=lambda x: x.confidence)
            primary_prediction = self._create_primary_prediction(best_result, risk_factors)
            predictions.append(primary_prediction)
        
        # Alternative outcomes based on risks
        high_risk_factors = [r for r in risk_factors if r.risk_level in [RiskLevel.HIGH, RiskLevel.VERY_HIGH]]
        if high_risk_factors:
            alternative_prediction = self._create_risk_based_prediction(high_risk_factors)
            predictions.append(alternative_prediction)
        
        return predictions
    
    def _create_primary_prediction(self, best_result: Any, risk_factors: List[RiskFactor]) -> OutcomePrediction:
        """Create primary outcome prediction"""
        # Base probability on subsumption confidence
        base_probability = best_result.confidence
        
        # Adjust for risks
        risk_adjustment = sum(r.probability * r.impact_score for r in risk_factors) / len(risk_factors) if risk_factors else 0
        adjusted_probability = max(0.1, base_probability - risk_adjustment * 0.3)
        
        # Determine outcome type
        if best_result.overall_match_strength.value in ['perfect', 'strong']:
            outcome_type = OutcomeType.FAVORABLE
        elif best_result.overall_match_strength.value == 'moderate':
            outcome_type = OutcomeType.MIXED
        else:
            outcome_type = OutcomeType.UNFAVORABLE
        
        return OutcomePrediction(
            outcome_type=outcome_type,
            probability=adjusted_probability,
            confidence=best_result.confidence,
            reasoning=[
                f"Baseret på {best_result.rule.paragraph} analyse",
                f"Match styrke: {best_result.overall_match_strength.value}",
                f"Justeret for {len(risk_factors)} risikofaktorer"
            ],
            key_factors=best_result.fulfilled_elements,
            assumptions=[
                "Nuværende faktum er korrekt",
                "Ingen væsentlige lovændringer",
                "Standard fortolkning anvendes"
            ],
            alternative_scenarios=[
                "Yderligere dokumentation kan ændre vurdering",
                "Retspraksis udvikling kan påvirke resultat"
            ]
        )
    
    def _create_risk_based_prediction(self, high_risk_factors: List[RiskFactor]) -> OutcomePrediction:
        """Create prediction based on high-risk factors"""
        avg_risk_probability = statistics.mean(r.probability for r in high_risk_factors)
        
        return OutcomePrediction(
            outcome_type=OutcomeType.UNCERTAIN,
            probability=1.0 - avg_risk_probability,
            confidence=0.6,
            reasoning=[
                f"Høj risiko fra {len(high_risk_factors)} faktorer",
                "Betydelig usikkerhed om udfald"
            ],
            key_factors=[r.description for r in high_risk_factors],
            assumptions=["Risikofaktorer materialiserer sig"],
            alternative_scenarios=["Risikoreduktion kan forbedre udsigter"]
        )
    
    def _calculate_overall_risk(self, risk_factors: List[RiskFactor]) -> RiskLevel:
        """Calculate overall risk level"""
        if not risk_factors:
            return RiskLevel.VERY_LOW
        
        # Weight risks by impact and probability
        weighted_risks = [r.probability * r.impact_score for r in risk_factors]
        avg_weighted_risk = statistics.mean(weighted_risks)
        
        return self._calculate_risk_level(avg_weighted_risk)
    
    def _calculate_risk_level(self, risk_score: float) -> RiskLevel:
        """Convert risk score to risk level"""
        if risk_score <= 0.2:
            return RiskLevel.VERY_LOW
        elif risk_score <= 0.4:
            return RiskLevel.LOW
        elif risk_score <= 0.6:
            return RiskLevel.MEDIUM
        elif risk_score <= 0.8:
            return RiskLevel.HIGH
        else:
            return RiskLevel.VERY_HIGH
    
    def _identify_critical_issues(self, 
                                risk_factors: List[RiskFactor],
                                predictions: List[OutcomePrediction]) -> List[str]:
        """Identify critical issues requiring attention"""
        critical = []
        
        # High impact risks
        high_impact_risks = [r for r in risk_factors if r.impact_score > 0.7]
        for risk in high_impact_risks:
            critical.append(f"Høj påvirkning: {risk.description}")
        
        # Low confidence predictions
        low_confidence_predictions = [p for p in predictions if p.confidence < 0.6]
        if low_confidence_predictions:
            critical.append("Lav sikkerhed i udfaldsforudsigelse")
        
        # Missing evidence
        evidence_gaps = []
        for risk in risk_factors:
            evidence_gaps.extend(risk.evidence_gaps)
        if evidence_gaps:
            critical.append(f"Kritiske bevismangel: {len(set(evidence_gaps))} områder")
        
        return critical
    
    def _generate_recommendations(self, 
                                risk_factors: List[RiskFactor],
                                predictions: List[OutcomePrediction]) -> List[str]:
        """Generate recommended actions"""
        recommendations = []
        
        # Risk mitigation strategies
        all_strategies = []
        for risk in risk_factors:
            all_strategies.extend(risk.mitigation_strategies)
        
        # Deduplicate and prioritize
        unique_strategies = list(set(all_strategies))
        recommendations.extend(unique_strategies[:5])  # Top 5
        
        # Outcome-specific recommendations
        if predictions:
            primary_prediction = predictions[0]
            if primary_prediction.outcome_type == OutcomeType.UNFAVORABLE:
                recommendations.append("Overvej alternative juridiske strategier")
            elif primary_prediction.outcome_type == OutcomeType.UNCERTAIN:
                recommendations.append("Indhent specialistvurdering")
        
        return recommendations
    
    def _calculate_assessment_confidence(self, 
                                       risk_factors: List[RiskFactor],
                                       predictions: List[OutcomePrediction]) -> float:
        """Calculate confidence in overall assessment"""
        if not risk_factors or not predictions:
            return 0.5
        
        # Average confidence from risk factors
        risk_confidence = statistics.mean(r.confidence for r in risk_factors)
        
        # Average confidence from predictions
        prediction_confidence = statistics.mean(p.confidence for p in predictions)
        
        # Combined confidence
        return (risk_confidence + prediction_confidence) / 2
    
    def _create_assessment_summary(self, 
                                 overall_risk: RiskLevel,
                                 risk_factors: List[RiskFactor],
                                 predictions: List[OutcomePrediction]) -> str:
        """Create assessment summary"""
        summary_parts = []
        
        # Overall risk
        summary_parts.append(f"Samlet risikoniveau: {overall_risk.value}")
        
        # Risk breakdown
        risk_categories = {}
        for risk in risk_factors:
            category = risk.category.value
            if category not in risk_categories:
                risk_categories[category] = 0
            risk_categories[category] += 1
        
        if risk_categories:
            category_summary = ", ".join(f"{count} {cat}" for cat, count in risk_categories.items())
            summary_parts.append(f"Risikokategorier: {category_summary}")
        
        # Primary outcome
        if predictions:
            primary = predictions[0]
            summary_parts.append(f"Forventet udfald: {primary.outcome_type.value} ({primary.probability:.1%})")
        
        return ". ".join(summary_parts)