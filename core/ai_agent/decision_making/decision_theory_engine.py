# Decision Theory Engine for Legal Decision Making
"""
Advanced decision theory framework for legal analysis under uncertainty.
Implements expected utility theory, risk assessment, and multi-criteria decision making.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any, Union
from enum import Enum
import logging
import math
from datetime import datetime

from .uncertainty_types import (
    UncertaintyMeasurement, ConfidenceInterval, UncertaintyContext
)
from .bayesian_inference import BayesianInferenceEngine, PriorDistribution

logger = logging.getLogger(__name__)

class DecisionStrategy(Enum):
    """Decision-making strategies under uncertainty"""
    EXPECTED_UTILITY = "expected_utility"        # Maximize expected utility
    MAXIMIN = "maximin"                         # Maximize minimum outcome (conservative)
    MAXIMAX = "maximax"                         # Maximize maximum outcome (optimistic)
    MINIMAX_REGRET = "minimax_regret"           # Minimize maximum regret
    SATISFICING = "satisficing"                 # Find satisfactory solution
    ROBUST_OPTIMIZATION = "robust_optimization" # Optimize for worst-case scenarios

class OutcomeType(Enum):
    """Types of legal outcomes"""
    FAVORABLE = "favorable"           # Positive outcome for client
    UNFAVORABLE = "unfavorable"       # Negative outcome for client
    MIXED = "mixed"                   # Partially favorable outcome
    UNCERTAIN = "uncertain"           # Outcome unclear
    SETTLEMENT = "settlement"         # Out-of-court settlement

class RiskTolerance(Enum):
    """Risk tolerance levels"""
    VERY_LOW = "very_low"            # Extremely risk-averse
    LOW = "low"                      # Risk-averse
    MODERATE = "moderate"            # Balanced approach
    HIGH = "high"                    # Risk-seeking
    VERY_HIGH = "very_high"          # Extremely risk-seeking

@dataclass
class DecisionOutcome:
    """Represents a possible decision outcome with uncertainty"""
    outcome_id: str
    description: str
    probability: float                  # Probability of this outcome (0-1)
    utility: float                      # Utility/value of this outcome (-100 to 100)
    confidence_interval: ConfidenceInterval
    risk_factors: List[str]
    opportunity_factors: List[str]
    
    # Legal-specific attributes
    legal_costs: float = 0.0           # Expected legal costs
    time_to_resolution: float = 0.0    # Expected time in months
    precedent_impact: float = 0.0      # Impact on future cases (-1 to 1)
    
    def __post_init__(self):
        if not 0 <= self.probability <= 1:
            raise ValueError("Probability must be between 0 and 1")
        if not -100 <= self.utility <= 100:
            raise ValueError("Utility must be between -100 and 100")
    
    @property
    def expected_utility(self) -> float:
        """Calculate expected utility (probability * utility)"""
        return self.probability * self.utility
    
    @property
    def risk_adjusted_utility(self) -> float:
        """Calculate risk-adjusted utility considering uncertainty"""
        # Adjust utility based on confidence interval width
        uncertainty_penalty = self.confidence_interval.width * 10  # Penalty for uncertainty
        return self.expected_utility - uncertainty_penalty
    
    @property
    def total_expected_cost(self) -> float:
        """Calculate total expected cost including legal fees"""
        base_cost = max(0, -self.utility)  # Convert negative utility to cost
        return base_cost + self.legal_costs

@dataclass
class DecisionContext:
    """Context for legal decision making"""
    case_type: str                      # Type of legal case
    client_objectives: List[str]        # Primary client objectives
    risk_tolerance: RiskTolerance       # Client's risk tolerance
    budget_constraints: float           # Maximum budget available
    time_constraints: float             # Maximum time available (months)
    strategic_importance: float         # Strategic importance (0-1)
    
    # Stakeholder considerations
    stakeholder_priorities: Dict[str, float]  # Priority weights for different stakeholders
    regulatory_environment: str         # Current regulatory environment
    market_conditions: str              # Current market conditions
    
    def get_risk_adjustment_factor(self) -> float:
        """Get risk adjustment factor based on risk tolerance"""
        risk_factors = {
            RiskTolerance.VERY_LOW: 0.5,
            RiskTolerance.LOW: 0.7,
            RiskTolerance.MODERATE: 1.0,
            RiskTolerance.HIGH: 1.3,
            RiskTolerance.VERY_HIGH: 1.5
        }
        return risk_factors[self.risk_tolerance]

@dataclass
class DecisionRecommendation:
    """Final decision recommendation with rationale"""
    recommended_action: str
    confidence_level: float             # Confidence in recommendation (0-1)
    expected_outcome: DecisionOutcome
    alternative_outcomes: List[DecisionOutcome]
    
    # Decision rationale
    primary_rationale: str
    supporting_factors: List[str]
    risk_considerations: List[str]
    mitigation_strategies: List[str]
    
    # Metadata
    decision_strategy: DecisionStrategy
    uncertainty_measurement: UncertaintyMeasurement
    timestamp: datetime = field(default_factory=datetime.now)
    
    def generate_executive_summary(self) -> str:
        """Generate executive summary of the recommendation"""
        summary = f"**ANBEFALING:** {self.recommended_action}\n\n"
        summary += f"**KONFIDENCENIVEAU:** {self.confidence_level:.1%}\n"
        summary += f"**FORVENTET RESULTAT:** {self.expected_outcome.description}\n"
        summary += f"**SANDSYNLIGHED FOR SUCCES:** {self.expected_outcome.probability:.1%}\n\n"
        
        summary += f"**PRIMÆR BEGRUNDELSE:**\n{self.primary_rationale}\n\n"
        
        if self.supporting_factors:
            summary += "**UNDERSTØTTENDE FAKTORER:**\n"
            for factor in self.supporting_factors[:3]:
                summary += f"• {factor}\n"
            summary += "\n"
        
        if self.risk_considerations:
            summary += "**RISIKO OVERVEJELSER:**\n"
            for risk in self.risk_considerations[:3]:
                summary += f"• {risk}\n"
            summary += "\n"
        
        if self.mitigation_strategies:
            summary += "**RISIKO AFBØDNING:**\n"
            for strategy in self.mitigation_strategies[:3]:
                summary += f"• {strategy}\n"
        
        return summary

class DecisionTheoryEngine:
    """Main decision theory engine for legal decision making"""
    
    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self.logger = logging.getLogger(__name__)
        
        # Strategy weights for different decision approaches
        self.strategy_weights = {
            DecisionStrategy.EXPECTED_UTILITY: 0.4,
            DecisionStrategy.MAXIMIN: 0.2,
            DecisionStrategy.MINIMAX_REGRET: 0.2,
            DecisionStrategy.SATISFICING: 0.2
        }
        
        if verbose:
            self.logger.info("Decision Theory Engine initialized")
    
    def analyze_decision(self,
                        possible_outcomes: List[DecisionOutcome],
                        decision_context: DecisionContext,
                        uncertainty_measurement: UncertaintyMeasurement,
                        strategy: DecisionStrategy = DecisionStrategy.EXPECTED_UTILITY) -> DecisionRecommendation:
        """
        Analyze decision options and provide recommendation
        
        Args:
            possible_outcomes: List of possible decision outcomes
            decision_context: Context for the decision
            uncertainty_measurement: Uncertainty quantification
            strategy: Decision-making strategy to use
            
        Returns:
            Decision recommendation with rationale
        """
        self.logger.info(f"Analyzing decision with {len(possible_outcomes)} outcomes using {strategy.value}")
        
        if not possible_outcomes:
            raise ValueError("At least one possible outcome must be provided")
        
        # Apply decision strategy
        if strategy == DecisionStrategy.EXPECTED_UTILITY:
            recommended_outcome = self._expected_utility_analysis(possible_outcomes, decision_context)
        elif strategy == DecisionStrategy.MAXIMIN:
            recommended_outcome = self._maximin_analysis(possible_outcomes)
        elif strategy == DecisionStrategy.MAXIMAX:
            recommended_outcome = self._maximax_analysis(possible_outcomes)
        elif strategy == DecisionStrategy.MINIMAX_REGRET:
            recommended_outcome = self._minimax_regret_analysis(possible_outcomes)
        elif strategy == DecisionStrategy.SATISFICING:
            recommended_outcome = self._satisficing_analysis(possible_outcomes, decision_context)
        else:
            # Default to expected utility
            recommended_outcome = self._expected_utility_analysis(possible_outcomes, decision_context)
        
        # Calculate confidence in recommendation
        confidence_level = self._calculate_recommendation_confidence(
            recommended_outcome, possible_outcomes, uncertainty_measurement
        )
        
        # Generate rationale
        rationale = self._generate_rationale(
            recommended_outcome, possible_outcomes, strategy, uncertainty_measurement
        )
        
        # Identify risk considerations and mitigation strategies
        risk_considerations = self._identify_risk_considerations(recommended_outcome, uncertainty_measurement)
        mitigation_strategies = self._generate_mitigation_strategies(recommended_outcome, decision_context)
        
        # Get alternative outcomes (top 2 alternatives)
        alternatives = [outcome for outcome in possible_outcomes if outcome != recommended_outcome]
        alternatives.sort(key=lambda x: x.expected_utility, reverse=True)
        
        # Create recommendation
        recommendation = DecisionRecommendation(
            recommended_action=recommended_outcome.description,
            confidence_level=confidence_level,
            expected_outcome=recommended_outcome,
            alternative_outcomes=alternatives[:2],
            primary_rationale=rationale,
            supporting_factors=self._identify_supporting_factors(recommended_outcome),
            risk_considerations=risk_considerations,
            mitigation_strategies=mitigation_strategies,
            decision_strategy=strategy,
            uncertainty_measurement=uncertainty_measurement
        )
        
        if self.verbose:
            self.logger.info(f"Decision recommendation: {recommended_outcome.description} "
                           f"(confidence: {confidence_level:.1%})")
        
        return recommendation
    
    def _expected_utility_analysis(self, 
                                 outcomes: List[DecisionOutcome],
                                 context: DecisionContext) -> DecisionOutcome:
        """Expected utility maximization analysis"""
        risk_factor = context.get_risk_adjustment_factor()
        
        best_outcome = None
        best_utility = float('-inf')
        
        for outcome in outcomes:
            # Calculate risk-adjusted expected utility
            adjusted_utility = outcome.risk_adjusted_utility * risk_factor
            
            # Apply budget and time constraints
            if outcome.total_expected_cost <= context.budget_constraints:
                if outcome.time_to_resolution <= context.time_constraints:
                    if adjusted_utility > best_utility:
                        best_utility = adjusted_utility
                        best_outcome = outcome
        
        return best_outcome or outcomes[0]  # Fallback to first outcome
    
    def _maximin_analysis(self, outcomes: List[DecisionOutcome]) -> DecisionOutcome:
        """Maximin (conservative) analysis - maximize minimum outcome"""
        best_outcome = None
        best_min_utility = float('-inf')
        
        for outcome in outcomes:
            # Use lower bound of confidence interval as minimum
            min_utility = outcome.confidence_interval.lower_bound * outcome.utility
            
            if min_utility > best_min_utility:
                best_min_utility = min_utility
                best_outcome = outcome
        
        return best_outcome or outcomes[0]
    
    def _maximax_analysis(self, outcomes: List[DecisionOutcome]) -> DecisionOutcome:
        """Maximax (optimistic) analysis - maximize maximum outcome"""
        best_outcome = None
        best_max_utility = float('-inf')
        
        for outcome in outcomes:
            # Use upper bound of confidence interval as maximum
            max_utility = outcome.confidence_interval.upper_bound * outcome.utility
            
            if max_utility > best_max_utility:
                best_max_utility = max_utility
                best_outcome = outcome
        
        return best_outcome or outcomes[0]
    
    def _minimax_regret_analysis(self, outcomes: List[DecisionOutcome]) -> DecisionOutcome:
        """Minimax regret analysis - minimize maximum regret"""
        # Calculate regret matrix
        max_utilities = {}
        
        # For each state of nature, find maximum utility
        for outcome in outcomes:
            state_key = f"state_{hash(outcome.description) % 100}"
            max_utilities[state_key] = max(max_utilities.get(state_key, 0), outcome.utility)
        
        best_outcome = None
        min_max_regret = float('inf')
        
        for outcome in outcomes:
            # Calculate regret for this outcome
            state_key = f"state_{hash(outcome.description) % 100}"
            regret = max_utilities[state_key] - outcome.utility
            
            if regret < min_max_regret:
                min_max_regret = regret
                best_outcome = outcome
        
        return best_outcome or outcomes[0]
    
    def _satisficing_analysis(self, 
                            outcomes: List[DecisionOutcome],
                            context: DecisionContext) -> DecisionOutcome:
        """Satisficing analysis - find first satisfactory outcome"""
        # Define satisfactory thresholds
        min_utility_threshold = 20.0  # Minimum acceptable utility
        min_probability_threshold = 0.3  # Minimum acceptable probability
        
        # Adjust thresholds based on risk tolerance
        if context.risk_tolerance == RiskTolerance.VERY_LOW:
            min_probability_threshold = 0.7
        elif context.risk_tolerance == RiskTolerance.LOW:
            min_probability_threshold = 0.5
        
        # Sort outcomes by probability (most likely first)
        sorted_outcomes = sorted(outcomes, key=lambda x: x.probability, reverse=True)
        
        for outcome in sorted_outcomes:
            if (outcome.utility >= min_utility_threshold and 
                outcome.probability >= min_probability_threshold and
                outcome.total_expected_cost <= context.budget_constraints):
                return outcome
        
        # If no satisfactory outcome found, return best expected utility
        return max(outcomes, key=lambda x: x.expected_utility)
    
    def _calculate_recommendation_confidence(self,
                                           recommended_outcome: DecisionOutcome,
                                           all_outcomes: List[DecisionOutcome],
                                           uncertainty: UncertaintyMeasurement) -> float:
        """Calculate confidence in the recommendation"""
        # Base confidence from uncertainty measurement
        base_confidence = uncertainty.get_confidence_score()
        
        # Adjust based on outcome probability
        probability_confidence = recommended_outcome.probability
        
        # Adjust based on margin over alternatives
        alternatives = [o for o in all_outcomes if o != recommended_outcome]
        if alternatives:
            best_alternative = max(alternatives, key=lambda x: x.expected_utility)
            margin = recommended_outcome.expected_utility - best_alternative.expected_utility
            margin_confidence = min(1.0, margin / 50.0)  # Normalize margin
        else:
            margin_confidence = 1.0
        
        # Combine confidence factors
        combined_confidence = (base_confidence * 0.4 + 
                             probability_confidence * 0.4 + 
                             margin_confidence * 0.2)
        
        return max(0.0, min(1.0, combined_confidence))
    
    def _generate_rationale(self,
                          recommended_outcome: DecisionOutcome,
                          all_outcomes: List[DecisionOutcome],
                          strategy: DecisionStrategy,
                          uncertainty: UncertaintyMeasurement) -> str:
        """Generate rationale for the recommendation"""
        
        rationale = f"Baseret på {strategy.value.replace('_', ' ')} analyse, "
        rationale += f"anbefales '{recommended_outcome.description}' "
        rationale += f"med {recommended_outcome.probability:.1%} sandsynlighed for succes "
        rationale += f"og forventet værdi på {recommended_outcome.expected_utility:.1f}. "
        
        # Add uncertainty considerations
        if uncertainty.combined_uncertainty > 0.4:
            rationale += f"Bemærk høj usikkerhed ({uncertainty.combined_uncertainty:.1%}) "
            rationale += "som anbefaler forsigtig tilgang og kontinuerlig overvågning. "
        
        # Compare to alternatives
        alternatives = [o for o in all_outcomes if o != recommended_outcome]
        if alternatives:
            best_alt = max(alternatives, key=lambda x: x.expected_utility)
            if abs(recommended_outcome.expected_utility - best_alt.expected_utility) < 10:
                rationale += f"Alternativet '{best_alt.description}' er også levedygtigt "
                rationale += "og bør overvejes hvis omstændighederne ændrer sig."
        
        return rationale
    
    def _identify_supporting_factors(self, outcome: DecisionOutcome) -> List[str]:
        """Identify factors supporting the recommendation"""
        factors = []
        
        if outcome.probability > 0.6:
            factors.append(f"Høj sandsynlighed for succes ({outcome.probability:.1%})")
        
        if outcome.utility > 50:
            factors.append(f"Høj forventet værdi ({outcome.utility:.0f})")
        
        if outcome.legal_costs < 100000:  # Assuming costs in DKK
            factors.append("Relativt lave juridiske omkostninger")
        
        if outcome.time_to_resolution < 12:  # Less than 1 year
            factors.append("Relativt hurtig løsning forventet")
        
        if outcome.precedent_impact > 0:
            factors.append("Positiv præcedens-effekt for fremtidige sager")
        
        # Add opportunity factors
        factors.extend(outcome.opportunity_factors[:2])
        
        return factors[:5]  # Return top 5 factors
    
    def _identify_risk_considerations(self,
                                    outcome: DecisionOutcome,
                                    uncertainty: UncertaintyMeasurement) -> List[str]:
        """Identify risk considerations"""
        risks = []
        
        if outcome.probability < 0.5:
            risks.append(f"Moderat sandsynlighed for succes ({outcome.probability:.1%})")
        
        if outcome.confidence_interval.width > 0.4:
            risks.append("Høj usikkerhed i resultat-estimering")
        
        if outcome.legal_costs > 500000:  # High legal costs
            risks.append("Høje juridiske omkostninger")
        
        if outcome.time_to_resolution > 24:  # More than 2 years
            risks.append("Lang forventet sagsbehandlingstid")
        
        # Add specific risk factors
        risks.extend(outcome.risk_factors[:3])
        
        # Add uncertainty-specific risks
        if uncertainty.epistemic_uncertainty > 0.4:
            risks.append("Betydelige vidensgab identificeret")
        
        if uncertainty.evidence_uncertainty > 0.4:
            risks.append("Usikkerhed omkring evidenskvalitet")
        
        return risks[:5]  # Return top 5 risks
    
    def _generate_mitigation_strategies(self,
                                      outcome: DecisionOutcome,
                                      context: DecisionContext) -> List[str]:
        """Generate risk mitigation strategies"""
        strategies = []
        
        if outcome.probability < 0.6:
            strategies.append("Styrk sagens evidensgrundlag gennem yderligere dokumentation")
        
        if outcome.legal_costs > context.budget_constraints * 0.8:
            strategies.append("Overvej alternative løsningsmodeller eller forhandling")
        
        if outcome.time_to_resolution > 18:
            strategies.append("Implementer milepæls-baseret overvågning og review")
        
        if outcome.confidence_interval.width > 0.3:
            strategies.append("Indhent ekspert-vurderinger for at reducere usikkerhed")
        
        # Generic strategies
        strategies.extend([
            "Etabler kontinuerlig overvågning af sagens udvikling",
            "Forbered alternative strategier for forskellige scenarier",
            "Sikr regelmæssig kommunikation med alle interessenter"
        ])
        
        return strategies[:5]  # Return top 5 strategies

# Factory function
def create_decision_theory_engine(verbose: bool = False) -> DecisionTheoryEngine:
    """Factory function to create decision theory engine"""
    return DecisionTheoryEngine(verbose=verbose) 