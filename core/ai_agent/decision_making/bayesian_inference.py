# Bayesian Inference Engine for Legal Decision Making
"""
Advanced Bayesian inference capabilities for legal analysis under uncertainty.
Updates beliefs based on evidence and prior knowledge.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any, Union, Callable
from enum import Enum
import logging
import math
from datetime import datetime
import numpy as np

from .uncertainty_types import (
    UncertaintyMeasurement, ConfidenceInterval, EvidenceQuality,
    calculate_confidence_interval
)

logger = logging.getLogger(__name__)

class PriorType(Enum):
    """Types of prior distributions for legal analysis"""
    UNIFORM = "uniform"           # No prior knowledge
    INFORMATIVE = "informative"   # Strong prior knowledge
    SKEPTICAL = "skeptical"       # Conservative prior
    OPTIMISTIC = "optimistic"     # Favorable prior
    PRECEDENT_BASED = "precedent" # Based on legal precedents

class EvidenceType(Enum):
    """Types of evidence for Bayesian updates"""
    DOCUMENTARY = "documentary"   # Written evidence
    TESTIMONIAL = "testimonial"   # Witness testimony
    EXPERT = "expert"            # Expert opinion
    PRECEDENT = "precedent"      # Legal precedent
    STATUTORY = "statutory"      # Statutory interpretation
    CIRCUMSTANTIAL = "circumstantial"  # Indirect evidence

@dataclass
class PriorDistribution:
    """Represents a prior probability distribution"""
    distribution_type: PriorType
    mean: float                   # Prior mean probability (0-1)
    variance: float               # Prior variance
    confidence: float             # Confidence in prior (0-1)
    source: str                   # Source of prior knowledge
    
    # Parameters for beta distribution (common for legal priors)
    alpha: float = 1.0           # Beta distribution alpha parameter
    beta: float = 1.0            # Beta distribution beta parameter
    
    # Metadata
    creation_date: datetime = field(default_factory=datetime.now)
    update_count: int = 0
    
    def __post_init__(self):
        if not 0 <= self.mean <= 1:
            raise ValueError("Prior mean must be between 0 and 1")
        if not 0 <= self.confidence <= 1:
            raise ValueError("Prior confidence must be between 0 and 1")
        if self.variance <= 0:
            raise ValueError("Prior variance must be positive")
    
    @classmethod
    def create_uniform_prior(cls) -> 'PriorDistribution':
        """Create uniform prior (no prior knowledge)"""
        return cls(
            distribution_type=PriorType.UNIFORM,
            mean=0.5,
            variance=0.25,
            confidence=0.0,
            source="uniform_uninformative",
            alpha=1.0,
            beta=1.0
        )
    
    @classmethod
    def create_precedent_prior(cls, success_rate: float, case_count: int) -> 'PriorDistribution':
        """Create prior based on legal precedents"""
        # Convert success rate to beta parameters
        alpha = success_rate * case_count + 1
        beta = (1 - success_rate) * case_count + 1
        
        # Calculate confidence based on case count
        confidence = min(0.9, case_count / 50)  # More cases = higher confidence
        
        return cls(
            distribution_type=PriorType.PRECEDENT_BASED,
            mean=success_rate,
            variance=success_rate * (1 - success_rate) / (case_count + 2),
            confidence=confidence,
            source=f"precedent_analysis_{case_count}_cases",
            alpha=alpha,
            beta=beta
        )
    
    def get_credible_interval(self, confidence_level: float = 0.95) -> ConfidenceInterval:
        """Get credible interval for prior distribution"""
        # For beta distribution, use approximate normal approximation
        if self.alpha + self.beta > 10:
            # Normal approximation
            mean = self.alpha / (self.alpha + self.beta)
            var = (self.alpha * self.beta) / ((self.alpha + self.beta)**2 * (self.alpha + self.beta + 1))
            std = math.sqrt(var)
            
            # Z-score for confidence level
            z = 1.96 if confidence_level == 0.95 else 2.576 if confidence_level == 0.99 else 1.645
            
            lower = max(0.0, mean - z * std)
            upper = min(1.0, mean + z * std)
        else:
            # Simple approximation for small samples
            margin = math.sqrt(self.variance) * 2
            lower = max(0.0, self.mean - margin)
            upper = min(1.0, self.mean + margin)
        
        return ConfidenceInterval(
            lower_bound=lower,
            upper_bound=upper,
            confidence_level=confidence_level
        )

@dataclass
class LikelihoodFunction:
    """Represents likelihood of evidence given hypothesis"""
    evidence_type: EvidenceType
    evidence_description: str
    likelihood_if_true: float    # P(Evidence | Hypothesis is true)
    likelihood_if_false: float   # P(Evidence | Hypothesis is false)
    evidence_quality: EvidenceQuality
    reliability: float           # Reliability of evidence source (0-1)
    
    # Metadata
    source: str = "unknown"
    timestamp: datetime = field(default_factory=datetime.now)
    
    def __post_init__(self):
        if not 0 <= self.likelihood_if_true <= 1:
            raise ValueError("Likelihood if true must be between 0 and 1")
        if not 0 <= self.likelihood_if_false <= 1:
            raise ValueError("Likelihood if false must be between 0 and 1")
        if not 0 <= self.reliability <= 1:
            raise ValueError("Reliability must be between 0 and 1")
    
    @property
    def likelihood_ratio(self) -> float:
        """Calculate likelihood ratio (Bayes factor)"""
        if self.likelihood_if_false == 0:
            return float('inf')
        return self.likelihood_if_true / self.likelihood_if_false
    
    @property
    def evidence_strength(self) -> str:
        """Classify evidence strength based on likelihood ratio"""
        lr = self.likelihood_ratio
        if lr > 100:
            return "DECISIVE"
        elif lr > 32:
            return "VERY_STRONG"
        elif lr > 10:
            return "STRONG"
        elif lr > 3:
            return "MODERATE"
        elif lr > 1:
            return "WEAK"
        elif lr == 1:
            return "NEUTRAL"
        else:
            return "CONTRADICTORY"
    
    def adjust_for_quality(self) -> 'LikelihoodFunction':
        """Adjust likelihood based on evidence quality"""
        quality_adjustments = {
            EvidenceQuality.EXCELLENT: 1.0,
            EvidenceQuality.GOOD: 0.9,
            EvidenceQuality.FAIR: 0.7,
            EvidenceQuality.POOR: 0.5,
            EvidenceQuality.UNRELIABLE: 0.3
        }
        
        adjustment = quality_adjustments[self.evidence_quality] * self.reliability
        
        # Adjust likelihoods toward 0.5 (neutral) based on quality
        adjusted_true = self.likelihood_if_true * adjustment + 0.5 * (1 - adjustment)
        adjusted_false = self.likelihood_if_false * adjustment + 0.5 * (1 - adjustment)
        
        return LikelihoodFunction(
            evidence_type=self.evidence_type,
            evidence_description=f"{self.evidence_description} (quality-adjusted)",
            likelihood_if_true=adjusted_true,
            likelihood_if_false=adjusted_false,
            evidence_quality=self.evidence_quality,
            reliability=self.reliability,
            source=self.source,
            timestamp=self.timestamp
        )

@dataclass
class BayesianUpdate:
    """Represents a single Bayesian update"""
    prior_probability: float
    likelihood_function: LikelihoodFunction
    posterior_probability: float
    bayes_factor: float
    evidence_impact: float       # How much the evidence changed the probability
    
    # Metadata
    update_timestamp: datetime = field(default_factory=datetime.now)
    hypothesis: str = "unknown"
    
    def generate_explanation(self) -> str:
        """Generate human-readable explanation of the update"""
        impact_desc = "strongly" if abs(self.evidence_impact) > 0.3 else "moderately" if abs(self.evidence_impact) > 0.1 else "slightly"
        direction = "increased" if self.evidence_impact > 0 else "decreased"
        
        explanation = f"Evidence '{self.likelihood_function.evidence_description}' "
        explanation += f"{impact_desc} {direction} confidence in '{self.hypothesis}' "
        explanation += f"from {self.prior_probability:.1%} to {self.posterior_probability:.1%} "
        explanation += f"(Bayes factor: {self.bayes_factor:.2f})"
        
        return explanation

class BayesianInferenceEngine:
    """Main Bayesian inference engine for legal decision making"""
    
    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self.logger = logging.getLogger(__name__)
        
        # History of updates
        self.update_history: List[BayesianUpdate] = []
        
        # Evidence quality thresholds
        self.min_evidence_quality = EvidenceQuality.POOR
        self.min_reliability = 0.3
        
        if verbose:
            self.logger.info("Bayesian Inference Engine initialized")
    
    def update_belief(self, 
                     prior: PriorDistribution,
                     evidence: LikelihoodFunction,
                     hypothesis: str = "legal_success") -> BayesianUpdate:
        """
        Perform single Bayesian update
        
        Args:
            prior: Prior probability distribution
            evidence: Evidence likelihood function
            hypothesis: Description of hypothesis being tested
            
        Returns:
            BayesianUpdate with results
        """
        # Validate evidence quality
        if evidence.evidence_quality.value == EvidenceQuality.UNRELIABLE.value and evidence.reliability < 0.3:
            self.logger.warning(f"Using unreliable evidence: {evidence.evidence_description}")
        
        # Adjust evidence for quality
        adjusted_evidence = evidence.adjust_for_quality()
        
        # Calculate posterior using Bayes' theorem
        # P(H|E) = P(E|H) * P(H) / P(E)
        # P(E) = P(E|H) * P(H) + P(E|¬H) * P(¬H)
        
        prior_prob = prior.mean
        likelihood_true = adjusted_evidence.likelihood_if_true
        likelihood_false = adjusted_evidence.likelihood_if_false
        
        # Calculate marginal probability of evidence
        marginal_prob = likelihood_true * prior_prob + likelihood_false * (1 - prior_prob)
        
        # Calculate posterior probability
        if marginal_prob == 0:
            posterior_prob = prior_prob  # No update if evidence is impossible
        else:
            posterior_prob = (likelihood_true * prior_prob) / marginal_prob
        
        # Calculate Bayes factor
        bayes_factor = adjusted_evidence.likelihood_ratio
        
        # Calculate evidence impact
        evidence_impact = posterior_prob - prior_prob
        
        # Create update record
        update = BayesianUpdate(
            prior_probability=prior_prob,
            likelihood_function=adjusted_evidence,
            posterior_probability=posterior_prob,
            bayes_factor=bayes_factor,
            evidence_impact=evidence_impact,
            hypothesis=hypothesis
        )
        
        # Store in history
        self.update_history.append(update)
        
        if self.verbose:
            self.logger.info(f"Bayesian update: {prior_prob:.1%} → {posterior_prob:.1%} "
                           f"(Bayes factor: {bayes_factor:.2f})")
        
        return update
    
    def sequential_update(self,
                         initial_prior: PriorDistribution,
                         evidence_list: List[LikelihoodFunction],
                         hypothesis: str = "legal_success") -> List[BayesianUpdate]:
        """
        Perform sequential Bayesian updates with multiple pieces of evidence
        
        Args:
            initial_prior: Initial prior distribution
            evidence_list: List of evidence likelihood functions
            hypothesis: Description of hypothesis being tested
            
        Returns:
            List of BayesianUpdate objects
        """
        updates = []
        current_prior = initial_prior
        
        for i, evidence in enumerate(evidence_list):
            # Perform update
            update = self.update_belief(current_prior, evidence, hypothesis)
            updates.append(update)
            
            # Update prior for next iteration
            current_prior = PriorDistribution(
                distribution_type=PriorType.INFORMATIVE,
                mean=update.posterior_probability,
                variance=current_prior.variance * 0.9,  # Reduce variance with more evidence
                confidence=min(0.95, current_prior.confidence + 0.1),
                source=f"posterior_after_update_{i+1}",
                alpha=current_prior.alpha + (1 if evidence.likelihood_if_true > 0.5 else 0),
                beta=current_prior.beta + (1 if evidence.likelihood_if_false > 0.5 else 0)
            )
        
        if self.verbose:
            initial_prob = initial_prior.mean
            final_prob = updates[-1].posterior_probability
            self.logger.info(f"Sequential update: {initial_prob:.1%} → {final_prob:.1%} "
                           f"after {len(evidence_list)} pieces of evidence")
        
        return updates
    
    def calculate_model_evidence(self,
                               prior: PriorDistribution,
                               likelihood_functions: List[LikelihoodFunction]) -> float:
        """
        Calculate model evidence (marginal likelihood) for model comparison
        
        Args:
            prior: Prior distribution
            likelihood_functions: List of likelihood functions
            
        Returns:
            Model evidence score
        """
        # Simplified model evidence calculation
        # In practice, this would require more sophisticated integration
        
        evidence_scores = []
        
        for likelihood in likelihood_functions:
            # Calculate evidence for this likelihood
            prior_prob = prior.mean
            likelihood_true = likelihood.likelihood_if_true
            likelihood_false = likelihood.likelihood_if_false
            
            # Marginal probability of evidence
            marginal_prob = likelihood_true * prior_prob + likelihood_false * (1 - prior_prob)
            evidence_scores.append(marginal_prob)
        
        # Combine evidence scores (geometric mean)
        if evidence_scores:
            model_evidence = math.prod(evidence_scores) ** (1 / len(evidence_scores))
        else:
            model_evidence = 0.5  # Neutral evidence
        
        return model_evidence
    
    def sensitivity_analysis(self,
                           base_prior: PriorDistribution,
                           evidence: LikelihoodFunction,
                           hypothesis: str = "legal_success") -> Dict[str, BayesianUpdate]:
        """
        Perform sensitivity analysis with different priors
        
        Args:
            base_prior: Base prior distribution
            evidence: Evidence for testing
            hypothesis: Hypothesis being tested
            
        Returns:
            Dictionary of sensitivity results
        """
        sensitivity_results = {}
        
        # Test different prior means
        test_priors = [0.1, 0.3, 0.5, 0.7, 0.9]
        
        for prior_mean in test_priors:
            test_prior = PriorDistribution(
                distribution_type=PriorType.INFORMATIVE,
                mean=prior_mean,
                variance=base_prior.variance,
                confidence=base_prior.confidence,
                source=f"sensitivity_test_{prior_mean}",
                alpha=base_prior.alpha,
                beta=base_prior.beta
            )
            
            update = self.update_belief(test_prior, evidence, hypothesis)
            sensitivity_results[f"prior_{prior_mean}"] = update
        
        return sensitivity_results
    
    def get_final_credible_interval(self, 
                                  confidence_level: float = 0.95) -> Optional[ConfidenceInterval]:
        """Get credible interval for final posterior"""
        if not self.update_history:
            return None
        
        final_posterior = self.update_history[-1].posterior_probability
        
        # Estimate posterior variance (simplified)
        # In practice, would track full posterior distribution
        posterior_variance = 0.1  # Simplified assumption
        
        return calculate_confidence_interval(
            final_posterior, 
            math.sqrt(posterior_variance),
            confidence_level
        )
    
    def generate_summary_report(self) -> str:
        """Generate summary report of all Bayesian updates"""
        if not self.update_history:
            return "No Bayesian updates performed."
        
        initial_prob = self.update_history[0].prior_probability
        final_prob = self.update_history[-1].posterior_probability
        total_change = final_prob - initial_prob
        
        report = f"Bayesian Analysis Summary\n"
        report += f"========================\n\n"
        report += f"Initial Probability: {initial_prob:.1%}\n"
        report += f"Final Probability: {final_prob:.1%}\n"
        report += f"Total Change: {total_change:+.1%}\n"
        report += f"Number of Updates: {len(self.update_history)}\n\n"
        
        report += "Evidence Impact Summary:\n"
        for i, update in enumerate(self.update_history, 1):
            impact_str = f"{update.evidence_impact:+.1%}"
            report += f"{i}. {update.likelihood_function.evidence_description}: {impact_str}\n"
        
        return report
    
    def clear_history(self) -> None:
        """Clear update history"""
        self.update_history.clear()
        if self.verbose:
            self.logger.info("Cleared Bayesian update history")

# Factory functions
def create_bayesian_engine(verbose: bool = False) -> BayesianInferenceEngine:
    """Factory function to create Bayesian inference engine"""
    return BayesianInferenceEngine(verbose=verbose)

def create_legal_prior(case_type: str, 
                      success_rate: Optional[float] = None,
                      case_count: Optional[int] = None) -> PriorDistribution:
    """
    Create appropriate prior for legal case type
    
    Args:
        case_type: Type of legal case
        success_rate: Historical success rate (if known)
        case_count: Number of historical cases (if known)
        
    Returns:
        Appropriate prior distribution
    """
    if success_rate is not None and case_count is not None:
        return PriorDistribution.create_precedent_prior(success_rate, case_count)
    
    # Default priors for different case types
    default_priors = {
        "tax_dispute": 0.4,      # Tax disputes often favor government
        "contract_dispute": 0.5,  # Neutral prior for contracts
        "property_dispute": 0.6,  # Property rights often protected
        "administrative_appeal": 0.3,  # Administrative decisions often upheld
        "criminal_defense": 0.2   # Criminal convictions are common
    }
    
    prior_mean = default_priors.get(case_type, 0.5)
    
    return PriorDistribution(
        distribution_type=PriorType.PRECEDENT_BASED,
        mean=prior_mean,
        variance=0.2,
        confidence=0.6,
        source=f"default_{case_type}_prior",
        alpha=prior_mean * 10 + 1,
        beta=(1 - prior_mean) * 10 + 1
    ) 