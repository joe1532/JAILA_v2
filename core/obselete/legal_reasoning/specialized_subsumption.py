"""
Phase 5B: Specialized Legal Subsumption System
Advanced juridical reasoning with rule templates and conditional logic
"""

from dataclasses import dataclass, field
from typing import Dict, List, Any, Callable, Optional, Tuple
from enum import Enum
import logging
from datetime import datetime

class SubsumptionResult(Enum):
    RULE_APPLIES = "rule_applies"
    RULE_NOT_APPLIES = "rule_not_applies"  
    INSUFFICIENT_BASIS = "insufficient_basis"
    NEEDS_MORE_FACTS = "needs_more_facts"

class ConditionOperator(Enum):
    AND = "and"
    OR = "or"
    NOT = "not"
    GREATER_THAN = "gt"
    LESS_THAN = "lt"
    EQUALS = "eq"

@dataclass
class ConditionalLogic:
    """Legal conditional reasoning pattern"""
    condition: str  # "work_abroad AND residence_abroad"
    conclusion: str # "potential_relief" 
    operator: ConditionOperator = ConditionOperator.AND
    confidence_weight: float = 1.0
    
    def evaluate(self, facts: Dict[str, Any]) -> Tuple[bool, float]:
        """Evaluate condition against facts"""
        # Parse condition and evaluate
        result = self._parse_and_evaluate(self.condition, facts)
        confidence = result * self.confidence_weight if result else 0.0
        return result, confidence
    
    def _parse_and_evaluate(self, condition: str, facts: Dict) -> bool:
        """Parse logical condition and evaluate against facts"""
        # Simple implementation - can be extended
        if " AND " in condition:
            parts = condition.split(" AND ")
            return all(self._evaluate_simple_condition(part.strip(), facts) for part in parts)
        elif " OR " in condition:
            parts = condition.split(" OR ")
            return any(self._evaluate_simple_condition(part.strip(), facts) for part in parts)
        else:
            return self._evaluate_simple_condition(condition, facts)
    
    def _evaluate_simple_condition(self, condition: str, facts: Dict) -> bool:
        """Evaluate simple condition like 'days_in_dk > 183'"""
        if " > " in condition:
            key, value = condition.split(" > ")
            return facts.get(key.strip(), 0) > float(value.strip())
        elif " < " in condition:
            key, value = condition.split(" < ")
            return facts.get(key.strip(), float('inf')) < float(value.strip())
        elif " = " in condition:
            key, value = condition.split(" = ")
            return facts.get(key.strip()) == value.strip()
        else:
            # Simple boolean check
            return bool(facts.get(condition, False))

@dataclass
class LegalRuleTemplate:
    """Template for specific legal rules with subsumption logic"""
    rule_id: str
    rule_name: str
    condition_patterns: List[ConditionalLogic]
    threshold_values: Dict[str, Any] = field(default_factory=dict)
    weight_matrix: Dict[str, float] = field(default_factory=dict)
    required_facts: List[str] = field(default_factory=list)
    legal_source: str = ""
    
    def get_missing_facts(self, available_facts: Dict) -> List[str]:
        """Return list of required facts not yet found"""
        return [fact for fact in self.required_facts if fact not in available_facts]
    
    def calculate_completeness(self, available_facts: Dict) -> float:
        """Calculate how complete our fact base is for this rule"""
        if not self.required_facts:
            return 1.0
        found = sum(1 for fact in self.required_facts if fact in available_facts)
        return found / len(self.required_facts)

@dataclass
class SubsumptionGoalTracker:
    """Track subsumption goals and research priorities"""
    rule_template: LegalRuleTemplate
    found_facts: Dict[str, Any] = field(default_factory=dict)
    confidence_by_element: Dict[str, float] = field(default_factory=dict)
    research_attempts: Dict[str, int] = field(default_factory=dict)
    
    def assess_completeness(self) -> SubsumptionResult:
        """Assess if we have sufficient basis for subsumption"""
        completeness = self.rule_template.calculate_completeness(self.found_facts)
        avg_confidence = sum(self.confidence_by_element.values()) / max(len(self.confidence_by_element), 1)
        
        if completeness >= 0.8 and avg_confidence >= 0.7:
            return SubsumptionResult.RULE_APPLIES
        elif completeness >= 0.6:
            return SubsumptionResult.INSUFFICIENT_BASIS
        else:
            return SubsumptionResult.NEEDS_MORE_FACTS
    
    def next_research_priority(self) -> Optional[str]:
        """Determine what fact to research next based on importance and attempts"""
        missing_facts = self.rule_template.get_missing_facts(self.found_facts)
        
        if not missing_facts:
            return None
        
        # Prioritize by weight and research attempts
        def priority_score(fact: str) -> float:
            weight = self.rule_template.weight_matrix.get(fact, 0.5)
            attempts = self.research_attempts.get(fact, 0)
            return weight * (1.0 / (attempts + 1))  # Diminishing returns
        
        return max(missing_facts, key=priority_score)
    
    def record_research_attempt(self, fact: str, found: bool, confidence: float = 0.0):
        """Record research attempt and results"""
        self.research_attempts[fact] = self.research_attempts.get(fact, 0) + 1
        
        if found:
            self.found_facts[fact] = True
            self.confidence_by_element[fact] = confidence

class LegalSemanticMapper:
    """Enhanced semantic mapping for legal concepts"""
    
    def __init__(self):
        self.legal_synonyms = {
            "183_dage": [
                "183 dage", "hundredeogtreogtres dage", "6 måneder", 
                "halvt år", "183 days", "mere end 6 måneder",
                "minimum 6 måneder", "mindst 183 dage"
            ],
            "bopael": [
                "bopæl", "hjemting", "residence", "domicil", 
                "skattemæssigt hjemsted", "fast bopæl", "hovedbopæl",
                "primær bopæl", "sædvanlig bopæl"
            ],
            "arbejde_danmark": [
                "arbejde i Danmark", "dansk arbejde", "pendling til Danmark",
                "dansk arbejdsgiver", "employment Denmark", "work in Denmark",
                "job i Danmark", "beskæftigelse Danmark"
            ],
            "skattepligt": [
                "skattepligtig", "skattesubjekt", "tax liable", "subject to tax",
                "fuldt skattepligtig", "begrænset skattepligtig", "tax obligation"
            ],
            "dobbeltbeskatning": [
                "dobbeltbeskatning", "double taxation", "DBO", 
                "dobbeltbeskatningsoverenskomst", "skattenedsættelse",
                "skattekredit", "lempelse"
            ]
        }
    
    def enhance_search_query(self, query: str) -> List[str]:
        """Expand search query with legal synonyms"""
        enhanced_queries = [query]
        
        for concept, synonyms in self.legal_synonyms.items():
            for synonym in synonyms:
                if synonym.lower() in query.lower():
                    # Add variations with other synonyms
                    for other_synonym in synonyms:
                        if other_synonym != synonym:
                            enhanced_query = query.lower().replace(synonym.lower(), other_synonym.lower())
                            enhanced_queries.append(enhanced_query)
        
        return list(set(enhanced_queries))  # Remove duplicates

class ConditionalSubsumption:
    """Advanced subsumption engine with conditional logic"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.semantic_mapper = LegalSemanticMapper()
        
        # Load predefined legal rule templates
        self.rule_templates = self._initialize_rule_templates()
    
    def _initialize_rule_templates(self) -> Dict[str, LegalRuleTemplate]:
        """Initialize predefined legal rule templates"""
        templates = {}
        
        # Ligningslovens § 33A template
        ll_33a = LegalRuleTemplate(
            rule_id="LL_33A",
            rule_name="Ligningslovens § 33A - Nedsættelse for arbejde i udlandet",
            condition_patterns=[
                ConditionalLogic(
                    condition="work_abroad AND residence_abroad",
                    conclusion="potential_relief_applicable",
                    confidence_weight=0.8
                ),
                ConditionalLogic(
                    condition="days_in_denmark > 183",
                    conclusion="relief_excluded",
                    confidence_weight=1.0
                ),
                ConditionalLogic(
                    condition="primary_work_abroad AND family_abroad",
                    conclusion="strong_relief_indication", 
                    confidence_weight=0.9
                ),
                ConditionalLogic(
                    condition="danish_employer AND commuting_daily",
                    conclusion="weak_relief_indication",
                    confidence_weight=0.4
                )
            ],
            threshold_values={
                "days_limit": 183,
                "min_confidence": 0.7,
                "min_weighted_score": 0.6
            },
            weight_matrix={
                "days_in_denmark": 0.4,
                "work_location": 0.25,
                "family_residence": 0.2,
                "tax_residence_abroad": 0.15
            },
            required_facts=[
                "days_in_denmark", "work_location", "family_residence",
                "tax_residence_abroad", "employer_location", "commuting_pattern"
            ],
            legal_source="Ligningslovens § 33A"
        )
        templates["LL_33A"] = ll_33a
        
        # Kildeskattelovens § 2 template  
        ksl_2 = LegalRuleTemplate(
            rule_id="KSL_2",
            rule_name="Kildeskattelovens § 2 - Begrænset skattepligt",
            condition_patterns=[
                ConditionalLogic(
                    condition="no_residence_denmark AND income_from_denmark",
                    conclusion="limited_tax_liability",
                    confidence_weight=0.9
                ),
                ConditionalLogic(
                    condition="stay_denmark > 183",
                    conclusion="extended_stay_taxation",
                    confidence_weight=1.0
                )
            ],
            threshold_values={"days_limit": 183},
            weight_matrix={
                "residence_status": 0.5,
                "income_source": 0.3,
                "stay_duration": 0.2
            },
            required_facts=[
                "residence_status", "income_source", "stay_duration"
            ],
            legal_source="Kildeskattelovens § 2"
        )
        templates["KSL_2"] = ksl_2
        
        return templates
    
    def evaluate_rule_application(self, facts: Dict[str, Any], rule_id: str) -> Tuple[SubsumptionResult, Dict[str, Any]]:
        """Evaluate specific rule application with detailed reasoning"""
        
        if rule_id not in self.rule_templates:
            return SubsumptionResult.INSUFFICIENT_BASIS, {"error": f"Unknown rule: {rule_id}"}
        
        rule = self.rule_templates[rule_id]
        goal_tracker = SubsumptionGoalTracker(rule)
        
        # Analyze available facts
        goal_tracker.found_facts = {k: v for k, v in facts.items() if k in rule.required_facts}
        
        # Evaluate each condition pattern
        condition_results = []
        total_confidence = 0.0
        
        for condition in rule.condition_patterns:
            result, confidence = condition.evaluate(facts)
            condition_results.append({
                "condition": condition.condition,
                "conclusion": condition.conclusion,
                "result": result,
                "confidence": confidence
            })
            total_confidence += confidence
        
        # Calculate weighted subsumption score
        weighted_score = self._calculate_weighted_score(facts, rule)
        
        # Determine final result
        completeness = rule.calculate_completeness(facts)
        avg_confidence = total_confidence / len(rule.condition_patterns) if rule.condition_patterns else 0
        
        if completeness >= 0.8 and avg_confidence >= rule.threshold_values.get("min_confidence", 0.7):
            if weighted_score >= rule.threshold_values.get("min_weighted_score", 0.6):
                final_result = SubsumptionResult.RULE_APPLIES
            else:
                final_result = SubsumptionResult.INSUFFICIENT_BASIS
        else:
            final_result = SubsumptionResult.NEEDS_MORE_FACTS
        
        reasoning_details = {
            "rule_id": rule_id,
            "rule_name": rule.rule_name,
            "completeness": completeness,
            "avg_confidence": avg_confidence,
            "weighted_score": weighted_score,
            "condition_results": condition_results,
            "missing_facts": rule.get_missing_facts(facts),
            "next_priority": goal_tracker.next_research_priority(),
            "legal_source": rule.legal_source,
            "threshold_analysis": {
                "days_limit_check": self._check_days_limit(facts, rule),
                "weight_distribution": self._analyze_weight_distribution(facts, rule)
            }
        }
        
        self.logger.info(f"Subsumption evaluation for {rule_id}: {final_result.value}")
        
        return final_result, reasoning_details
    
    def _calculate_weighted_score(self, facts: Dict, rule: LegalRuleTemplate) -> float:
        """Calculate weighted subsumption score"""
        total_weight = 0.0
        max_possible_weight = 0.0
        
        for fact_key, weight in rule.weight_matrix.items():
            max_possible_weight += weight
            if fact_key in facts:
                fact_value = facts[fact_key]
                
                # Normalize fact value to 0-1 range if needed
                if isinstance(fact_value, bool):
                    normalized_value = 1.0 if fact_value else 0.0
                elif isinstance(fact_value, (int, float)):
                    # For numeric values, assume they're already normalized or apply custom logic
                    if fact_key == "days_in_denmark":
                        # Special handling for days - inverse relationship for § 33A
                        normalized_value = max(0, 1.0 - (fact_value / 365))
                    else:
                        normalized_value = min(1.0, max(0.0, fact_value))
                else:
                    normalized_value = 0.5  # Default for unknown types
                
                total_weight += weight * normalized_value
        
        return total_weight / max_possible_weight if max_possible_weight > 0 else 0.0
    
    def _check_days_limit(self, facts: Dict, rule: LegalRuleTemplate) -> Dict[str, Any]:
        """Special handling for days limit checks (183-day rule)"""
        days_in_denmark = facts.get("days_in_denmark", 0)
        days_limit = rule.threshold_values.get("days_limit", 183)
        
        return {
            "days_in_denmark": days_in_denmark,
            "days_limit": days_limit,
            "exceeds_limit": days_in_denmark > days_limit,
            "remaining_days": max(0, days_limit - days_in_denmark),
            "limit_utilization": min(1.0, days_in_denmark / days_limit)
        }
    
    def _analyze_weight_distribution(self, facts: Dict, rule: LegalRuleTemplate) -> Dict[str, Any]:
        """Analyze how different factors contribute to the overall assessment"""
        analysis = {}
        
        for fact_key, weight in rule.weight_matrix.items():
            fact_present = fact_key in facts
            fact_value = facts.get(fact_key, 0)
            
            analysis[fact_key] = {
                "weight": weight,
                "present": fact_present,
                "value": fact_value,
                "contribution": weight * (fact_value if isinstance(fact_value, (int, float)) else (1.0 if fact_value else 0.0))
            }
        
        return analysis

def create_specialized_subsumption_system() -> ConditionalSubsumption:
    """Factory function for creating the specialized subsumption system"""
    return ConditionalSubsumption()

# Example usage and testing
if __name__ == "__main__":
    # Test case for Peter Jensen scenario
    subsumption_engine = create_specialized_subsumption_system()
    
    test_facts = {
        "days_in_denmark": 200,  # Over 183 limit
        "work_location": "Sweden",
        "family_residence": "Sweden", 
        "tax_residence_abroad": True,
        "employer_location": "Denmark",
        "commuting_pattern": "daily"
    }
    
    result, details = subsumption_engine.evaluate_rule_application(test_facts, "LL_33A")
    
    print(f"Subsumption Result: {result.value}")
    print(f"Completeness: {details['completeness']:.2f}")
    print(f"Weighted Score: {details['weighted_score']:.2f}")
    print(f"Missing Facts: {details['missing_facts']}") 