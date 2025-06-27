#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EVALUATION PROMPTS SYSTEM - Implementering af evaluering med prompts

Implementerer brugerens forslag:
1. Evalueringsprompts som "Is this answer complete and accurate based on the source documents?"
2. RAGAs QA-metrik (Precision/Recall/F1 pr. subquery)
"""

import json
import time
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime
import re
from collections import defaultdict

@dataclass
class RAGASMetrics:
    """RAGAs QA-metrics for sub-queries"""
    precision: float  # Relevant retrieved items / Total retrieved items
    recall: float     # Relevant retrieved items / Total relevant items  
    f1_score: float   # Harmonic mean of precision and recall
    context_precision: float  # How precise is the retrieved context
    context_recall: float     # How much of relevant context was retrieved
    faithfulness: float       # How faithful is the answer to retrieved context
    answer_relevancy: float   # How relevant is the answer to the question
    
    def overall_score(self) -> float:
        """Calculate overall RAGAs score"""
        return (self.precision + self.recall + self.f1_score + 
                self.context_precision + self.context_recall + 
                self.faithfulness + self.answer_relevancy) / 7.0

@dataclass
class EvaluationPrompt:
    """Structure for evaluation prompts"""
    prompt_type: str  # "completeness", "accuracy", "relevance", "faithfulness"
    prompt_text: str
    expected_response_format: str
    scoring_scale: str

@dataclass
class PromptEvaluationResult:
    """Result from prompt-based evaluation"""
    prompt_type: str
    question: str
    answer: str
    source_documents: List[str]
    evaluation_response: str
    score: float  # 0-1 scale
    reasoning: str
    confidence: float

class EvaluationPromptsSystem:
    """
    Avanceret evalueringssystem med prompts og RAGAs metrics
    """
    
    def __init__(self):
        self.evaluation_prompts = self._create_evaluation_prompts()
        self.evaluation_history: List[Dict] = []
        
    def _create_evaluation_prompts(self) -> Dict[str, EvaluationPrompt]:
        """Create standardized evaluation prompts"""
        
        prompts = {
            "completeness": EvaluationPrompt(
                prompt_type="completeness",
                prompt_text="""
Du er en juridisk ekspert der evaluerer kvaliteten af AI-genererede svar.

SPØRGSMÅL: {question}

GENERERET SVAR: {answer}

KILDEDOKUMENTER: {source_documents}

EVALUERINGSOPGAVE:
Vurder om det genererede svar er KOMPLET baseret på kildedokumenterne.

Specifikt vurder:
1. Dækker svaret alle relevante aspekter af spørgsmålet?
2. Er alle vigtige informationer fra kildedokumenterne inkluderet?
3. Mangler der væsentlige juridiske pointer?
4. Er svaret tilstrækkeligt detaljeret for spørgsmålets kompleksitet?

Besvar med:
SCORE: [0-10 hvor 10 = fuldstændig komplet]
BEGRUNDELSE: [Detaljeret forklaring på score]
MANGLENDE_ELEMENTER: [Liste af hvad der mangler, hvis noget]
                """,
                expected_response_format="SCORE: X\nBEGRUNDELSE: ...\nMANGLENDE_ELEMENTER: ...",
                scoring_scale="0-10 scale where 10 = completely comprehensive"
            ),
            
            "accuracy": EvaluationPrompt(
                prompt_type="accuracy", 
                prompt_text="""
Du er en juridisk ekspert der evaluerer nøjagtigheden af AI-genererede svar.

SPØRGSMÅL: {question}

GENERERET SVAR: {answer}

KILDEDOKUMENTER: {source_documents}

EVALUERINGSOPGAVE:
Vurder om det genererede svar er NØJAGTIGT baseret på kildedokumenterne.

Specifikt vurder:
1. Er alle faktuelle påstande korrekte?
2. Er lovhenvisninger præcise og korrekte?
3. Er juridiske definitioner anvendt korrekt?
4. Er der fejl, unøjagtigheder eller misforståelser?

Besvar med:
SCORE: [0-10 hvor 10 = fuldstændig nøjagtigt]
BEGRUNDELSE: [Detaljeret forklaring på score]
FEJL_IDENTIFICERET: [Liste af konkrete fejl, hvis nogle]
                """,
                expected_response_format="SCORE: X\nBEGRUNDELSE: ...\nFEJL_IDENTIFICERET: ...",
                scoring_scale="0-10 scale where 10 = completely accurate"
            ),
            
            "faithfulness": EvaluationPrompt(
                prompt_type="faithfulness",
                prompt_text="""
Du er en juridisk ekspert der evaluerer troværdigheden af AI-genererede svar.

SPØRGSMÅL: {question}

GENERERET SVAR: {answer}

KILDEDOKUMENTER: {source_documents}

EVALUERINGSOPGAVE:
Vurder om det genererede svar er TROVÆRDIGT baseret UDELUKKENDE på kildedokumenterne.

Specifikt vurder:
1. Er svaret baseret på informationer fra kildedokumenterne?
2. Tilføjer svaret information som ikke findes i kilderne?
3. Er der hallucination eller opdigtet indhold?
4. Kan alle påstande i svaret spores tilbage til kilderne?

Besvar med:
SCORE: [0-10 hvor 10 = fuldstændig troværdigt til kilder]
BEGRUNDELSE: [Detaljeret forklaring på score]
IKKE_UNDERSTØTTET: [Påstande der ikke er understøttet af kilder]
                """,
                expected_response_format="SCORE: X\nBEGRUNDELSE: ...\nIKKE_UNDERSTØTTET: ...",
                scoring_scale="0-10 scale where 10 = completely faithful to sources"
            ),
            
            "relevance": EvaluationPrompt(
                prompt_type="relevance",
                prompt_text="""
Du er en juridisk ekspert der evaluerer relevansen af AI-genererede svar.

SPØRGSMÅL: {question}

GENERERET SVAR: {answer}

EVALUERINGSOPGAVE:
Vurder om det genererede svar er RELEVANT for det stillede spørgsmål.

Specifikt vurder:
1. Svarer teksten direkte på det stillede spørgsmål?
2. Er informationen relevant for spørgerens behov?
3. Er der irrelevant information eller afsporing?
4. Er svarets fokus og vinkling passende?

Besvar med:
SCORE: [0-10 hvor 10 = fuldstændig relevant]
BEGRUNDELSE: [Detaljeret forklaring på score]
IRRELEVANT_INDHOLD: [Dele af svaret der er irrelevante]
                """,
                expected_response_format="SCORE: X\nBEGRUNDELSE: ...\nIRRELEVANT_INDHOLD: ...",
                scoring_scale="0-10 scale where 10 = completely relevant"
            )
        }
        
        return prompts
    
    def evaluate_with_prompts(self, 
                            question: str,
                            answer: str, 
                            source_documents: List[str],
                            llm_evaluator_function=None) -> Dict[str, PromptEvaluationResult]:
        """
        Evaluate answer using prompt-based evaluation
        """
        
        results = {}
        
        for prompt_type, eval_prompt in self.evaluation_prompts.items():
            
            # Format the prompt
            formatted_prompt = eval_prompt.prompt_text.format(
                question=question,
                answer=answer,
                source_documents="\n".join(source_documents)
            )
            
            # Get evaluation (simulate LLM call if no evaluator provided)
            if llm_evaluator_function:
                eval_response = llm_evaluator_function(formatted_prompt)
            else:
                eval_response = self._simulate_evaluation_response(prompt_type, answer)
            
            # Parse the response
            parsed_result = self._parse_evaluation_response(eval_response, prompt_type)
            
            result = PromptEvaluationResult(
                prompt_type=prompt_type,
                question=question,
                answer=answer,
                source_documents=source_documents,
                evaluation_response=eval_response,
                score=parsed_result['score'],
                reasoning=parsed_result['reasoning'],
                confidence=parsed_result.get('confidence', 0.8)
            )
            
            results[prompt_type] = result
        
        return results
    
    def calculate_ragas_metrics(self,
                               question: str,
                               answer: str,
                               retrieved_contexts: List[str],
                               ground_truth_contexts: List[str] = None,
                               ground_truth_answer: str = None) -> RAGASMetrics:
        """
        Calculate RAGAs metrics for sub-query evaluation
        """
        
        # Simulate RAGAs calculations (in real implementation these would be more sophisticated)
        
        # Context Precision: How many retrieved contexts are relevant
        relevant_retrieved = self._count_relevant_contexts(retrieved_contexts, question)
        context_precision = relevant_retrieved / len(retrieved_contexts) if retrieved_contexts else 0.0
        
        # Context Recall: How many relevant contexts were retrieved
        if ground_truth_contexts:
            relevant_in_ground_truth = len(ground_truth_contexts)
            context_recall = relevant_retrieved / relevant_in_ground_truth if relevant_in_ground_truth > 0 else 0.0
        else:
            context_recall = 0.8  # Simulated
        
        # Answer faithfulness: How faithful is answer to retrieved contexts
        faithfulness = self._calculate_faithfulness(answer, retrieved_contexts)
        
        # Answer relevancy: How relevant is answer to question  
        answer_relevancy = self._calculate_answer_relevancy(answer, question)
        
        # Standard Precision/Recall for retrieval
        if ground_truth_contexts:
            precision = self._calculate_retrieval_precision(retrieved_contexts, ground_truth_contexts)
            recall = self._calculate_retrieval_recall(retrieved_contexts, ground_truth_contexts)
        else:
            precision = context_precision  # Fallback
            recall = context_recall  # Fallback
        
        # F1 Score
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        return RAGASMetrics(
            precision=precision,
            recall=recall,
            f1_score=f1_score,
            context_precision=context_precision,
            context_recall=context_recall,
            faithfulness=faithfulness,
            answer_relevancy=answer_relevancy
        )
    
    def evaluate_sub_queries_with_ragas(self,
                                      main_question: str,
                                      sub_questions: List[str],
                                      sub_answers: List[str], 
                                      sub_contexts: List[List[str]]) -> List[Dict[str, Any]]:
        """
        Evaluate each sub-query with RAGAs metrics
        """
        
        sub_evaluations = []
        
        for i, (sub_q, sub_a, contexts) in enumerate(zip(sub_questions, sub_answers, sub_contexts)):
            
            # Calculate RAGAs metrics for this sub-query
            ragas_metrics = self.calculate_ragas_metrics(
                question=sub_q,
                answer=sub_a,
                retrieved_contexts=contexts
            )
            
            # Evaluate with prompts
            prompt_evaluations = self.evaluate_with_prompts(
                question=sub_q,
                answer=sub_a,
                source_documents=contexts
            )
            
            sub_evaluation = {
                "sub_question_index": i,
                "sub_question": sub_q,
                "sub_answer": sub_a,
                "ragas_metrics": ragas_metrics,
                "prompt_evaluations": prompt_evaluations,
                "overall_score": self._calculate_overall_sub_score(ragas_metrics, prompt_evaluations)
            }
            
            sub_evaluations.append(sub_evaluation)
        
        return sub_evaluations
    
    def _simulate_evaluation_response(self, prompt_type: str, answer: str) -> str:
        """Simulate LLM evaluation response"""
        
        # Simulate realistic evaluation responses
        if prompt_type == "completeness":
            if len(answer.split()) > 50:
                return "SCORE: 8\nBEGRUNDELSE: Svaret dækker de fleste aspekter godt, men mangler praktiske eksempler\nMANGLENDE_ELEMENTER: Konkrete eksempler på anvendelse"
            else:
                return "SCORE: 6\nBEGRUNDELSE: Svaret er kort og mangler dybde\nMANGLENDE_ELEMENTER: Mere detaljeret forklaring, eksempler"
                
        elif prompt_type == "accuracy":
            law_refs = len(re.findall(r'(LL|ABL|KSL)\s*§\s*\d+', answer))
            if law_refs >= 2:
                return "SCORE: 9\nBEGRUNDELSE: Korrekte lovhenvisninger og præcise definitioner\nFEJL_IDENTIFICERET: Ingen større fejl identificeret"
            else:
                return "SCORE: 7\nBEGRUNDELSE: Generelt korrekt men mangler specificitet\nFEJL_IDENTIFICERET: Manglende lovhenvisninger"
                
        elif prompt_type == "faithfulness":
            return "SCORE: 8\nBEGRUNDELSE: Svaret er baseret på kilderne med minimal tilføjelse\nIKKE_UNDERSTØTTET: Mindre generaliseringer"
            
        elif prompt_type == "relevance":
            return "SCORE: 9\nBEGRUNDELSE: Svaret adresserer direkte spørgsmålet\nIRRELEVANT_INDHOLD: Ingen væsentlig irrelevans"
    
    def _parse_evaluation_response(self, response: str, prompt_type: str) -> Dict[str, Any]:
        """Parse LLM evaluation response"""
        
        score_match = re.search(r'SCORE:\s*(\d+)', response)
        score = int(score_match.group(1)) / 10.0 if score_match else 0.5
        
        reasoning_match = re.search(r'BEGRUNDELSE:\s*([^\n]+)', response)
        reasoning = reasoning_match.group(1) if reasoning_match else "No reasoning provided"
        
        return {
            "score": score,
            "reasoning": reasoning,
            "confidence": 0.8
        }
    
    def _count_relevant_contexts(self, contexts: List[str], question: str) -> int:
        """Count relevant contexts (simplified)"""
        relevant_count = 0
        question_lower = question.lower()
        
        for context in contexts:
            context_lower = context.lower()
            # Simple relevance check - could be much more sophisticated
            if any(keyword in context_lower for keyword in ["§", "stk", "lov", "regel"]):
                if any(word in context_lower for word in question_lower.split()):
                    relevant_count += 1
        
        return relevant_count
    
    def _calculate_faithfulness(self, answer: str, contexts: List[str]) -> float:
        """Calculate faithfulness score"""
        if not contexts:
            return 0.0
        
        # Simple faithfulness calculation
        answer_words = set(answer.lower().split())
        context_words = set()
        for context in contexts:
            context_words.update(context.lower().split())
        
        overlap = len(answer_words.intersection(context_words))
        faithfulness = overlap / len(answer_words) if answer_words else 0.0
        
        return min(faithfulness, 1.0)
    
    def _calculate_answer_relevancy(self, answer: str, question: str) -> float:
        """Calculate answer relevancy score"""
        
        answer_words = set(answer.lower().split())
        question_words = set(question.lower().split())
        
        # Remove common stop words for better relevancy
        stop_words = {"er", "og", "i", "af", "til", "for", "på", "med", "som", "det", "en", "et"}
        answer_words -= stop_words
        question_words -= stop_words
        
        overlap = len(answer_words.intersection(question_words))
        relevancy = overlap / len(question_words) if question_words else 0.0
        
        return min(relevancy, 1.0)
    
    def _calculate_retrieval_precision(self, retrieved: List[str], ground_truth: List[str]) -> float:
        """Calculate retrieval precision"""
        if not retrieved:
            return 0.0
        
        relevant_retrieved = 0
        for item in retrieved:
            if any(item in gt for gt in ground_truth):
                relevant_retrieved += 1
        
        return relevant_retrieved / len(retrieved)
    
    def _calculate_retrieval_recall(self, retrieved: List[str], ground_truth: List[str]) -> float:
        """Calculate retrieval recall"""
        if not ground_truth:
            return 0.0
        
        relevant_retrieved = 0
        for gt in ground_truth:
            if any(gt in item for item in retrieved):
                relevant_retrieved += 1
        
        return relevant_retrieved / len(ground_truth)
    
    def _calculate_overall_sub_score(self, ragas_metrics: RAGASMetrics, 
                                   prompt_evaluations: Dict[str, PromptEvaluationResult]) -> float:
        """Calculate overall score for sub-query"""
        
        ragas_score = ragas_metrics.overall_score()
        prompt_score = sum(eval_result.score for eval_result in prompt_evaluations.values()) / len(prompt_evaluations)
        
        # Weighted combination
        overall_score = 0.6 * ragas_score + 0.4 * prompt_score
        
        return overall_score
    
    def generate_comprehensive_evaluation_report(self, 
                                               main_question: str,
                                               sub_evaluations: List[Dict[str, Any]]) -> str:
        """Generate comprehensive evaluation report"""
        
        # Calculate aggregate metrics
        total_sub_questions = len(sub_evaluations)
        avg_ragas_score = sum(eval_data['ragas_metrics'].overall_score() for eval_data in sub_evaluations) / total_sub_questions
        avg_prompt_score = sum(eval_data['overall_score'] for eval_data in sub_evaluations) / total_sub_questions
        
        report = f"""
# 📊 COMPREHENSIVE EVALUATION REPORT WITH RAGAs & PROMPTS

**Main Question:** {main_question}
**Evaluation Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
**Total Sub-Questions:** {total_sub_questions}

## 🎯 AGGREGATE METRICS

| Metric Category | Average Score | Grade |
|-----------------|---------------|-------|
| **RAGAs Metrics** | {avg_ragas_score:.3f} | {'A' if avg_ragas_score >= 0.8 else 'B' if avg_ragas_score >= 0.7 else 'C'} |
| **Prompt Evaluations** | {avg_prompt_score:.3f} | {'A' if avg_prompt_score >= 0.8 else 'B' if avg_prompt_score >= 0.7 else 'C'} |
| **Overall Quality** | {(avg_ragas_score + avg_prompt_score) / 2:.3f} | {'A' if (avg_ragas_score + avg_prompt_score) / 2 >= 0.8 else 'B' if (avg_ragas_score + avg_prompt_score) / 2 >= 0.7 else 'C'} |

## 📈 DETAILED SUB-QUESTION ANALYSIS
"""
        
        for i, sub_eval in enumerate(sub_evaluations, 1):
            ragas = sub_eval['ragas_metrics']
            prompts = sub_eval['prompt_evaluations']
            
            report += f"""
### Sub-Question {i}: {sub_eval['sub_question']}

#### RAGAs Metrics:
- **Precision:** {ragas.precision:.3f}
- **Recall:** {ragas.recall:.3f}  
- **F1-Score:** {ragas.f1_score:.3f}
- **Context Precision:** {ragas.context_precision:.3f}
- **Context Recall:** {ragas.context_recall:.3f}
- **Faithfulness:** {ragas.faithfulness:.3f}
- **Answer Relevancy:** {ragas.answer_relevancy:.3f}

#### Prompt Evaluations:
"""
            
            for prompt_type, prompt_result in prompts.items():
                report += f"- **{prompt_type.title()}:** {prompt_result.score:.3f} - {prompt_result.reasoning}\n"
            
            report += f"\n**Overall Sub-Score:** {sub_eval['overall_score']:.3f}\n"
        
        # Recommendations
        report += """
## 💡 RECOMMENDATIONS

"""
        
        if avg_ragas_score < 0.7:
            report += "- 🔍 **Improve Retrieval:** RAGAs scores indicate retrieval quality issues\n"
        
        if avg_prompt_score < 0.7:
            report += "- 📝 **Enhance Answer Quality:** Prompt evaluations show content quality issues\n"
        
        # Best performing sub-question
        best_sub = max(sub_evaluations, key=lambda x: x['overall_score'])
        report += f"- ⭐ **Best Performing Sub-Question:** '{best_sub['sub_question']}' (Score: {best_sub['overall_score']:.3f})\n"
        
        # Worst performing sub-question  
        worst_sub = min(sub_evaluations, key=lambda x: x['overall_score'])
        report += f"- ⚠️ **Needs Improvement:** '{worst_sub['sub_question']}' (Score: {worst_sub['overall_score']:.3f})\n"
        
        report += f"""
---
*Generated by Evaluation Prompts System with RAGAs Integration*
        """
        
        return report.strip()

def demo_evaluation_prompts_system():
    """Demo of the evaluation prompts system"""
    
    print("🧪 EVALUATION PROMPTS SYSTEM DEMO")
    print("=" * 60)
    
    # Create evaluator
    evaluator = EvaluationPromptsSystem()
    
    # Mock data for demo
    main_question = "Sammenhæng mellem ABL og LL ved maskeret udbytte"
    sub_questions = [
        "Hvad er hovedprincipperne i ABL § 19?",
        "Hvordan fungerer LL § 16 A ved maskeret udbytte?",
        "Hvordan interagerer ABL og LL i praksis?"
    ]
    sub_answers = [
        "ABL § 19 regulerer beskatning af aktionærer ved udlodning. Bestemmelsen fastlægger at maskeret udbytte skal beskattes som almindelig indkomst.",
        "LL § 16 A definerer maskeret udbytte som fordele ydet til aktionærer uden modydelse. Dette omfatter både direkte og indirekte fordele.",
        "I praksis koordineres ABL og LL så der ikke sker dobbeltbeskatning. ABL § 19 og LL § 16 A anvendes sammen for komplet regulering."
    ]
    sub_contexts = [
        ["ABL § 19 tekst...", "Praksis om aktionærbeskatning..."],
        ["LL § 16 A definition...", "Retspraksis om maskeret udbytte..."],
        ["Koordinationsregler...", "Praksis om samspil..."]
    ]
    
    # Run evaluation
    sub_evaluations = evaluator.evaluate_sub_queries_with_ragas(
        main_question=main_question,
        sub_questions=sub_questions,
        sub_answers=sub_answers,
        sub_contexts=sub_contexts
    )
    
    # Generate comprehensive report
    report = evaluator.generate_comprehensive_evaluation_report(
        main_question=main_question,
        sub_evaluations=sub_evaluations
    )
    
    print(report)
    
    return sub_evaluations

if __name__ == "__main__":
    demo_evaluation_prompts_system() 