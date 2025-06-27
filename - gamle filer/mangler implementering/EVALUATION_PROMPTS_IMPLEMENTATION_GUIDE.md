# 🚀 EVALUATION PROMPTS IMPLEMENTATION GUIDE

**Implementation af brugerens forslag: Evalueringsprompts og RAGAs QA-metrik**  
**Implementeret:** 4. juni 2025  

---

## 📋 **HVAD ER IMPLEMENTERET**

✅ **Evalueringsprompts i stil med "Is this answer complete and accurate based on the source documents?"**  
✅ **RAGAs QA-metrik (Precision/Recall/F1 pr. subquery)**  
✅ **Integration med eksisterende Query Decomposition system**  
✅ **Comprehensive evaluation reports**  

---

## 🎯 **SYSTEM OVERVIEW**

### **Evaluation Prompts System**

```python
# 4 typer evalueringsprompts:
1. COMPLETENESS: "Dækker svaret alle relevante aspekter?"
2. ACCURACY: "Er alle faktuelle påstande korrekte?"
3. FAITHFULNESS: "Er svaret troværdigt baseret på kilder?"
4. RELEVANCE: "Svarer teksten direkte på spørgsmålet?"
```

### **RAGAs Metrics per Sub-Query**

```python
# 7 RAGAs metrics beregnet for hver sub-query:
1. PRECISION: Relevant retrieved / Total retrieved
2. RECALL: Relevant retrieved / Total relevant
3. F1-SCORE: Harmonic mean af precision og recall
4. CONTEXT_PRECISION: Hvor præcis er retrieved context
5. CONTEXT_RECALL: Hvor meget relevant context blev retrieved
6. FAITHFULNESS: Hvor tro er answer til retrieved context
7. ANSWER_RELEVANCY: Hvor relevant er answer til question
```

---

## 🚀 **SÅDAN BRUGER DU DET**

### **Step 1: Basic Usage**

```python
from evaluation_prompts_system import EvaluationPromptsSystem

# Initialize evaluator
evaluator = EvaluationPromptsSystem()

# Evaluate a single answer
question = "Hvad er ABL § 19?"
answer = "ABL § 19 regulerer beskatning af aktionærer..."
source_docs = ["ABL § 19 tekst...", "Praksis om § 19..."]

# Get prompt-based evaluation
prompt_results = evaluator.evaluate_with_prompts(
    question=question,
    answer=answer,
    source_documents=source_docs
)

print(f"Completeness: {prompt_results['completeness'].score:.3f}")
print(f"Accuracy: {prompt_results['accuracy'].score:.3f}")
```

### **Step 2: RAGAs Metrics for Sub-Queries**

```python
# Calculate RAGAs metrics for a sub-query
ragas_metrics = evaluator.calculate_ragas_metrics(
    question="Hvad er ABL § 19?",
    answer="ABL § 19 regulerer...",
    retrieved_contexts=["Context 1", "Context 2"]
)

print(f"Precision: {ragas_metrics.precision:.3f}")
print(f"Recall: {ragas_metrics.recall:.3f}")
print(f"F1-Score: {ragas_metrics.f1_score:.3f}")
print(f"Overall RAGAs Score: {ragas_metrics.overall_score():.3f}")
```

### **Step 3: Complete Sub-Query Evaluation**

```python
# Evaluate all sub-queries with both prompts and RAGAs
sub_evaluations = evaluator.evaluate_sub_queries_with_ragas(
    main_question="Sammenhæng mellem ABL og LL?",
    sub_questions=["Hvad er ABL?", "Hvad er LL?"],
    sub_answers=["ABL regulerer...", "LL regulerer..."],
    sub_contexts=[["ABL context"], ["LL context"]]
)

# Generate comprehensive report
report = evaluator.generate_comprehensive_evaluation_report(
    main_question="Sammenhæng mellem ABL og LL?",
    sub_evaluations=sub_evaluations
)

print(report)
```

---

## 🔄 **INTEGRATION MED QUERY DECOMPOSITION**

### **Full Integration Example**

```python
from integrated_evaluation_demo import IntegratedEvaluationSystem

# Initialize integrated system
integrated = IntegratedEvaluationSystem()

# Process and evaluate in one go
result = integrated.process_and_evaluate_question(
    "Sammenhæng mellem ABL § 19 og LL § 16 A ved maskeret udbytte"
)

# Get comprehensive evaluation
print(result['evaluation_report'])
print(f"Overall quality: {result['summary']['average_scores']}")
```

### **Production Integration**

```python
# Add to your existing RAG pipeline:

class EnhancedRAGPipeline:
    def __init__(self):
        self.rag = MultihopJuridiskRAG()
        self.evaluator = EvaluationPromptsSystem()
    
    def ask_with_evaluation(self, question: str):
        # Process question
        rag_result = self.rag.ask(question)
        
        # Extract components
        answer = rag_result['answer']
        decomposition = rag_result.get('decomposition', {})
        
        # Evaluate if decomposition was used
        if decomposition:
            evaluation = self.evaluator.evaluate_sub_queries_with_ragas(
                main_question=question,
                sub_questions=decomposition['sub_questions'],
                sub_answers=decomposition['sub_answers'],
                sub_contexts=decomposition.get('sub_contexts', [])
            )
        else:
            # Direct evaluation
            evaluation = self.evaluator.evaluate_with_prompts(
                question=question,
                answer=answer,
                source_documents=rag_result.get('contexts', [])
            )
        
        return {
            'answer': answer,
            'rag_result': rag_result,
            'evaluation': evaluation,
            'quality_metrics': self._extract_quality_metrics(evaluation)
        }
```

---

## 📊 **EVALUATION REPORT FORMAT**

### **Eksempel Output**

```markdown
# 📊 COMPREHENSIVE EVALUATION REPORT WITH RAGAs & PROMPTS

**Main Question:** Sammenhæng mellem ABL og LL ved maskeret udbytte
**Total Sub-Questions:** 3

## 🎯 AGGREGATE METRICS

| Metric Category | Average Score | Grade |
|-----------------|---------------|-------|
| **RAGAs Metrics** | 0.468 | C |
| **Prompt Evaluations** | 0.588 | C |
| **Overall Quality** | 0.528 | C |

## 📈 DETAILED SUB-QUESTION ANALYSIS

### Sub-Question 1: Hvad er hovedprincipperne i ABL § 19?

#### RAGAs Metrics:
- **Precision:** 0.500
- **Recall:** 0.800
- **F1-Score:** 0.615
- **Faithfulness:** 0.158

#### Prompt Evaluations:
- **Completeness:** 0.600 - Svaret er kort og mangler dybde
- **Accuracy:** 0.700 - Generelt korrekt men mangler specificitet

**Overall Sub-Score:** 0.623

## 💡 RECOMMENDATIONS
- 🔍 **Improve Retrieval:** RAGAs scores indicate retrieval quality issues
- 📝 **Enhance Answer Quality:** Prompt evaluations show content quality issues
```

---

## 🔧 **CUSTOMIZATION OPTIONS**

### **Custom Evaluation Prompts**

```python
# Tilpas evaluation prompts til dit domæne
custom_prompts = {
    "legal_accuracy": EvaluationPrompt(
        prompt_type="legal_accuracy",
        prompt_text="""
Du er en juridisk ekspert. Evaluer om svaret er juridisk korrekt.

SPØRGSMÅL: {question}
SVAR: {answer}
KILDER: {source_documents}

Specifikt vurder:
1. Er lovhenvisninger korrekte?
2. Er juridiske definitioner anvendt korrekt?
3. Er der fejl i juridisk ræsonnement?

SCORE: [0-10]
BEGRUNDELSE: [Forklaring]
        """,
        expected_response_format="SCORE: X\nBEGRUNDELSE: ...",
        scoring_scale="0-10 legal accuracy scale"
    )
}

evaluator.evaluation_prompts.update(custom_prompts)
```

### **Custom RAGAs Weights**

```python
# Tilpas vægtning af RAGAs metrics
def custom_overall_score(ragas_metrics):
    return (
        0.3 * ragas_metrics.precision +
        0.3 * ragas_metrics.recall +
        0.2 * ragas_metrics.faithfulness +
        0.2 * ragas_metrics.answer_relevancy
    )
```

---

## 📈 **QUALITY CONTROL & MONITORING**

### **Automated Quality Thresholds**

```python
def quality_control_check(evaluation_result):
    """Automatic quality control checks"""
    
    alerts = []
    
    # Check RAGAs thresholds
    for sub_eval in evaluation_result['sub_evaluations']:
        ragas = sub_eval['ragas_metrics']
        
        if ragas.precision < 0.7:
            alerts.append(f"Low precision in sub-question: {sub_eval['sub_question']}")
        
        if ragas.faithfulness < 0.6:
            alerts.append(f"Low faithfulness in sub-question: {sub_eval['sub_question']}")
    
    # Check prompt evaluation thresholds
    for sub_eval in evaluation_result['sub_evaluations']:
        prompts = sub_eval['prompt_evaluations']
        
        if prompts['completeness'].score < 0.6:
            alerts.append(f"Incomplete answer in sub-question: {sub_eval['sub_question']}")
        
        if prompts['accuracy'].score < 0.7:
            alerts.append(f"Accuracy issues in sub-question: {sub_eval['sub_question']}")
    
    return alerts

# Usage
alerts = quality_control_check(evaluation_result)
if alerts:
    print("🚨 QUALITY ALERTS:")
    for alert in alerts:
        print(f"   - {alert}")
```

### **Performance Tracking**

```python
class EvaluationTracker:
    def __init__(self):
        self.evaluation_history = []
    
    def track_evaluation(self, question, evaluation_result):
        """Track evaluation results over time"""
        
        entry = {
            'timestamp': datetime.now(),
            'question': question,
            'avg_ragas_score': self._calculate_avg_ragas(evaluation_result),
            'avg_prompt_score': self._calculate_avg_prompts(evaluation_result),
            'decomposition_used': len(evaluation_result.get('sub_evaluations', [])) > 0
        }
        
        self.evaluation_history.append(entry)
    
    def get_quality_trends(self):
        """Analyze quality trends over time"""
        
        if len(self.evaluation_history) < 2:
            return "Insufficient data for trend analysis"
        
        recent = self.evaluation_history[-10:]  # Last 10 evaluations
        older = self.evaluation_history[-20:-10]  # Previous 10
        
        recent_avg = sum(e['avg_ragas_score'] for e in recent) / len(recent)
        older_avg = sum(e['avg_ragas_score'] for e in older) / len(older)
        
        trend = "improving" if recent_avg > older_avg else "declining"
        change = abs(recent_avg - older_avg)
        
        return f"Quality trend: {trend} ({change:.3f} change)"
```

---

## 🎯 **BEST PRACTICES**

### **1. Evaluation Frequency**

```python
# For development/testing
evaluate_every_question = True

# For production
evaluate_sample = True  # Evaluate 10% of questions
evaluate_complex_only = True  # Only evaluate decomposed questions
evaluate_batch = True  # Daily batch evaluation
```

### **2. LLM Integration for Evaluation**

```python
# Integrate with your LLM for better evaluation
def create_llm_evaluator(llm_client):
    def evaluate_with_llm(prompt):
        response = llm_client.generate(
            prompt=prompt,
            max_tokens=200,
            temperature=0.1  # Low temperature for consistent evaluation
        )
        return response.text
    
    return evaluate_with_llm

# Use with evaluation system
evaluator = EvaluationPromptsSystem()
llm_evaluator = create_llm_evaluator(your_llm_client)

results = evaluator.evaluate_with_prompts(
    question=question,
    answer=answer,
    source_documents=docs,
    llm_evaluator_function=llm_evaluator
)
```

### **3. Evaluation Pipeline Integration**

```python
# CI/CD Integration
class EvaluationPipeline:
    def run_regression_tests(self):
        """Run evaluation on test set"""
        
        test_cases = self.load_test_cases()
        results = []
        
        for case in test_cases:
            evaluation = self.evaluator.evaluate_sub_queries_with_ragas(
                main_question=case['question'],
                sub_questions=case['expected_sub_questions'],
                sub_answers=case['generated_sub_answers'],
                sub_contexts=case['contexts']
            )
            
            results.append({
                'case_id': case['id'],
                'evaluation': evaluation,
                'passed': self._check_quality_thresholds(evaluation)
            })
        
        return results
    
    def _check_quality_thresholds(self, evaluation):
        """Check if evaluation meets quality thresholds"""
        
        avg_ragas = sum(se['ragas_metrics'].overall_score() 
                       for se in evaluation) / len(evaluation)
        avg_prompts = sum(se['overall_score'] 
                         for se in evaluation) / len(evaluation)
        
        return avg_ragas >= 0.7 and avg_prompts >= 0.7
```

---

## 🚀 **GETTING STARTED CHECKLIST**

### **Phase 1: Basic Implementation (1 day)**

- [ ] Install evaluation_prompts_system.py
- [ ] Test basic prompt evaluation on 3-5 examples
- [ ] Verify RAGAs metrics calculation works
- [ ] Run demo: `python evaluation_prompts_system.py`

### **Phase 2: Integration (2-3 days)**

- [ ] Integrate with existing Query Decomposition
- [ ] Test integrated system: `python integrated_evaluation_demo.py`
- [ ] Set up quality thresholds for your use case
- [ ] Create custom evaluation prompts if needed

### **Phase 3: Production (1 week)**

- [ ] Implement evaluation tracking and monitoring
- [ ] Set up automated quality alerts
- [ ] Create evaluation dashboard/reports
- [ ] Run regression tests on evaluation quality

### **Phase 4: Optimization (ongoing)**

- [ ] Analyze evaluation trends and patterns
- [ ] Fine-tune evaluation prompts based on domain
- [ ] Optimize RAGAs metrics for your specific use case
- [ ] Continuously improve quality thresholds

---

## ⚠️ **IMPORTANT NOTES**

### **LLM Costs**

```python
# Evaluation kan være dyr med LLM calls
# Til production: Overvej sampling strategy

evaluation_strategy = {
    "development": "evaluate_all",      # 100% evaluation
    "staging": "evaluate_sample",       # 20% evaluation  
    "production": "evaluate_critical",  # 5% evaluation + alerts
}
```

### **Performance Impact**

```python
# Evaluation tilføjer latency
# Til real-time systemer: Overvej async evaluation

async def evaluate_async(question, answer, contexts):
    """Asynchronous evaluation for real-time systems"""
    
    # Return answer immediately
    response = {"answer": answer, "evaluation_pending": True}
    
    # Run evaluation in background
    asyncio.create_task(
        run_background_evaluation(question, answer, contexts)
    )
    
    return response
```

---

## 🎉 **KONKLUSION**

**✅ JA! Evalueringsprompts og RAGAs QA-metrics kan implementeres!**

**Features implementeret:**
- 🎯 4 evalueringsprompts (completeness, accuracy, faithfulness, relevance)
- 📊 7 RAGAs metrics pr. sub-query
- 🔄 Full integration med Query Decomposition
- 📈 Comprehensive evaluation reports
- 🚀 Production-ready implementation

**Næste steps:**
1. Test systemet med dine data
2. Tilpas evaluation prompts til dit domæne
3. Set up monitoring og quality control
4. Integrer i production pipeline

**🚀 Ready for professional-grade evaluation!** 