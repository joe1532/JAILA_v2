# 🚀 QUERY DECOMPOSITION STRATEGY
## Strategisk tilgang til intelligent query opdeling i JAILA RAG

---

## 📋 **EXECUTIVE SUMMARY**

Denne strategi definerer en holistisk tilgang til query decomposition for JAILA RAG-systemet, der kombinerer:
- **LLM-baseret intelligent analyse** for komplekse juridiske spørgsmål
- **Regel-baseret fallback** for pålidelig håndtering
- **Adaptive strategier** baseret på query-kompleksitet
- **Multihop reasoning** integration

### **Strategiske Mål:**
1. **Forbedret Svar-Kvalitet** - Bedre juridisk præcision gennem opdeling
2. **Øget Dækning** - Håndtering af komplekse multi-aspekt spørgsmål
3. **Optimeret Søgning** - Mere målrettede søgninger = bedre resultater
4. **Skalerbar Arkitektur** - Modulær tilgang til query processing

---

## 🎯 **STRATEGISK ARKITEKTUR**

### **Tre-Lags Decomposition Model**

```mermaid
graph TD
    A[Input Query] --> B[Query Analyzer]
    B --> C{Kompleksitets Vurdering}
    
    C -->|Simple| D[Direct Search]
    C -->|Medium| E[LLM Decomposition]
    C -->|Complex| F[Advanced Decomposition]
    
    E --> G[SubQuery Generator]
    F --> G
    
    G --> H[Execution Planner]
    H --> I[Parallel Execution]
    I --> J[Result Synthesis]
    
    J --> K[Final Answer]
    
    D --> K
```

### **Lag 1: Kompleksitets Kategorisering**
- **SIMPLE**: Direkte søgning uden opdeling
- **MEDIUM**: LLM-baseret opdeling i 2-3 subqueries
- **COMPLEX**: Avanceret opdeling med dependencies og prioritering

### **Lag 2: Decomposition Strategier**
- **Comparison Decomposition**: "A vs B" → "Hvad er A?" + "Hvad er B?" + "Sammenligning"
- **Multi-Concept Decomposition**: "A og B" → "A koncepter" + "B koncepter" + "Integration"
- **Conditional Decomposition**: "Hvis X så Y" → "Betingelser for X" + "Konsekvenser Y"
- **Procedural Decomposition**: "Hvordan gør man X?" → "Trin 1" + "Trin 2" + "Trin N"

### **Lag 3: Execution & Synthesis**
- **Parallel Processing**: Simultane søgninger på subqueries
- **Dependency Management**: Håndtering af afhængigheder mellem subqueries
- **Result Synthesis**: Intelligent kombination af delsvar

---

## 🧠 **INTELLIGENT QUERY ANALYSE**

### **Basis Query Analyse Pipeline**

```python
class QueryDecompositionStrategy:
    """
    Strategisk controller for query decomposition
    """
    
    def __init__(self):
        self.analyzer = QueryAnalyzer()
        self.generator = SubqueryGenerator()
        self.planner = ExecutionPlanner()
    
    def process_query(self, query: str) -> DecompositionPlan:
        """
        Main strategy processing
        """
        # 1. Analyse query kompleksitet og karakteristika
        analysis = self.analyzer.analyze(query)
        
        # 2. Bestem decomposition strategi
        strategy = self._determine_strategy(analysis)
        
        # 3. Generer subqueries baseret på strategi
        decomposition = self.generator.decompose_query(query, strategy)
        
        # 4. Planlæg execution
        plan = self.planner.create_execution_plan(decomposition)
        
        return plan
```

### **Kompleksitets Indikatorer**

#### **Simple Queries (Direct Processing)**
- Single juridisk koncept
- Direkte definition requests
- Specificke paragraf references
- **Eksempler**: "Hvad er skattepligt?", "§ 16A stk. 2"

#### **Medium Queries (LLM Decomposition)**
- Multiple relaterede koncepter
- Sammenligning mellem 2 elementer
- Conditional statements
- **Eksempler**: "Forskel på løn og honorar", "Hvornår er man skattepligtig?"

#### **Complex Queries (Advanced Decomposition)**
- Multiple uafhængige koncepter
- Nested conditionals
- Procedural chains
- **Eksempler**: "Hvordan beskattes maskeret udbytte vs løn for direktører i datterselskaber?"

---

## 🔧 **DECOMPOSITION STRATEGIER**

### **1. Comparison Decomposition**

**Trigger Patterns:**
- "forskel mellem", "kontra", "vs", "sammenlign"
- "i forhold til", "sammenlignet med"

**Decomposition Logic:**
```python
def decompose_comparison(query: str) -> List[SubQuery]:
    """
    Input: "Forskel på løn og honorar skattemæssigt"
    Output: [
        "Hvad er løn skattemæssigt?",
        "Hvad er honorar skattemæssigt?", 
        "Sammenligning af løn og honorar beskatning"
    ]
    """
    entities = extract_comparison_entities(query)
    return [
        SubQuery(f"Hvad er {entity}?", type=DEFINITION, priority=HIGH)
        for entity in entities
    ] + [
        SubQuery(f"Sammenligning af {' og '.join(entities)}", 
                type=COMPARISON, priority=HIGH)
    ]
```

### **2. Multi-Concept Decomposition**

**Trigger Patterns:**
- Multiple "og", "samt", "også" in query
- "både...og", "enten...eller"

**Decomposition Logic:**
```python
def decompose_multi_concept(query: str) -> List[SubQuery]:
    """
    Input: "Fradrag for hjemmekontor og transport og måltider"
    Output: [
        "Fradrag for hjemmekontor",
        "Fradrag for transport",
        "Fradrag for måltider",
        "Kombinerede fradrag regler"
    ]
    """
    concepts = extract_multiple_concepts(query)
    return [
        SubQuery(f"Fradrag for {concept}", type=DEFINITION, priority=HIGH)
        for concept in concepts
    ] + [
        SubQuery("Kombinerede fradrag regler", type=PROCEDURE, priority=MEDIUM)
    ]
```

### **3. Conditional Decomposition**

**Trigger Patterns:**
- "hvis", "når", "under hvilke betingelser"
- "i tilfælde af", "forudsætning"

**Decomposition Logic:**
```python
def decompose_conditional(query: str) -> List[SubQuery]:
    """
    Input: "Hvornår kan man fratrække hjemmekontor?"
    Output: [
        "Betingelser for hjemmekontor fradrag",
        "Dokumentation krav for hjemmekontor",
        "Beregning af hjemmekontor fradrag"
    ]
    """
    condition, consequence = extract_conditional_parts(query)
    return [
        SubQuery(f"Betingelser for {condition}", type=CONDITION, priority=HIGH),
        SubQuery(f"Dokumentation krav for {condition}", type=PROCEDURE, priority=MEDIUM),
        SubQuery(f"Beregning af {consequence}", type=CALCULATION, priority=MEDIUM)
    ]
```

### **4. Procedural Decomposition**

**Trigger Patterns:**
- "hvordan", "fremgangsmåde", "proces"
- "trin for trin", "procedure"

**Decomposition Logic:**
```python
def decompose_procedural(query: str) -> List[SubQuery]:
    """
    Input: "Hvordan anmeldes maskeret udbytte?"
    Output: [
        "Definition af maskeret udbytte",
        "Dokumentation krav for maskeret udbytte",
        "Anmeldelse proces for maskeret udbytte",
        "Frister for anmeldelse"
    ]
    """
    procedure = extract_procedure_target(query)
    return [
        SubQuery(f"Definition af {procedure}", type=DEFINITION, priority=HIGH),
        SubQuery(f"Dokumentation krav for {procedure}", type=PROCEDURE, priority=HIGH),
        SubQuery(f"Proces for {procedure}", type=PROCEDURE, priority=HIGH),
        SubQuery(f"Frister for {procedure}", type=PROCEDURE, priority=MEDIUM)
    ]
```

---

## 🎯 **LLM INTEGRATION STRATEGI**

### **Adaptive LLM Usage**

```python
class AdaptiveLLMDecomposition:
    """
    Intelligent LLM usage baseret på query karakteristika
    """
    
    def should_use_llm(self, query: str, complexity: ComplexityAnalysis) -> bool:
        """
        Bestem om LLM skal bruges til decomposition
        """
        # Brug LLM for:
        # - Komplekse juridiske spørgsmål
        # - Ambiguous queries
        # - Novel query patterns
        # - High-stakes queries
        
        return (
            complexity.complexity >= QueryComplexity.MEDIUM
            and complexity.confidence < 0.8
            or self._is_novel_pattern(query)
            or self._has_ambiguous_legal_terms(query)
        )
    
    def generate_decomposition_prompt(self, query: str, context: Dict) -> str:
        """
        Generer intelligent prompt til LLM decomposition
        """
        return f"""
        Du er en juridisk ekspert der skal opdele komplekse spørgsmål.
        
        Opdel dette spørgsmål i 2-4 præcise subspørgsmål:
        "{query}"
        
        Kontekst:
        - Kompleksitet: {context['complexity']}
        - Juridiske begreber: {context['legal_entities']}
        - Tidligere references: {context['references']}
        
        Retningslinjer:
        1. Hver subquery skal være specifik og søgbar
        2. Prioriter grundlæggende definitioner først
        3. Inkluder procedurale trin hvis relevant
        4. Brug dansk juridisk terminologi
        
        Format:
        1. [HIGH] Subquery 1
        2. [MEDIUM] Subquery 2
        3. [LOW] Subquery 3
        """
```

### **LLM Fallback Strategy**

```python
class LLMFallbackHandler:
    """
    Håndter LLM failures gracefully
    """
    
    def handle_llm_failure(self, query: str, error: Exception) -> List[SubQuery]:
        """
        Fallback til regel-baseret decomposition
        """
        if self.verbose:
            print(f"⚠️ LLM failed, using rule-based fallback: {error}")
        
        # Simpel regel-baseret opdeling
        return self._rule_based_decomposition(query)
    
    def _rule_based_decomposition(self, query: str) -> List[SubQuery]:
        """
        Basis regel-baseret decomposition
        """
        # Implementer simple regex-baserede strategier
        # Som backup til LLM
        pass
```

---

## 🔄 **EXECUTION PLANNER**

### **Dependency Management**

```python
class ExecutionPlanner:
    """
    Planlæg execution af subqueries med dependencies
    """
    
    def create_execution_plan(self, decomposition: DecompositionResult) -> ExecutionPlan:
        """
        Skab optimal execution plan
        """
        # 1. Identificer dependencies
        dependencies = self._identify_dependencies(decomposition.sub_queries)
        
        # 2. Skab execution layers
        layers = self._create_execution_layers(dependencies)
        
        # 3. Optimer for parallel execution
        optimized_plan = self._optimize_for_parallelism(layers)
        
        return ExecutionPlan(
            layers=optimized_plan,
            total_subqueries=len(decomposition.sub_queries),
            estimated_time=self._estimate_execution_time(optimized_plan)
        )
    
    def _identify_dependencies(self, subqueries: List[SubQuery]) -> Dict:
        """
        Identificer afhængigheder mellem subqueries
        """
        dependencies = {}
        
        for sq in subqueries:
            if sq.type == SubqueryType.DEFINITION:
                # Definitions har højeste prioritet
                dependencies[sq.id] = []
            elif sq.type == SubqueryType.COMPARISON:
                # Comparisons kræver definitions først
                definition_deps = [
                    other.id for other in subqueries 
                    if other.type == SubqueryType.DEFINITION
                ]
                dependencies[sq.id] = definition_deps
            elif sq.type == SubqueryType.PROCEDURE:
                # Procedures kræver definitions
                definition_deps = [
                    other.id for other in subqueries 
                    if other.type == SubqueryType.DEFINITION
                ]
                dependencies[sq.id] = definition_deps
        
        return dependencies
```

### **Parallel Execution Strategy**

```python
class ParallelExecutor:
    """
    Executer subqueries parallelt hvor muligt
    """
    
    async def execute_layer(self, subqueries: List[SubQuery]) -> List[SearchResult]:
        """
        Executer en layer af subqueries parallelt
        """
        tasks = [
            self.search_engine.search_async(sq.query, sq.search_strategy)
            for sq in subqueries
        ]
        
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Håndter failures gracefully
        return [
            result if not isinstance(result, Exception) else None
            for result in results
        ]
    
    def execute_plan(self, plan: ExecutionPlan) -> Dict[int, SearchResult]:
        """
        Executer hele execution plan
        """
        all_results = {}
        
        for layer in plan.layers:
            layer_results = asyncio.run(self.execute_layer(layer.subqueries))
            
            for sq, result in zip(layer.subqueries, layer_results):
                all_results[sq.id] = result
        
        return all_results
```

---

## 🎨 **RESULT SYNTHESIS STRATEGY**

### **Intelligent Result Combination**

```python
class ResultSynthesizer:
    """
    Kombiner subquery resultater intelligent
    """
    
    def synthesize_results(self, 
                          original_query: str,
                          subquery_results: Dict[int, SearchResult],
                          decomposition: DecompositionResult) -> SynthesizedResult:
        """
        Hovedmetode for result synthesis
        """
        # 1. Grupper resultater efter type
        grouped_results = self._group_by_type(subquery_results, decomposition)
        
        # 2. Bestem synthesis strategi
        strategy = self._determine_synthesis_strategy(decomposition.synthesis_strategy)
        
        # 3. Kombiner resultater
        combined_content = strategy.combine_results(grouped_results)
        
        # 4. Generer final answer
        final_answer = self._generate_final_answer(
            original_query, combined_content, decomposition
        )
        
        return SynthesizedResult(
            answer=final_answer,
            sources=self._collect_all_sources(subquery_results),
            confidence=self._calculate_synthesis_confidence(subquery_results),
            synthesis_method=strategy.name,
            subquery_count=len(subquery_results)
        )
```

### **Context-Aware Synthesis**

```python
class ContextAwareSynthesis:
    """
    Kontekst-aware synthesis af juridiske svar
    """
    
    def synthesize_comparison(self, results: Dict) -> str:
        """
        Syntesiser comparison resultater
        """
        definitions = results.get('definitions', [])
        comparisons = results.get('comparisons', [])
        
        # Skab struktureret sammenligning
        synthesis = self._create_comparison_structure(definitions, comparisons)
        
        return f"""
        **Sammenligning:**
        
        **Definitioner:**
        {self._format_definitions(definitions)}
        
        **Forskelle:**
        {self._format_differences(comparisons)}
        
        **Konklusion:**
        {self._generate_comparison_conclusion(definitions, comparisons)}
        """
    
    def synthesize_procedural(self, results: Dict) -> str:
        """
        Syntesiser procedural resultater
        """
        definitions = results.get('definitions', [])
        procedures = results.get('procedures', [])
        
        return f"""
        **Fremgangsmåde:**
        
        **Grundlæggende forståelse:**
        {self._format_definitions(definitions)}
        
        **Trin-for-trin proces:**
        {self._format_procedure_steps(procedures)}
        
        **Vigtige overvejelser:**
        {self._extract_important_considerations(procedures)}
        """
```

---

## 📊 **PERFORMANCE METRICS & OPTIMIZATION**

### **Success Metrics**

```python
class DecompositionMetrics:
    """
    Tracking af decomposition performance
    """
    
    def track_decomposition_success(self, 
                                   original_query: str,
                                   decomposition: DecompositionResult,
                                   final_result: SynthesizedResult) -> None:
        """
        Track success metrics
        """
        metrics = {
            'decomposition_time': decomposition.metadata.get('processing_time'),
            'subquery_count': len(decomposition.sub_queries),
            'synthesis_confidence': final_result.confidence,
            'source_coverage': len(final_result.sources),
            'answer_completeness': self._assess_completeness(final_result.answer),
            'user_satisfaction': None  # Måles senere via feedback
        }
        
        self.metrics_store.record_decomposition(original_query, metrics)
```

### **Adaptive Improvement**

```python
class AdaptiveImprovement:
    """
    Kontinuerlig forbedring af decomposition strategier
    """
    
    def analyze_performance_patterns(self) -> Dict:
        """
        Analyser performance patterns for optimering
        """
        # Identificer:
        # - Queries der ikke gavner af decomposition
        # - Optimal subquery count per complexity level
        # - Most effective synthesis strategies
        # - Common failure patterns
        
        return self.performance_analyzer.get_insights()
    
    def adjust_strategies(self, insights: Dict) -> None:
        """
        Juster strategier baseret på performance data
        """
        # Implementer adaptive adjustments
        pass
```

---

## 🚀 **IMPLEMENTATION ROADMAP**

### **Phase 1: Core Implementation (Uge 1-2)**
- [ ] **Implement QueryDecompositionStrategy** main controller
- [ ] **Enhance existing SubqueryGenerator** med nye strategier
- [ ] **Implement ExecutionPlanner** for dependency management
- [ ] **Basic ResultSynthesizer** implementation
- [ ] **Integration med existing QueryAnalyzer**

### **Phase 2: Advanced Features (Uge 3-4)**
- [ ] **LLM-baseret decomposition** med fallback
- [ ] **Parallel execution** infrastructure
- [ ] **Advanced synthesis strategies**
- [ ] **Performance tracking** og metrics
- [ ] **Comprehensive testing** af alle strategier

### **Phase 3: Optimization (Uge 5-6)**
- [ ] **Adaptive improvement** system
- [ ] **Performance optimization**
- [ ] **Error handling** robustness
- [ ] **Monitoring** og logging
- [ ] **Documentation** og guides

---

## 🔧 **TECHNICAL SPECIFICATIONS**

### **Interface Definition**

```python
class QueryDecompositionInterface:
    """
    Standard interface for query decomposition
    """
    
    def decompose_query(self, query: str, context: Dict = None) -> DecompositionResult:
        """Decompose query into subqueries"""
        pass
    
    def execute_decomposition(self, decomposition: DecompositionResult) -> Dict:
        """Execute all subqueries"""
        pass
    
    def synthesize_results(self, results: Dict, decomposition: DecompositionResult) -> str:
        """Synthesize subquery results"""
        pass
```

### **Configuration**

```python
@dataclass
class DecompositionConfig:
    """Configuration for query decomposition"""
    max_subqueries: int = 5
    enable_llm_decomposition: bool = True
    enable_parallel_execution: bool = True
    synthesis_strategy: str = "adaptive"
    confidence_threshold: float = 0.7
    timeout_seconds: int = 30
```

---

## 🎯 **SUCCESS CRITERIA**

### **Functional Requirements**
- [ ] **Kompleksitets-aware** decomposition (90% accuracy)
- [ ] **Parallel execution** (50% performance improvement)
- [ ] **Intelligent synthesis** (kvalitativt bedre svar)
- [ ] **Robust error handling** (99% uptime)

### **Performance Targets**
- **Decomposition Time**: <2 seconds for complex queries
- **Synthesis Quality**: >85% user satisfaction
- **Source Coverage**: 20% increase in relevant sources
- **Answer Completeness**: >90% for complex queries

### **Quality Metrics**
- **Precision**: Relevante subqueries genereres
- **Recall**: Alle aspekter af query dækkes
- **Coherence**: Synthesized answers er sammenhængende
- **Accuracy**: Juridisk korrekthed bibeholdes

---

## 🎉 **EXPECTED OUTCOMES**

### **Kort Term (1-2 måneder)**
- **Bedre håndtering af komplekse queries**
- **Øget user satisfaction** for multi-aspekt spørgsmål
- **Reduced response time** via parallel processing
- **Improved source diversity** gennem targeted subqueries

### **Lang Term (3-6 måneder)**
- **Intelligent query understanding** på niveau med juridiske eksperter
- **Adaptive learning** fra user feedback
- **Skalerbar arkitektur** til nye domæner
- **Benchmark-setting** RAG performance

---

## 📚 **CONCLUSION**

Denne Query Decomposition Strategy giver JAILA RAG-systemet:

1. **Intelligent Query Processing** - Forstå og opdel komplekse juridiske spørgsmål
2. **Optimized Search** - Målrettede søgninger for bedre resultater  
3. **Comprehensive Coverage** - Ingen aspekter af komplekse queries ignoreres
4. **Scalable Architecture** - Modulær tilgang til fremtidige udvidelser

**Næste skridt**: Implementering af Phase 1 komponenter og integration med eksisterende system.

---

*Strategien er designet til at være evolutionær - vi starter med basis functionalitet og forbedrer kontinuerligt baseret på performance data og user feedback.*