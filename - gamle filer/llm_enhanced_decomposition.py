#!/usr/bin/env python3
"""
LLM-Enhanced Query Decomposition Module
Combines rule-based efficiency with LLM intelligence for complex cases
"""

import os
import re
import time
from typing import Dict, List, Any, Optional
from enum import Enum
from dataclasses import dataclass

# Import existing components
from simple_query_decomposition import SimpleQueryDecomposer, ComplexityLevel, QuestionType

# LangChain imports for LLM
try:
    from langchain.schema import HumanMessage
    from langchain_openai import ChatOpenAI
    LLM_AVAILABLE = True
except ImportError:
    LLM_AVAILABLE = False
    print("⚠️ LangChain not available - falling back to rule-based only")

@dataclass
class LLMDecompositionConfig:
    """Configuration for LLM-enhanced decomposition"""
    enable_llm_for_complex_only: bool = True  # If True: only complex, If False: medium+complex
    enable_llm_fallback: bool = True
    quality_threshold: float = 0.7
    max_llm_cost_per_query: float = 0.05  # $0.05 limit
    llm_model: str = "gpt-4o-2024-08-06"
    llm_temperature: float = 0.1
    max_tokens: int = 1000

class LLMEnhancedDecomposer:
    """
    Hybrid decomposer that uses LLM for complex cases and rules for simple cases
    """
    
    def __init__(self, config: LLMDecompositionConfig = None, verbose: bool = True):
        self.config = config or LLMDecompositionConfig()
        self.rule_decomposer = SimpleQueryDecomposer()
        self.verbose = verbose
        
        # Initialize LLM if available and enabled
        self.llm = None
        if LLM_AVAILABLE:
            try:
                self.llm = ChatOpenAI(
                    model=self.config.llm_model,
                    temperature=self.config.llm_temperature,
                    max_tokens=self.config.max_tokens,
                    api_key=os.getenv("OPENAI_API_KEY")
                )
                if self.verbose:
                    print("✅ LLM Enhanced Query Decomposition enabled")
            except Exception as e:
                if self.verbose:
                    print(f"⚠️ LLM initialization failed: {e}")
                self.llm = None
    
    def decompose_question(self, question: str) -> Dict[str, Any]:
        """
        Main decomposition method with LLM enhancement for complex cases
        """
        start_time = time.time()
        
        # Step 1: Always try rule-based first (fast & cheap)
        rule_result = self.rule_decomposer.decompose_question(question)
        
        if self.verbose:
            print(f"🔧 Rule-based analysis: {rule_result['complexity']} {rule_result['question_type']}")
        
        # Step 2: Assess if LLM enhancement needed
        use_llm = self._should_use_llm(rule_result, question)
        
        if use_llm and self.llm:
            if self.verbose:
                print("🧠 Using LLM enhancement for complex case...")
            
            try:
                llm_result = self._llm_decompose(question, rule_result)
                
                # Merge results (prefer LLM for sub-questions, keep rule-based metadata)
                enhanced_result = self._merge_results(rule_result, llm_result)
                enhanced_result['llm_enhanced'] = True
                enhanced_result['processing_time'] = time.time() - start_time
                
                if self.verbose:
                    print(f"✅ LLM enhancement completed in {enhanced_result['processing_time']:.2f}s")
                
                return enhanced_result
                
            except Exception as e:
                if self.verbose:
                    print(f"⚠️ LLM enhancement failed: {e}, falling back to rule-based")
        
        # Fallback to rule-based result
        rule_result['llm_enhanced'] = False
        rule_result['processing_time'] = time.time() - start_time
        return rule_result
    
    def _should_use_llm(self, rule_result: Dict, question: str) -> bool:
        """
        Decide whether to use LLM enhancement
        """
        if not self.llm:
            return False
        
        # If enable_llm_for_complex_only is False, use LLM for both medium and complex
        if not self.config.enable_llm_for_complex_only:
            if rule_result['complexity'] in ['medium', 'complex']:
                if self.verbose:
                    print(f"🧠 Using LLM for {rule_result['complexity']} question (enable_llm_for_complex_only=False)")
                return True
        else:
            # Original behavior: only complex questions
            if rule_result['complexity'] == 'complex':
                return True
        
        # Use LLM fallback if rule-based quality is low
        if self.config.enable_llm_fallback:
            quality_score = self._assess_rule_quality(rule_result, question)
            if quality_score < self.config.quality_threshold:
                if self.verbose:
                    print(f"📊 Rule quality low ({quality_score:.2f}), triggering LLM fallback")
                return True
        
        return False
    
    def _assess_rule_quality(self, rule_result: Dict, question: str) -> float:
        """
        Assess quality of rule-based decomposition
        """
        quality_score = 1.0
        
        if not rule_result.get('needs_decomposition', False):
            return quality_score  # No decomposition needed, quality irrelevant
        
        sub_questions = rule_result.get('sub_questions', [])
        
        # Penalty for generic sub-questions
        generic_patterns = [
            "første element i spørgsmålet",
            "andet element i sammenligning", 
            "væsentlige forskelle mellem elementerne",
            "praktiske konsekvenser af forskellene"
        ]
        
        generic_count = 0
        for sq in sub_questions:
            for pattern in generic_patterns:
                if pattern in sq:
                    generic_count += 1
                    break
        
        if generic_count > 0:
            quality_score -= (generic_count / len(sub_questions)) * 0.5
        
        # Penalty for missing legal specificity when § are in original question
        has_paragraphs = "§" in question
        has_law_names = any(law in question.lower() for law in 
                           ['ligningsloven', 'kildeskatteloven', 'aktieavancebeskatningsloven'])
        
        sub_has_paragraphs = any("§" in sq for sq in sub_questions)
        sub_has_laws = any(any(law in sq.lower() for law in 
                              ['ligningsloven', 'kildeskatteloven', 'aktieavancebeskatningsloven']) 
                          for sq in sub_questions)
        
        if has_paragraphs and not sub_has_paragraphs:
            quality_score -= 0.3
        
        if has_law_names and not sub_has_laws:
            quality_score -= 0.2
        
        # Boost for domain-specific content
        domain_terms = ['beskattes', 'skattefri', 'skattepligt', 'indkomst', 'fradrag']
        domain_count = sum(1 for sq in sub_questions 
                          for term in domain_terms if term in sq.lower())
        
        if domain_count > 0:
            quality_score += min(0.2, domain_count * 0.05)
        
        return max(0.0, min(1.0, quality_score))
    
    def _llm_decompose(self, question: str, rule_context: Dict) -> Dict[str, Any]:
        """
        Use LLM to decompose complex question
        """
        
        # Create intelligent prompt based on rule analysis
        complexity = rule_context['complexity']
        question_type = rule_context['question_type']
        
        prompt = self._create_decomposition_prompt(question, complexity, question_type)
        
        # Call LLM
        messages = [HumanMessage(content=prompt)]
        response = self.llm.invoke(messages)
        
        # Parse LLM response
        return self._parse_llm_response(response.content, question)
    
    def _create_decomposition_prompt(self, question: str, complexity: str, question_type: str) -> str:
        """
        Create intelligent decomposition prompt based on analysis
        """
        
        base_prompt = f"""Du er ekspert i dansk skatteret og spørgsmålsanalyse.

Analyser dette {complexity} juridiske spørgsmål af typen '{question_type}' og nedbryd det i 3-5 præcise sub-spørgsmål.

ORIGINAL SPØRGSMÅL:
{question}

KRAV TIL SUB-SPØRGSMÅL:
1. Brug faktiske lovhenvisninger (§ paragraffer, specifikke love)
2. Fokuser på juridiske definitioner og forskelle
3. Inddrag praktiske aspekter og konsekvenser
4. Undgå generiske formuleringer som "første element" eller "andet element"
5. Hvert sub-spørgsmål skal være selvstændigt svarbart

"""

        # Add type-specific guidance
        if question_type == 'comparative':
            base_prompt += """
SPECIFIK GUIDANCE FOR SAMMENLIGNENDE SPØRGSMÅL:
- Identificer de præcise juridiske koncepter der sammenlignes
- Fokuser på specifikke lovbestemmelser for hvert koncept
- Uddyb praktiske forskelle i anvendelse
- Beskriv konsekvenser af forskellene

"""
        elif question_type == 'legal_causality':
            base_prompt += """
SPECIFIK GUIDANCE FOR ÅRSAG-VIRKNING SPØRGSMÅL:
- Identificer juridiske betingelser og forudsætninger
- Beskriver processens trin og procedurer
- Fokuser på konsekvenser ved opfyldelse/ikke-opfyldelse
- Inddrag relevante frister og deadlines

"""
        
        base_prompt += """
RETURNER I DETTE JSON FORMAT:
{
    "sub_questions": [
        "Specifikt sub-spørgsmål 1 med § referencer",
        "Specifikt sub-spørgsmål 2 med juridiske termer",
        "Specifikt sub-spørgsmål 3 med praktiske aspekter"
    ],
    "reasoning": "Kort forklaring af decomposition strategi",
    "synthesis_strategy": "Hvordan sub-svarene skal kombineres"
}
"""
        
        return base_prompt
    
    def _parse_llm_response(self, response: str, question: str) -> Dict[str, Any]:
        """
        Parse LLM response and extract structured data
        """
        try:
            import json
            
            # Try to extract JSON from response
            json_start = response.find('{')
            json_end = response.rfind('}') + 1
            
            if json_start != -1 and json_end != -1:
                json_str = response[json_start:json_end]
                parsed = json.loads(json_str)
                
                return {
                    "sub_questions": parsed.get("sub_questions", []),
                    "sub_question_count": len(parsed.get("sub_questions", [])),
                    "synthesis_instructions": parsed.get("synthesis_strategy", "Kombiner sub-svarene struktureret"),
                    "llm_reasoning": parsed.get("reasoning", "LLM decomposition"),
                    "decomposition_method": "llm_enhanced"
                }
            
        except Exception as e:
            if self.verbose:
                print(f"⚠️ Failed to parse LLM JSON: {e}")
        
        # Fallback: extract sub-questions from text
        lines = response.split('\n')
        sub_questions = []
        
        for line in lines:
            line = line.strip()
            if (line.startswith('"') or 
                line.startswith('•') or 
                line.startswith('-') or
                re.match(r'^\d+\.', line)):
                
                # Clean up the line
                clean_line = re.sub(r'^[\d\.\"\-\•\s]+', '', line)
                clean_line = clean_line.rstrip('",')
                
                if len(clean_line) > 10 and '?' in clean_line:
                    sub_questions.append(clean_line)
        
        return {
            "sub_questions": sub_questions[:5],  # Max 5 sub-questions
            "sub_question_count": len(sub_questions[:5]),
            "synthesis_instructions": "Kombiner sub-svarene til sammenhængende svar",
            "llm_reasoning": "LLM decomposition (fallback parsing)",
            "decomposition_method": "llm_enhanced_fallback"
        }
    
    def _merge_results(self, rule_result: Dict, llm_result: Dict) -> Dict[str, Any]:
        """
        Merge rule-based and LLM results, preferring LLM for sub-questions
        """
        merged = rule_result.copy()
        
        # Prefer LLM sub-questions if available and good quality
        if llm_result.get("sub_questions") and len(llm_result["sub_questions"]) >= 3:
            merged.update({
                "sub_questions": llm_result["sub_questions"],
                "sub_question_count": llm_result["sub_question_count"],
                "synthesis_instructions": llm_result.get("synthesis_instructions", merged.get("synthesis_instructions")),
                "decomposition_method": llm_result.get("decomposition_method", "llm_enhanced"),
                "llm_reasoning": llm_result.get("llm_reasoning")
            })
        
        return merged

def demo_llm_enhanced_decomposition():
    """
    Demo LLM-enhanced decomposition with test questions
    """
    print("🧠 LLM-ENHANCED QUERY DECOMPOSITION DEMO")
    print("=" * 60)
    
    config = LLMDecompositionConfig(
        enable_llm_for_complex=True,
        enable_llm_fallback=True,
        quality_threshold=0.7
    )
    
    decomposer = LLMEnhancedDecomposer(config=config, verbose=True)
    
    test_questions = [
        # Simple question (should use rule-based)
        "Hvad siger KSL § 2?",
        
        # Complex question (should use LLM)
        "Hvordan behandles skattepligten ved medarbejderobligationer i henhold til Ligningslovens § 7 A og § 7 B, og hvilke betingelser skal være opfyldt for, at obligationerne kan modtages skattefrit eller med lempelig beskatning?",
        
        # Edge case (might trigger LLM fallback)
        "Hvad er forholdet mellem succession og generationsskifte i skatteretten?"
    ]
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n🧪 TEST {i}: {question[:60]}...")
        print("-" * 60)
        
        result = decomposer.decompose_question(question)
        
        print(f"Complexity: {result['complexity']}")
        print(f"Type: {result['question_type']}")
        print(f"LLM Enhanced: {result['llm_enhanced']}")
        print(f"Processing Time: {result['processing_time']:.2f}s")
        print(f"Needs Decomposition: {result['needs_decomposition']}")
        
        if result['needs_decomposition']:
            print(f"Method: {result.get('decomposition_method', 'rule_based')}")
            print(f"Sub-questions ({result['sub_question_count']}):")
            for j, sq in enumerate(result['sub_questions'], 1):
                print(f"  {j}. {sq}")
            
            if 'llm_reasoning' in result:
                print(f"LLM Reasoning: {result['llm_reasoning']}")

def main():
    """Main demo function"""
    if not LLM_AVAILABLE:
        print("❌ LangChain not available - please install: pip install langchain langchain-openai")
        return
    
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ OPENAI_API_KEY not set - please configure your API key")
        return
    
    demo_llm_enhanced_decomposition()

if __name__ == "__main__":
    main() 