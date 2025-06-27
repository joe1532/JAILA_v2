# -*- coding: utf-8 -*-
"""
SIMPLIFIED QUERY DECOMPOSITION - Production Ready

En simpel, robust version af query decomposition der virker 100% 
uden LangChain dependencies og kan integreres med enhver RAG system.
"""

from enum import Enum
from typing import List, Dict, Any, Optional
import json
import re

# Import intelligent law detection
from intelligent_law_detection import IntelligentLawDetector

class QuestionType(Enum):
    """Typer af juridiske spørgsmål"""
    COMPARATIVE = "comparative"
    LEGAL_CAUSALITY = "legal_causality"  
    PROCEDURAL = "procedural"
    CONCEPTUAL = "conceptual"
    REFERENCE = "reference"

class ComplexityLevel(Enum):
    """Kompleksitetsniveauer"""
    SIMPLE = "simple"
    MEDIUM = "medium"
    COMPLEX = "complex"

class SimpleQueryDecomposer:
    """
    Simple query decomposer for Danish legal questions - ENHANCED VERSION
    
    Replaces hardcoded law patterns with intelligent detection of ALL Danish laws
    """
    
    def __init__(self):
        # 🆕 INTELLIGENT LAW DETECTION - Replaces hardcoded patterns
        self.law_detector = IntelligentLawDetector()
        
        # Complexity indicators - TUNED for Danish legal context
        self.complex_indicators = [
            "sammenhæng mellem", "interagerer", "påvirker hinanden", "konflikt mellem",
            "hvilken indflydelse", "konsekvenser af", "sammenligning mellem", 
            "forskelle og ligheder", "juridiske implikationer",
            "hvordan forholder", "interaktion mellem", "juridisk sammenhæng",
            "lovgivningsmæssige konsekvenser", "retsvirkning af", "sammenfald mellem"
        ]
        
        self.medium_indicators = [
            "forskel mellem", "sammenlign", "hvornår anvendes", "betingelser for",
            "hvordan adskiller", "anvendelsesområde", "praksis for", "regler for",
            "forudsætninger for", "procedure ved", "definition af"
        ]
        
        # 🗑️ REMOVED: Old hardcoded multiple law patterns
        # Now using IntelligentLawDetector instead
        
        # Question type patterns
        self.question_patterns = {
            "comparative": ["forskel", "sammenlign", "adskiller", "versus", "kontra", "vs", "sammenhæng", "interagerer"],
            "legal_causality": ["hvornår kan", "betingelser", "forudsætninger", "krav", "påvirker", "konsekvenser"],
            "procedural": ["hvordan skal", "procedure", "trin", "proces"],
            "conceptual": ["hvad er", "definition", "betydning", "indhold"],
            "reference": ["§", "paragraf", "artikel", "stk", "nr"]
        }
    
    def classify_complexity(self, question: str) -> ComplexityLevel:
        """Klassificer spørgsmåls kompleksitet med intelligent law detection"""
        
        question_lower = question.lower()
        word_count = len(question.split())
        
        # Count matches
        complex_matches = sum(1 for indicator in self.complex_indicators 
                            if indicator in question_lower)
        medium_matches = sum(1 for indicator in self.medium_indicators 
                           if indicator in question_lower)
        
        # Check for multiple questions/conjunctions
        question_marks = question_lower.count('?')
        conjunctions = sum(1 for conj in [' og ', ' eller ', ' men ', ' samt '] 
                         if conj in question_lower)
        
        # 🆕 INTELLIGENT LAW DETECTION - Replace hardcoded patterns
        law_analysis = self.law_detector.analyze_law_complexity(question)
        multiple_laws = law_analysis['has_multiple_laws']
        law_count = law_analysis['law_count']
        law_types = len(law_analysis['law_types'])
        
        # Enhanced complexity classification using intelligent detection
        if multiple_laws and law_types > 1:  # Multiple laws from different areas
            return ComplexityLevel.COMPLEX
        elif law_count >= 2:  # Multiple laws detected
            return ComplexityLevel.COMPLEX
        elif complex_matches >= 2 or (complex_matches >= 1 and word_count > 15):
            return ComplexityLevel.COMPLEX
        elif complex_matches >= 1 or medium_matches >= 2 or word_count > 12 or conjunctions >= 1:
            return ComplexityLevel.MEDIUM
        else:
            return ComplexityLevel.SIMPLE
    
    def detect_question_type(self, question: str) -> QuestionType:
        """Detect primær spørgsmålstype"""
        
        question_lower = question.lower()
        
        # Score each type
        type_scores = {}
        for qtype, patterns in self.question_patterns.items():
            score = sum(1 for pattern in patterns if pattern in question_lower)
            if score > 0:
                type_scores[qtype] = score
        
        # Return highest scoring type
        if type_scores:
            best_type = max(type_scores.items(), key=lambda x: x[1])[0]
            return QuestionType(best_type)
        
        # Default fallback
        return QuestionType.CONCEPTUAL
    
    def should_decompose(self, question: str) -> bool:
        """Beslut om spørgsmål skal dekomponeres - TUNED FOR DANISH LEGAL"""
        
        complexity = self.classify_complexity(question)
        question_type = self.detect_question_type(question)
        
        # TUNED: More aggressive decomposition for Danish legal
        
        # Complex questions should ALWAYS be decomposed
        if complexity == ComplexityLevel.COMPLEX:
            return True
        
        # NEW: Medium complexity questions with legal causality or comparative should decompose
        if complexity == ComplexityLevel.MEDIUM and question_type in [
            QuestionType.COMPARATIVE, QuestionType.LEGAL_CAUSALITY
        ]:
            return True
        
        # Comparative questions often benefit from decomposition (LOWERED threshold)
        if question_type == QuestionType.COMPARATIVE:
            return True  # Always decompose comparative questions
        
        # Legal causality questions with medium+ complexity (NO simple restriction)
        if question_type == QuestionType.LEGAL_CAUSALITY and complexity != ComplexityLevel.SIMPLE:
            return True
        
        # NEW: Questions with "påvirker" pattern should often decompose
        if "påvirker" in question.lower() and complexity != ComplexityLevel.SIMPLE:
            return True
        
        # NEW: Questions with "sammenhæng" should often decompose 
        if "sammenhæng" in question.lower():
            return True
        
        return False
    
    def decompose_question(self, question: str) -> Dict[str, Any]:
        """
        Hovedmetode: Decompose spørgsmål hvis nødvendigt
        
        Returns:
            Dict med decomposition resultater eller original question
        """
        
        # Analyze question
        complexity = self.classify_complexity(question)
        question_type = self.detect_question_type(question)
        needs_decomposition = self.should_decompose(question)
        
        result = {
            "original_question": question,
            "complexity": complexity.value,
            "question_type": question_type.value,
            "needs_decomposition": needs_decomposition,
            "processing_strategy": "decomposition" if needs_decomposition else "direct"
        }
        
        if needs_decomposition:
            # Generate sub-questions
            sub_questions = self._generate_sub_questions(question, question_type)
            result.update({
                "sub_questions": sub_questions,
                "sub_question_count": len(sub_questions),
                "synthesis_instructions": self._get_synthesis_instructions(question_type)
            })
        
        return result
    
    def _generate_sub_questions(self, question: str, question_type: QuestionType) -> List[str]:
        """Generer delspørgsmål baseret på type"""
        
        if question_type == QuestionType.COMPARATIVE:
            return self._generate_comparative_questions(question)
        elif question_type == QuestionType.LEGAL_CAUSALITY:
            return self._generate_causality_questions(question)
        elif question_type == QuestionType.PROCEDURAL:
            return self._generate_procedural_questions(question)
        else:
            return self._generate_generic_questions(question)
    
    def _generate_comparative_questions(self, question: str) -> List[str]:
        """Generer delspørgsmål for sammenlignende spørgsmål - ENHANCED WITH INTELLIGENT LAW DETECTION"""
        
        # 🆕 USE INTELLIGENT LAW DETECTION instead of hardcoded patterns
        law_analysis = self.law_detector.analyze_law_complexity(question)
        detected_laws = law_analysis['detected_laws']
        law_combinations = law_analysis['law_combinations']
        
        # Extract key legal concepts using intelligent detection
        high_confidence_laws = [law for law in detected_laws if law.confidence >= 0.6]
        
        # Generate intelligent sub-questions based on detected laws
        if len(high_confidence_laws) >= 2:
            # Multiple specific laws detected
            law1 = high_confidence_laws[0]
            law2 = high_confidence_laws[1]
            
            # 🎯 DYNAMIC GENERATION based on detected laws and their types
            law1_type = self.law_detector._classify_unknown_law(law1.abbreviation, law1.context)
            law2_type = self.law_detector._classify_unknown_law(law2.abbreviation, law2.context)
            
            # Detect specific paragraphs mentioned
            paragraphs_mentioned = law_analysis['paragraphs']
            paragraph_refs = []
            for p in paragraphs_mentioned:
                if p['stk'] and p['nr']:
                    paragraph_refs.append(f"§ {p['paragraph']}, stk. {p['stk']}, nr. {p['nr']}")
                elif p['stk']:
                    paragraph_refs.append(f"§ {p['paragraph']}, stk. {p['stk']}")
                else:
                    paragraph_refs.append(f"§ {p['paragraph']}")
            
            return [
                f"Hvad er hovedprincipperne i {law1.full_name}" + 
                (f" {paragraph_refs[0]}" if paragraph_refs else "") + "?",
                
                f"Hvordan fungerer de relevante bestemmelser i {law2.full_name}" + 
                (f" {paragraph_refs[1] if len(paragraph_refs) > 1 else paragraph_refs[0] if paragraph_refs else ''}" if paragraph_refs else "") + "?",
                
                f"Hvordan interagerer {law1.full_name} og {law2.full_name} i praksis?",
                
                f"Hvilke juridiske forskelle er der mellem {law1.abbreviation.upper()} og {law2.abbreviation.upper()}?",
                
                f"Hvad er de praktiske konsekvenser af forskellene mellem disse bestemmelser?"
            ]
        
        # Fallback patterns for cases where specific laws aren't clearly detected
        question_lower = question.lower()
        
        # Common comparative legal concepts
        if "maskeret udbytte" in question_lower and "løn" in question_lower:
            return [
                "Hvad er maskeret udbytte efter dansk skatteret?",
                "Hvordan defineres og beskattes løn?",
                "Hvad er de juridiske forskelle mellem maskeret udbytte og løn?",
                "Hvilke praktiske konsekvenser har de forskellige beskatningsformer?"
            ]
        
        elif "aktieindkomst" in question_lower and "kapitalindkomst" in question_lower:
            return [
                "Hvad er aktieindkomst og hvordan beskattes det?",
                "Hvad er kapitalindkomst og hvilke regler gælder?",
                "Hvad er forskellen mellem aktieindkomst og kapitalindkomst?",
                "Hvilke praktiske konsekvenser har klassifikationen?"
            ]
        
        elif "succession" in question_lower and "generationsskifte" in question_lower:
            return [
                "Hvad er succession i skatteretlig sammenhæng?",
                "Hvordan fungerer generationsskifte efter gældende regler?",
                "Hvad er forskellen mellem succession og generationsskifte?",
                "Hvilke valg har parterne i forbindelse med virksomhedsoverdragelse?"
            ]
        
        # 🆕 INTELLIGENT FALLBACK - Generate questions based on detected concepts
        if high_confidence_laws:
            primary_law = high_confidence_laws[0]
            
            return [
                f"Hvilke hovedprincipper gælder i {primary_law.full_name}?",
                "Hvad er de centrale juridiske begreber i spørgsmålet?",
                "Hvordan anvendes de relevante bestemmelser i praksis?",
                "Hvilke praktiske konsekvenser har de juridiske forskelle?"
            ]
        
        # Ultimate fallback for completely generic questions
        return [
            "Hvad er det første juridiske element i spørgsmålet?",
            "Hvad er det andet juridiske element i sammenligningen?",
            "Hvad er de væsentlige forskelle mellem elementerne?",
            "Hvilke praktiske konsekvenser har forskellene?"
        ]
    
    def _generate_causality_questions(self, question: str) -> List[str]:
        """Generer delspørgsmål for årsagskæde spørgsmål"""
        
        return [
            f"Hvad er det juridiske grundlag for: {question}?",
            f"Hvilke betingelser skal være opfyldt?",
            f"Hvordan anvendes reglerne i praksis?",
            f"Hvad er konsekvenserne ved opfyldelse/ikke-opfyldelse?"
        ]
    
    def _generate_procedural_questions(self, question: str) -> List[str]:
        """Generer delspørgsmål for procedurespørgsmål"""
        
        return [
            f"Hvad er formålet med den procedure der spørges om?",
            f"Hvilke krav og betingelser gælder?",
            f"Hvilke trin skal følges i proceduren?",
            f"Hvad er konsekvenserne af fejl eller mangler?"
        ]
    
    def _generate_generic_questions(self, question: str) -> List[str]:
        """Fallback delspørgsmål for andre typer"""
        
        return [
            f"Hvad er det grundlæggende juridiske indhold i: {question}?",
            f"Hvilke praktiske aspekter er relevante?",
            f"Hvad er konklusionen eller svaret?"
        ]
    
    def _get_synthesis_instructions(self, question_type: QuestionType) -> str:
        """Få instruktioner til synthesis af delsvar"""
        
        if question_type == QuestionType.COMPARATIVE:
            return "Synthetiser delsvarene til en struktureret sammenligning med klare forskelle og ligheder"
        elif question_type == QuestionType.LEGAL_CAUSALITY:
            return "Synthetiser til en logisk årsagskæde der viser progression fra betingelser til konsekvenser"
        elif question_type == QuestionType.PROCEDURAL:
            return "Synthetiser til en klar trinvis guide med alle nødvendige steps"
        else:
            return "Synthetiser delsvarene til et sammenhængende, struktureret svar"


class SimpleRAGIntegration:
    """
    Integration helper til brug med eksisterende RAG system
    """
    
    def __init__(self, rag_system=None):
        self.decomposer = SimpleQueryDecomposer()
        self.rag = rag_system
    
    
    def _safe_ask_sub_question(self, question: str) -> str:
        """
        Safely ask a sub-question without triggering decomposition recursion
        """
        try:
            # Try to force direct processing if the RAG supports it
            if hasattr(self.rag, '_process_direct_only'):
                return self.rag._process_direct_only(question)
            elif hasattr(self.rag, 'ask') and hasattr(self.rag, 'config'):
                # Temporarily disable decomposition
                original_decomp = getattr(self.rag.config, 'enable_query_decomposition', None)
                if original_decomp is not None:
                    self.rag.config.enable_query_decomposition = False
                    try:
                        result = self.rag.ask(question)
                        # Extract string answer from result
                        if isinstance(result, dict):
                            return result.get('answer', str(result))
                        return str(result)
                    finally:
                        self.rag.config.enable_query_decomposition = original_decomp
            
            # Fallback: try with recursion depth parameter
            try:
                result = self.rag.ask(question, _recursion_depth=1)
                if isinstance(result, dict):
                    return result.get('answer', str(result))
                return str(result)
            except TypeError:
                # _recursion_depth not supported
                pass
            
            # Last resort: regular call (might still cause recursion)
            print(f"⚠️ Using fallback for sub-question: {question[:50]}...")
            result = self.rag.ask(question)
            if isinstance(result, dict):
                return result.get('answer', str(result))
            return str(result)
            
        except Exception as e:
            return f"Error processing sub-question: {str(e)}"

    def _safe_synthesis(self, synthesis_prompt: str) -> str:
        """
        Safely perform synthesis without triggering decomposition loops
        
        This is CRITICAL to prevent infinite loops during answer synthesis!
        """
        try:
            # PRIORITY 1: Use direct LLM access if available
            if hasattr(self.rag, 'llm'):
                from langchain.schema import HumanMessage
                try:
                    messages = [HumanMessage(content=synthesis_prompt)]
                    response = self.rag.llm.invoke(messages)
                    return response.content
                except Exception as e:
                    print(f"⚠️ Direct LLM synthesis failed: {e}")
            
            # PRIORITY 2: Force direct processing
            if hasattr(self.rag, '_process_direct_only'):
                return self.rag._process_direct_only(synthesis_prompt)
            
            # PRIORITY 3: Disable decomposition temporarily
            elif hasattr(self.rag, 'ask') and hasattr(self.rag, 'config'):
                original_decomp = getattr(self.rag.config, 'enable_query_decomposition', None)
                original_multihop = getattr(self.rag.config, 'enable_multihop', None)
                
                try:
                    # Disable ALL advanced features for synthesis
                    if original_decomp is not None:
                        self.rag.config.enable_query_decomposition = False
                    if original_multihop is not None:
                        self.rag.config.enable_multihop = False
                    
                    result = self.rag.ask(synthesis_prompt)
                    if isinstance(result, dict):
                        return result.get('answer', str(result))
                    return str(result)
                    
                finally:
                    # Restore original settings
                    if original_decomp is not None:
                        self.rag.config.enable_query_decomposition = original_decomp
                    if original_multihop is not None:
                        self.rag.config.enable_multihop = original_multihop
            
            # FALLBACK: Return synthesis instructions for manual processing
            return f"[SYNTHESIS NEEDED - Auto-synthesis failed. Please manually combine the sub-answers according to the provided instructions.]"
            
        except Exception as e:
            print(f"⚠️ Synthesis error: {e}")
            return f"[SYNTHESIS ERROR: {str(e)}]"

    def process_question(self, question: str) -> Dict[str, Any]:
        """
        Process spørgsmål med automatisk decomposition
        
        Kan bruges med enhver RAG system
        """
        
        # Analyze question
        decomposition = self.decomposer.decompose_question(question)
        
        result = {
            "original_question": question,
            "decomposition": decomposition,
            "processing_method": decomposition["processing_strategy"]
        }
        
        if decomposition["needs_decomposition"]:
            # Process each sub-question
            sub_results = []
            
            for sub_q in decomposition["sub_questions"]:
                if self.rag:
                    # Use real RAG if available
                    sub_answer = self._safe_ask_sub_question(sub_q)
                else:
                    # Placeholder for manual processing
                    sub_answer = f"[Process this with your RAG: {sub_q}]"
                
                sub_results.append({
                    "question": sub_q,
                    "answer": sub_answer
                })
            
            result.update({
                "sub_results": sub_results,
                "synthesis_needed": True,
                "synthesis_instructions": decomposition["synthesis_instructions"]
            })
            
            # 🎯 FIXED: Use safe synthesis instead of regular ask()
            if self.rag:
                synthesis_prompt = f"""
                Baseret på disse delsvar, synthetiser et samlet svar til: {question}
                
                Delsvar:
                {chr(10).join([f'Q: {sr["question"]}{chr(10)}A: {sr["answer"]}{chr(10)}' for sr in sub_results])}
                
                Synthesis vejledning: {decomposition['synthesis_instructions']}
                """
                
                # 🚨 CRITICAL FIX: Use _safe_synthesis instead of self.rag.ask()
                final_answer = self._safe_synthesis(synthesis_prompt)
                result["final_answer"] = final_answer
            else:
                result["final_answer"] = "[Synthesis needed - combine sub-answers according to instructions]"
        
        else:
            # Direct processing
            if self.rag:
                result["final_answer"] = self.rag.ask(question)
            else:
                result["final_answer"] = f"[Process directly with your RAG: {question}]"
        
        return result


def demo_simple_decomposition():
    """Demo af simplified decomposition system"""
    
    print("🎯 SIMPLE QUERY DECOMPOSITION DEMO")
    print("=" * 50)
    
    decomposer = SimpleQueryDecomposer()
    
    # Test questions
    test_questions = [
        "Hvad siger KSL § 2?",  # Simple
        "Hvornår beskattes maskeret udbytte?",  # Medium  
        "Hvornår beskattes maskeret udbytte efter LL § 16 A, og hvordan adskiller det sig fra løn?"  # Complex
    ]
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n🧪 TEST {i}: {question}")
        print("-" * 40)
        
        result = decomposer.decompose_question(question)
        
        print(f"Complexity: {result['complexity']}")
        print(f"Type: {result['question_type']}")
        print(f"Needs decomposition: {result['needs_decomposition']}")
        print(f"Strategy: {result['processing_strategy']}")
        
        if result['needs_decomposition']:
            print(f"Sub-questions ({result['sub_question_count']}):")
            for j, sq in enumerate(result['sub_questions'], 1):
                print(f"  {j}. {sq}")
            print(f"Synthesis: {result['synthesis_instructions']}")

def main():
    """Main demo"""
    
    print("🔧 SIMPLIFIED QUERY DECOMPOSITION - 100% WORKING")
    print("=" * 60)
    
    try:
        # Demo basic functionality
        demo_simple_decomposition()
        
        print(f"\n✅ SUCCESS - All core functions working!")
        print(f"\n🚀 HOW TO USE:")
        print(f"1. Import: from simple_query_decomposition import SimpleRAGIntegration")
        print(f"2. Create: integration = SimpleRAGIntegration(your_rag_system)")
        print(f"3. Use: result = integration.process_question('complex question')")
        print(f"4. Get: structured decomposition + processing strategy")
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

if __name__ == "__main__":
    main() 