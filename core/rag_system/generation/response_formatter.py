#!/usr/bin/env python3
"""
Response Formatter - Format and standardize LLM responses
"""

import json
import re
from enum import Enum
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
import time

class ResponseFormat(Enum):
    """Response format types"""
    PLAIN_TEXT = "plain_text"
    STRUCTURED = "structured"
    JSON = "json"
    MARKDOWN = "markdown"

@dataclass
class FormattedResponse:
    """Formatted response with metadata"""
    content: str
    format_type: ResponseFormat
    citations: List[str]
    confidence: float
    metadata: Dict[str, Any]

class ResponseFormatter:
    """
    Format and standardize LLM responses for consistent output
    """
    
    def __init__(self, verbose: bool = False):
        """
        Initialize response formatter
        
        Args:
            verbose: Print debug information
        """
        self.verbose = verbose
        
        # Citation patterns
        self.citation_patterns = [
            r'\[([^\]]+)\]',  # [Law § 15, stk. 2]
            r'§\s*(\d+[a-zA-Z]*)',  # § 15A
            r'stk\.?\s*(\d+)',  # stk. 2
            r'nr\.?\s*(\d+)',  # nr. 3
        ]
        
        if verbose:
            print("✅ Response Formatter initialized")
    
    def format_response(self, raw_response: str, format_type: ResponseFormat = ResponseFormat.STRUCTURED,
                       include_citations: bool = True) -> FormattedResponse:
        """
        Format raw LLM response
        
        Args:
            raw_response: Raw response from LLM
            format_type: Desired output format
            include_citations: Extract and format citations
            
        Returns:
            FormattedResponse object
        """
        if self.verbose:
            print(f"📝 Formatting response as {format_type.value}")
        
        # Extract citations
        citations = self._extract_citations(raw_response) if include_citations else []
        
        # Format based on type
        if format_type == ResponseFormat.PLAIN_TEXT:
            content = self._format_plain_text(raw_response)
        elif format_type == ResponseFormat.STRUCTURED:
            content = self._format_structured(raw_response)
        elif format_type == ResponseFormat.JSON:
            content = self._format_json(raw_response)
        elif format_type == ResponseFormat.MARKDOWN:
            content = self._format_markdown(raw_response)
        else:
            content = raw_response
        
        # Calculate confidence (simple heuristic)
        confidence = self._calculate_confidence(raw_response, citations)
        
        return FormattedResponse(
            content=content,
            format_type=format_type,
            citations=citations,
            confidence=confidence,
            metadata={
                "original_length": len(raw_response),
                "formatted_length": len(content),
                "citation_count": len(citations),
                "timestamp": time.time()
            }
        )
    
    def _format_plain_text(self, response: str) -> str:
        """Format as plain text"""
        # Clean up extra whitespace
        cleaned = re.sub(r'\n\s*\n', '\n\n', response.strip())
        return cleaned
    
    def _format_structured(self, response: str) -> str:
        """Format as structured text with clear sections"""
        lines = response.strip().split('\n')
        formatted_lines = []
        
        for line in lines:
            line = line.strip()
            if not line:
                formatted_lines.append('')
                continue
            
            # Detect headers (lines ending with :)
            if line.endswith(':') and len(line) < 100:
                formatted_lines.append(f"\n{line.upper()}")
            # Detect list items
            elif line.startswith(('-', '•', '*', '1.', '2.', '3.')):
                formatted_lines.append(f"  {line}")
            # Regular content
            else:
                formatted_lines.append(line)
        
        return '\n'.join(formatted_lines)
    
    def _format_json(self, response: str) -> str:
        """Format as JSON (if response contains JSON)"""
        # Try to extract JSON from response
        json_match = re.search(r'\{.*\}', response, re.DOTALL)
        if json_match:
            try:
                json_obj = json.loads(json_match.group())
                return json.dumps(json_obj, indent=2, ensure_ascii=False)
            except json.JSONDecodeError:
                pass
        
        # If no valid JSON, return structured format
        return self._format_structured(response)
    
    def _format_markdown(self, response: str) -> str:
        """Format as Markdown"""
        lines = response.strip().split('\n')
        formatted_lines = []
        
        for line in lines:
            line = line.strip()
            if not line:
                formatted_lines.append('')
                continue
            
            # Convert headers
            if line.endswith(':') and len(line) < 100:
                formatted_lines.append(f"## {line[:-1]}")
            # Convert list items
            elif line.startswith(('-', '•', '*')):
                formatted_lines.append(f"- {line[1:].strip()}")
            elif re.match(r'^\d+\.', line):
                formatted_lines.append(f"1. {line[2:].strip()}")
            # Regular content
            else:
                formatted_lines.append(line)
        
        return '\n'.join(formatted_lines)
    
    def _extract_citations(self, response: str) -> List[str]:
        """Extract legal citations from response"""
        citations = set()
        
        for pattern in self.citation_patterns:
            matches = re.findall(pattern, response, re.IGNORECASE)
            for match in matches:
                # Clean and normalize citation
                citation = match.strip()
                if citation and len(citation) > 1:
                    citations.add(citation)
        
        return sorted(list(citations))
    
    def _calculate_confidence(self, response: str, citations: List[str]) -> float:
        """Calculate response confidence based on heuristics"""
        confidence_factors = []
        
        # Length factor (reasonable length indicates completeness)
        length = len(response)
        if 100 <= length <= 2000:
            confidence_factors.append(0.8)
        elif length > 50:
            confidence_factors.append(0.6)
        else:
            confidence_factors.append(0.3)
        
        # Citation factor (citations indicate legal grounding)
        if len(citations) >= 2:
            confidence_factors.append(0.9)
        elif len(citations) == 1:
            confidence_factors.append(0.7)
        else:
            confidence_factors.append(0.5)
        
        # Structure factor (well-structured responses are more reliable)
        if ':' in response and ('§' in response or 'stk.' in response):
            confidence_factors.append(0.8)
        else:
            confidence_factors.append(0.6)
        
        # Uncertainty indicators (reduce confidence)
        uncertainty_words = ['måske', 'muligvis', 'sandsynligvis', 'usikker', 'ikke sikker']
        if any(word in response.lower() for word in uncertainty_words):
            confidence_factors.append(0.4)
        else:
            confidence_factors.append(0.7)
        
        return sum(confidence_factors) / len(confidence_factors)
    
    def format_multihop_response(self, answer: str, search_results: Dict, 
                                reasoning_path: List[str]) -> FormattedResponse:
        """
        Format multihop response with reasoning path
        
        Args:
            answer: Generated answer
            search_results: Search results from each hop
            reasoning_path: List of reasoning steps
            
        Returns:
            FormattedResponse with multihop metadata
        """
        # Format main answer
        formatted_answer = self._format_structured(answer)
        
        # Add reasoning section
        if reasoning_path:
            formatted_answer += "\n\n" + "="*50
            formatted_answer += "\nRÆSONNERINGSSTI:\n"
            for i, step in enumerate(reasoning_path, 1):
                formatted_answer += f"{i}. {step}\n"
        
        # Extract citations
        citations = self._extract_citations(answer)
        
        # Add citations from search results
        for hop_results in search_results.values():
            for doc in hop_results:
                if hasattr(doc, 'metadata'):
                    ref = doc.metadata.get('reference', '')
                    if ref and ref not in citations:
                        citations.append(ref)
        
        confidence = self._calculate_confidence(answer, citations)
        
        return FormattedResponse(
            content=formatted_answer,
            format_type=ResponseFormat.STRUCTURED,
            citations=citations,
            confidence=confidence,
            metadata={
                "response_type": "multihop",
                "reasoning_steps": len(reasoning_path),
                "search_hops": len(search_results),
                "total_documents": sum(len(docs) for docs in search_results.values()),
                "timestamp": time.time()
            }
        )
    
    def add_citations_section(self, response: FormattedResponse) -> FormattedResponse:
        """
        Add citations section to formatted response
        
        Args:
            response: FormattedResponse to enhance
            
        Returns:
            Enhanced FormattedResponse with citations section
        """
        if not response.citations:
            return response
        
        citations_section = "\n\n" + "="*50
        citations_section += "\nKILDER OG HENVISNINGER:\n"
        
        for i, citation in enumerate(response.citations, 1):
            citations_section += f"{i}. {citation}\n"
        
        enhanced_content = response.content + citations_section
        
        return FormattedResponse(
            content=enhanced_content,
            format_type=response.format_type,
            citations=response.citations,
            confidence=response.confidence,
            metadata={
                **response.metadata,
                "enhanced_with_citations": True
            }
        )
    
    def validate_response_quality(self, response: FormattedResponse) -> Dict[str, Any]:
        """
        Validate response quality
        
        Args:
            response: FormattedResponse to validate
            
        Returns:
            Quality assessment dictionary
        """
        issues = []
        quality_score = 1.0
        
        # Check length
        if len(response.content) < 50:
            issues.append("Response too short")
            quality_score -= 0.3
        elif len(response.content) > 3000:
            issues.append("Response very long")
            quality_score -= 0.1
        
        # Check citations
        if not response.citations:
            issues.append("No legal citations found")
            quality_score -= 0.2
        
        # Check confidence
        if response.confidence < 0.5:
            issues.append("Low confidence score")
            quality_score -= 0.2
        
        # Check for uncertainty indicators
        uncertainty_indicators = ['ved ikke', 'usikker', 'måske', 'muligvis']
        if any(indicator in response.content.lower() for indicator in uncertainty_indicators):
            issues.append("Contains uncertainty indicators")
            quality_score -= 0.1
        
        quality_score = max(0.0, quality_score)
        
        return {
            "quality_score": quality_score,
            "issues": issues,
            "is_acceptable": quality_score >= 0.6,
            "confidence": response.confidence,
            "citation_count": len(response.citations)
        } 