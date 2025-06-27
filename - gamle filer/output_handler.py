#!/usr/bin/env python3
"""
OUTPUT HANDLER - Gem RAG svar til markdown filer
Fanger alt terminal output og gemmer det i output_svar mappen
"""

import os
import re
from datetime import datetime
from typing import Dict, Any, Optional
import json

class RAGOutputHandler:
    """
    Handler til at gemme RAG outputs i strukturerede markdown filer
    """
    
    def __init__(self, output_dir: str = "output_svar"):
        """
        Initialize output handler
        
        Args:
            output_dir: Directory to save output files
        """
        # 🚨 FIX: Use absolute path to ensure consistent directory
        if output_dir == "output_svar":  # Default case
            # Always use JAILA/output_svar regardless of working directory
            script_dir = os.path.dirname(os.path.abspath(__file__))
            self.output_dir = os.path.join(script_dir, "output_svar")
        else:
            self.output_dir = output_dir
            
        self.ensure_output_dir()
    
    def ensure_output_dir(self):
        """Sikr at output directory eksisterer"""
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir, exist_ok=True)
    
    def save_rag_response(self, question: str, result: Dict[Any, Any], 
                         reasoning_steps: Optional[str] = None,
                         token_info: Optional[str] = None) -> str:
        """
        Gem RAG response til markdown fil
        
        Args:
            question: Det stillede spørgsmål
            result: RAG result dictionary
            reasoning_steps: Optional reasoning steps text
            token_info: Optional token usage info
            
        Returns:
            Filename of saved file
        """
        # Generate filename baseret på timestamp og spørgsmål
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Clean question for filename (remove special chars)
        clean_question = re.sub(r'[^\w\s-]', '', question)
        clean_question = re.sub(r'[-\s]+', '_', clean_question)
        clean_question = clean_question[:50]  # Limit length
        
        filename = f"{timestamp}_{clean_question}.md"
        filepath = os.path.join(self.output_dir, filename)
        
        # Build markdown content
        markdown_content = self._build_markdown_content(
            question, result, reasoning_steps, token_info, timestamp
        )
        
        # Save to file
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(markdown_content)
        
        print(f"📄 RAG output gemt: {filename}")
        return filename
    
    def _build_markdown_content(self, question: str, result: Dict, 
                               reasoning_steps: Optional[str],
                               token_info: Optional[str],
                               timestamp: str) -> str:
        """Build formateret markdown content"""
        
        # Header
        markdown = f"""# 🤖 RAG SYSTEM OUTPUT

**Tidspunkt:** {datetime.now().strftime("%d/%m/%Y %H:%M:%S")}  
**Session ID:** {timestamp}

---

## ❓ SPØRGSMÅL

{question}

---

## 💬 SVAR

{result.get('answer', 'Intet svar genereret')}

---

## 📊 METADATA

"""
        
        # Add metadata table
        markdown += f"""| Parameter | Værdi |
|-----------|-------|
| **Multihop brugt** | {'Ja' if result.get('multihop_used', False) else 'Nej'} |
| **Antal kilder** | {result.get('document_count', 0)} dokumenter |
| **Confidence** | {result.get('confidence', 0.0):.1%} |
| **Response tid** | {result.get('response_time', 0.0):.1f}s |
| **Model** | {result.get('model_used', 'N/A')} |
| **Hops udført** | {result.get('hops_performed', 0)} |

"""
        
        # Add reasoning path if available
        if result.get('reasoning_path'):
            markdown += """---

## 🧠 REASONING PATH

"""
            for i, step in enumerate(result['reasoning_path'], 1):
                step_name = step.get('step', 'Unknown')
                docs_found = step.get('documents_found', 0)
                timestamp_step = step.get('timestamp', 0.0)
                
                markdown += f"**{i}. {step_name.upper()}**\n"
                markdown += f"- Dokumenter fundet: {docs_found}\n"
                markdown += f"- Tidsstempel: {timestamp_step:.1f}s\n\n"
        
        # Add reasoning steps if provided
        if reasoning_steps:
            markdown += f"""---

## 🔍 REASONING STEPS

```
{reasoning_steps}
```

"""
        
        # Add token information
        if token_info:
            markdown += f"""---

## 💰 TOKEN USAGE

```
{token_info}
```

"""
        
        # Add token usage from result if available
        if result.get('token_usage'):
            token_data = result['token_usage']
            markdown += f"""---

## 💰 DETALJERET TOKEN INFO

| Metric | Værdi |
|--------|-------|
| **Tokens denne query** | {token_data.get('tokens_this_question', 0):,} |
| **Cost denne query** | ${token_data.get('cost_this_question', 0.0):.4f} USD ({token_data.get('cost_this_question', 0.0) * 6.7:.3f} DKK) |
| **Session total tokens** | {token_data.get('total_session_tokens', 0):,} |
| **Session total cost** | ${token_data.get('total_session_cost', 0.0):.4f} USD ({token_data.get('total_session_cost', 0.0) * 6.7:.2f} DKK) |

"""
        
        # Add sources
        if result.get('sources'):
            markdown += """---

## 📚 KILDER

"""
            for i, source in enumerate(result['sources'], 1):
                markdown += f"""### {i}. {source.get('title', 'Ingen titel')}

- **Reference:** {source.get('reference', 'N/A')}
- **Type:** {source.get('type', 'N/A')}
- **Chunk ID:** `{source.get('chunk_id', 'N/A')}`

**Preview:**
> {source.get('text_preview', 'Ingen preview tilgængelig')}

"""
        
        # Add documents per hop if multihop
        if result.get('documents_per_hop'):
            hop_data = result['documents_per_hop']
            markdown += """---

## 🔀 MULTIHOP DOKUMENTER

"""
            for hop, count in hop_data.items():
                if count > 0:
                    markdown += f"- **{hop.upper()}:** {count} dokumenter\n"
        
        # Add configuration if available
        if result.get('config'):
            config = result['config']
            markdown += f"""---

## ⚙️ KONFIGURATION

- **Max hops:** {config.get('max_hops', 'N/A')}
- **Max docs per hop:** {config.get('max_docs_per_hop', 'N/A')}
- **Multihop enabled:** {'Ja' if config.get('enable_multihop', False) else 'Nej'}

"""
        
        # Footer
        markdown += """---

*Genereret af Multihop Juridisk RAG System*  
*Powered by GPT-4o-2024-08-06 + Weaviate*
"""
        
        return markdown
    
    def save_simple_output(self, content: str, filename_prefix: str = "output") -> str:
        """
        Gem simpelt text output til fil
        
        Args:
            content: Content to save
            filename_prefix: Prefix for filename
            
        Returns:
            Filename of saved file
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{filename_prefix}_{timestamp}.md"
        filepath = os.path.join(self.output_dir, filename)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(content)
        
        print(f"📄 Output gemt: {filename}")
        return filename
    
    def list_saved_outputs(self) -> list:
        """List alle gemte output filer"""
        if not os.path.exists(self.output_dir):
            return []
        
        files = [f for f in os.listdir(self.output_dir) if f.endswith('.md')]
        files.sort(reverse=True)  # Newest first
        return files
    
    def get_latest_output(self) -> Optional[str]:
        """Get path til seneste output fil"""
        files = self.list_saved_outputs()
        if files:
            return os.path.join(self.output_dir, files[0])
        return None

# Global output handler instance
_global_output_handler: Optional[RAGOutputHandler] = None

def get_output_handler() -> RAGOutputHandler:
    """Get global output handler instance"""
    global _global_output_handler
    if _global_output_handler is None:
        _global_output_handler = RAGOutputHandler()
    return _global_output_handler

def save_rag_output(question: str, result: Dict, reasoning_steps: str = None, token_info: str = None) -> str:
    """Convenience function to save RAG output"""
    handler = get_output_handler()
    return handler.save_rag_response(question, result, reasoning_steps, token_info) 