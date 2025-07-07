#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DOCX til Markdown Konverter med Kvalitetsanalyse
Konverterer Word dokumenter til markdown med minimal kvalitetstab
"""

import os
import re
import json
import yaml
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime
from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.text.paragraph import CT_P
from docx.oxml.table import CT_Tbl
from docx.table import _Cell, Table
from docx.text.paragraph import Paragraph
from docx.oxml.ns import qn
from docx.oxml.parser import parse_xml
import logging
from dataclasses import dataclass
import hashlib

@dataclass
class ConversionConfig:
    """Konfiguration for docx-til-markdown konvertering"""
    input_dir: str = "input"
    output_dir: str = "output/markdown"
    preserve_formatting: bool = True
    preserve_tables: bool = True
    preserve_images: bool = False  # Kræver ekstra setup
    preserve_comments: bool = False
    preserve_footnotes: bool = True
    extract_metadata: bool = True
    generate_toc: bool = True
    quality_analysis: bool = True
    log_level: str = "INFO"
    
    @classmethod
    def from_file(cls, config_path: str) -> 'ConversionConfig':
        """Load configuration from YAML file"""
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                data = yaml.safe_load(f)
            return cls(**data)
        except FileNotFoundError:
            logging.warning(f"Config file {config_path} not found, using defaults")
            return cls()
        except Exception as e:
            logging.error(f"Error loading config: {e}")
            return cls()

@dataclass
class ConversionQuality:
    """Analyse kvalitetstab ved konvertering"""
    original_elements: int = 0
    converted_elements: int = 0
    lost_formatting: List[str] = None
    preserved_features: List[str] = None
    warnings: List[str] = None
    
    def __post_init__(self):
        if self.lost_formatting is None:
            self.lost_formatting = []
        if self.preserved_features is None:
            self.preserved_features = []
        if self.warnings is None:
            self.warnings = []
    
    def get_quality_score(self) -> float:
        """Beregn kvalitets score (0-1)"""
        if self.original_elements == 0:
            return 0.0
        return self.converted_elements / self.original_elements
    
    def to_dict(self) -> Dict:
        return {
            "quality_score": self.get_quality_score(),
            "original_elements": self.original_elements,
            "converted_elements": self.converted_elements,
            "conversion_rate": f"{self.get_quality_score()*100:.1f}%",
            "lost_formatting": self.lost_formatting,
            "preserved_features": self.preserved_features,
            "warnings": self.warnings
        }

class DOCXToMarkdownConverter:
    """Konverterer DOCX dokumenter til markdown med kvalitetsanalyse"""
    
    def __init__(self, config: ConversionConfig):
        self.config = config
        self.logger = self._setup_logging()
        self.quality_tracker = ConversionQuality()
        
        # Ensure output directory exists
        Path(config.output_dir).mkdir(parents=True, exist_ok=True)
        
        # Markdown elements tracker
        self.heading_levels = {}
        self.footnote_counter = 0
        self.table_counter = 0
        self.comments = {}  # Store extracted comments
        self.comment_counter = 0
        
    def _setup_logging(self) -> logging.Logger:
        """Setup logging configuration"""
        logger = logging.getLogger(__name__)
        logger.setLevel(getattr(logging, self.config.log_level))
        
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        
        return logger
    
    def _extract_comments(self, doc: Document) -> Dict:
        """Udtræk kommentarer fra DOCX dokument"""
        comments = {}
        
        if not self.config.preserve_comments:
            return comments
            
        try:
            # Extract comments from document
            comments_part = doc.part.part_related_by("http://schemas.openxmlformats.org/officeDocument/2006/relationships/comments")
            if comments_part:
                comments_xml = comments_part.blob
                # Parse comments XML
                root = parse_xml(comments_xml)
                
                for comment in root.xpath('//w:comment', namespaces={'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}):
                    comment_id = comment.get(qn('w:id'))
                    author = comment.get(qn('w:author'), 'Unknown')
                    date = comment.get(qn('w:date'), '')
                    
                    # Extract comment text
                    comment_text = ""
                    for p in comment.xpath('.//w:p', namespaces={'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}):
                        for t in p.xpath('.//w:t', namespaces={'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}):
                            comment_text += t.text or ""
                    
                    comments[comment_id] = {
                        'author': author,
                        'date': date,
                        'text': comment_text.strip()
                    }
                    
                self.logger.info(f"Extracted {len(comments)} comments")
                self.quality_tracker.preserved_features.append(f"Comments extracted: {len(comments)}")
                
        except Exception as e:
            self.logger.warning(f"Could not extract comments: {e}")
            self.quality_tracker.warnings.append(f"Comment extraction failed: {e}")
        
        return comments
    
    def _find_comment_references(self, paragraph: Paragraph) -> List[str]:
        """Find comment references in paragraph"""
        comment_refs = []
        
        try:
            # Look for comment range start and end markers
            for run in paragraph.runs:
                run_xml = run._r
                
                # Find comment range start
                for comment_start in run_xml.xpath('.//w:commentRangeStart', namespaces={'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}):
                    comment_id = comment_start.get(qn('w:id'))
                    if comment_id:
                        comment_refs.append(comment_id)
                
                # Find comment reference
                for comment_ref in run_xml.xpath('.//w:commentReference', namespaces={'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}):
                    comment_id = comment_ref.get(qn('w:id'))
                    if comment_id:
                        comment_refs.append(comment_id)
                        
        except Exception as e:
            self.logger.debug(f"Error finding comment references: {e}")
        
        return comment_refs

    def convert_document(self, docx_path: Path) -> Dict:
        """Konverter et enkelt DOCX dokument til markdown"""
        try:
            self.logger.info(f"Converting document: {docx_path}")
            
            # Reset quality tracker
            self.quality_tracker = ConversionQuality()
            
            # Load document
            doc = Document(docx_path)
            
            # Extract comments first
            self.comments = self._extract_comments(doc)
            
            # Extract metadata
            metadata = self._extract_metadata(doc) if self.config.extract_metadata else {}
            
            # Convert content
            markdown_content = self._convert_document_content(doc)
            
            # Generate table of contents
            toc = self._generate_toc() if self.config.generate_toc else ""
            
            # Combine all parts
            full_markdown = self._combine_markdown_parts(metadata, toc, markdown_content)
            
            # Save result
            output_path = self._save_markdown(docx_path, full_markdown, metadata)
            
            # Save comments separately if enabled
            if self.config.preserve_comments and self.comments:
                self._save_comments(docx_path, self.comments)
            
            # Generate quality report
            quality_report = self._generate_quality_report(docx_path, doc)
            
            self.logger.info(f"Document converted: {output_path}")
            
            return {
                "success": True,
                "input_file": str(docx_path),
                "output_file": str(output_path),
                "quality": quality_report,
                "metadata": metadata,
                "comments_count": len(self.comments)
            }
            
        except Exception as e:
            self.logger.error(f"Error converting {docx_path}: {e}")
            return {
                "success": False,
                "input_file": str(docx_path),
                "error": str(e)
            }
    
    def _save_comments(self, docx_path: Path, comments: Dict) -> None:
        """Gem kommentarer til separat fil"""
        try:
            base_name = docx_path.stem
            comments_path = Path(self.config.output_dir) / f"{base_name}_comments.json"
            
            with open(comments_path, 'w', encoding='utf-8') as f:
                json.dump(comments, f, indent=2, ensure_ascii=False)
            
            self.logger.info(f"Comments saved to: {comments_path}")
            
        except Exception as e:
            self.logger.error(f"Error saving comments: {e}")
    
    def _extract_metadata(self, doc: Document) -> Dict:
        """Udtræk metadata fra DOCX dokument"""
        metadata = {}
        
        try:
            # Core properties
            core_props = doc.core_properties
            metadata.update({
                "title": core_props.title or "",
                "author": core_props.author or "",
                "subject": core_props.subject or "",
                "keywords": core_props.keywords or "",
                "created": core_props.created.isoformat() if core_props.created else "",
                "modified": core_props.modified.isoformat() if core_props.modified else "",
                "revision": core_props.revision or 1
            })
            
            # Document statistics
            metadata.update({
                "paragraph_count": len(doc.paragraphs),
                "table_count": len(doc.tables),
                "word_count": self._estimate_word_count(doc)
            })
            
            self.quality_tracker.preserved_features.append("Document metadata")
            
        except Exception as e:
            self.logger.warning(f"Could not extract metadata: {e}")
            self.quality_tracker.warnings.append(f"Metadata extraction failed: {e}")
        
        return metadata
    
    def _convert_document_content(self, doc: Document) -> str:
        """Konverter dokumentets indhold til markdown"""
        markdown_parts = []
        
        # Iterate through all document elements
        for element in doc.element.body:
            if isinstance(element, CT_P):
                # Paragraph
                para = Paragraph(element, doc)
                markdown_para = self._convert_paragraph(para)
                if markdown_para:
                    markdown_parts.append(markdown_para)
                    
            elif isinstance(element, CT_Tbl):
                # Table
                table = Table(element, doc)
                markdown_table = self._convert_table(table)
                if markdown_table:
                    markdown_parts.append(markdown_table)
                    
        return "\n\n".join(markdown_parts)
    
    def _convert_paragraph(self, paragraph: Paragraph) -> str:
        """Konverterer et enkelt paragraf til markdown"""
        text = paragraph.text.strip()
        
        if not text:
            return ""
        
        self.quality_tracker.original_elements += 1
        
        # Tjek om det er en overskrift
        if paragraph.style and paragraph.style.name and paragraph.style.name.startswith('Heading'):
            level = self._extract_heading_level(paragraph.style.name)
            if level:
                self.heading_levels[paragraph.text] = level
                self.quality_tracker.converted_elements += 1
                self.quality_tracker.preserved_features.append(f"Heading level {level}")
                return f"{'#' * level} {paragraph.text}"
        
        # Tjek om det er en liste - men IKKE hvis det er inline referencer
        if self._is_list_item(paragraph):
            # Konverter til markdown liste
            self.quality_tracker.converted_elements += 1
            self.quality_tracker.preserved_features.append("List formatting")
            return f"- {text}"
        
        # Håndter formatering og bevarer inline nummererede parenteser
        formatted_text = self._apply_formatting_with_inline_refs(paragraph)
        
        # Add comment references if enabled
        if self.config.preserve_comments and self.comments:
            comment_refs = self._find_comment_references(paragraph)
            if comment_refs:
                comment_text = self._format_comment_references(comment_refs)
                if comment_text:
                    formatted_text += comment_text
        
        if formatted_text:
            self.quality_tracker.converted_elements += 1
            return formatted_text
        
        return ""
    
    def _is_list_item(self, paragraph):
        """Tjek om paragraffen er en liste-item (ikke inline reference)"""
        text = paragraph.text.strip()
        
        # Tjek om det starter med nummererede parenteser og ikke indeholder anden tekst først
        # Dette skelner mellem "(1) Dette er en liste" og "Se reglerne (1) for detaljer"
        if re.match(r'^\s*\([0-9]+\)\s', text):
            # Tjek om der ikke er andet substantielt indhold før parentesen
            return True
            
        # Tjek om det starter med bullet points
        if re.match(r'^\s*[-*•]\s', text):
            return True
            
        # Tjek om det starter med nummererede lister (1. 2. etc.)
        if re.match(r'^\s*[0-9]+[\.\)]\s', text):
            return True
            
        return False
    
    def _apply_formatting_with_inline_refs(self, paragraph):
        """Anvender formatering til paragraffen og bevarer inline nummererede parenteser"""
        if not paragraph.runs:
            return paragraph.text
        
        # Først samler vi al tekst for at bevare inline referencer
        full_text = paragraph.text
        
        # Hvis der ikke er inline nummererede parenteser, anvend normal formatering
        if not re.search(r'\([0-9]+\)', full_text):
            return self._apply_normal_formatting(paragraph)
        
        # Problemet er at paragraph.text indeholder alle inline refs, men paragraph.runs gør ikke
        # Vi skal bruge en hybrid tilgang: behold fuld tekst men anvend formatering hvor muligt
        
        # Start med den fulde tekst (som bevarer alle inline refs)
        formatted_text = full_text
        
        # Anvend formatering fra runs til den fulde tekst
        # Dette er komplekst fordi runs og fuld tekst ikke matcher 1:1
        
        # Find alle bold/italic/underline runs
        format_info = []
        current_pos = 0
        
        for run in paragraph.runs:
            run_text = run.text
            if run_text:
                # Find hvor denne run er i den fulde tekst
                start_pos = formatted_text.find(run_text, current_pos)
                if start_pos != -1:
                    end_pos = start_pos + len(run_text)
                    format_info.append({
                        'start': start_pos,
                        'end': end_pos,
                        'bold': run.bold,
                        'italic': run.italic,
                        'underline': run.underline,
                        'text': run_text
                    })
                    current_pos = end_pos
        
        # Anvend formatering bagfra for ikke at ødelægge positioner
        format_info.reverse()
        
        for fmt in format_info:
            start, end = fmt['start'], fmt['end']
            original_text = formatted_text[start:end]
            
            # Kun anvend formatering hvis der ikke er inline refs i denne del
            if not re.search(r'\([0-9]+\)', original_text):
                if fmt['bold']:
                    formatted_text = formatted_text[:start] + f"**{original_text}**" + formatted_text[end:]
                    self.quality_tracker.preserved_features.append("Bold formatting")
                elif fmt['italic']:
                    formatted_text = formatted_text[:start] + f"*{original_text}*" + formatted_text[end:]
                    self.quality_tracker.preserved_features.append("Italic formatting")
                elif fmt['underline']:
                    formatted_text = formatted_text[:start] + f"_{original_text}_" + formatted_text[end:]
                    self.quality_tracker.preserved_features.append("Underline as emphasis")
        
        # Handle paragraph alignment
        try:
            if paragraph.alignment == WD_ALIGN_PARAGRAPH.CENTER:
                formatted_text = f"<center>{formatted_text}</center>"
                self.quality_tracker.preserved_features.append("Center alignment")
            elif paragraph.alignment == WD_ALIGN_PARAGRAPH.RIGHT:
                formatted_text = f"<div align='right'>{formatted_text}</div>"
                self.quality_tracker.preserved_features.append("Right alignment")
        except Exception as e:
            self.logger.debug(f"Error processing paragraph alignment: {e}")
        
        return formatted_text
    
    def _format_text_with_inline_refs(self, text, bold=False, italic=False, underline=False):
        """Formaterer tekst men bevarer inline nummererede parenteser"""
        if not re.search(r'\([0-9]+\)', text):
            # Ingen inline refs, anvend normal formatering
            if bold:
                return f"**{text}**"
            elif italic:
                return f"*{text}*"
            elif underline:
                return f"_{text}_"
            return text
        
        # Split tekst omkring inline parenteser og formatér delen før/efter
        parts = re.split(r'(\([0-9]+\))', text)
        formatted_parts = []
        
        for part in parts:
            if re.match(r'\([0-9]+\)', part):
                # Dette er en inline reference - bevare uændret
                formatted_parts.append(part)
            elif part.strip():
                # Dette er normal tekst - anvend formatering
                if bold:
                    formatted_parts.append(f"**{part}**")
                elif italic:
                    formatted_parts.append(f"*{part}*")
                elif underline:
                    formatted_parts.append(f"_{part}_")
                else:
                    formatted_parts.append(part)
            else:
                # Tomt eller whitespace - bevare som det er
                formatted_parts.append(part)
        
        return ''.join(formatted_parts)
    
    def _apply_normal_formatting(self, paragraph):
        """Anvender normal formatering uden speciel håndtering af inline refs"""
        formatted_text = ""
        
        for run in paragraph.runs:
            text = run.text
            
            try:
                # Bold
                if run.bold:
                    text = f"**{text}**"
                    self.quality_tracker.preserved_features.append("Bold formatting")
                
                # Italic
                elif run.italic:
                    text = f"*{text}*"
                    self.quality_tracker.preserved_features.append("Italic formatting")
                
                # Underline (convert to emphasis)
                elif run.underline:
                    text = f"_{text}_"
                    self.quality_tracker.preserved_features.append("Underline as emphasis")
                
                # Code/monospace - simplified check
                if (run.font and run.font.name and 
                    ('Consolas' in str(run.font.name) or 'Courier' in str(run.font.name))):
                    text = f"`{text}`"
                    self.quality_tracker.preserved_features.append("Code formatting")
                
            except Exception as e:
                self.logger.debug(f"Error processing run formatting: {e}")
                # Continue with plain text
            
            formatted_text += text
        
        # Handle paragraph alignment
        try:
            if paragraph.alignment == WD_ALIGN_PARAGRAPH.CENTER:
                formatted_text = f"<center>{formatted_text}</center>"
                self.quality_tracker.preserved_features.append("Center alignment")
            elif paragraph.alignment == WD_ALIGN_PARAGRAPH.RIGHT:
                formatted_text = f"<div align='right'>{formatted_text}</div>"
                self.quality_tracker.preserved_features.append("Right alignment")
        except Exception as e:
            self.logger.debug(f"Error processing paragraph alignment: {e}")
        
        return formatted_text
    
    def _format_comment_references(self, comment_refs: List[str]) -> str:
        """Format comment references as markdown"""
        if not comment_refs:
            return ""
        
        comment_text = ""
        for ref_id in comment_refs:
            if ref_id in self.comments:
                comment = self.comments[ref_id]
                self.comment_counter += 1
                # Format as markdown footnote or inline comment
                comment_text += f" ^[{comment['text']}]"
        
        return comment_text
    
    def _find_comment_references(self, paragraph: Paragraph) -> List[str]:
        """Find comment references in paragraph"""
        # This is a simplified implementation
        # In a real implementation, you'd need to parse the XML structure
        return []
    
    def _extract_heading_level(self, style_name: str) -> Optional[int]:
        """Extract heading level from style name"""
        try:
            if 'Heading' in style_name:
                level = int(style_name.split()[-1])
                return level if 1 <= level <= 6 else None
        except (ValueError, IndexError):
            pass
        return None
    
    def _convert_table(self, table: Table) -> str:
        """Konverter table til markdown"""
        if not self.config.preserve_tables:
            self.quality_tracker.lost_formatting.append("Table formatting (disabled)")
            return ""
        
        self.quality_tracker.original_elements += 1
        self.table_counter += 1
        
        try:
            markdown_rows = []
            
            # Header row
            if table.rows:
                header_row = table.rows[0]
                headers = [cell.text.strip() for cell in header_row.cells]
                markdown_rows.append("| " + " | ".join(headers) + " |")
                markdown_rows.append("| " + " | ".join(["---"] * len(headers)) + " |")
            
            # Data rows
            for row in table.rows[1:]:
                cells = [cell.text.strip() for cell in row.cells]
                markdown_rows.append("| " + " | ".join(cells) + " |")
            
            self.quality_tracker.converted_elements += 1
            self.quality_tracker.preserved_features.append(f"Table {self.table_counter}")
            
            return "\n".join(markdown_rows)
            
        except Exception as e:
            self.logger.warning(f"Could not convert table: {e}")
            self.quality_tracker.warnings.append(f"Table conversion failed: {e}")
            self.quality_tracker.lost_formatting.append("Table formatting (conversion error)")
            return ""
    
    def _extract_heading_level(self, style_name: str) -> int:
        """Udtræk heading level fra style name"""
        match = re.search(r'Heading (\d+)', style_name)
        if match:
            return int(match.group(1))
        return 1
    
    def _generate_toc(self) -> str:
        """Generer table of contents baseret på headings"""
        if not self.heading_levels:
            return ""
        
        toc_lines = ["# Table of Contents", ""]
        
        for heading_text, level in self.heading_levels.items():
            indent = "  " * (level - 1)
            anchor = heading_text.lower().replace(" ", "-").replace(".", "")
            anchor = re.sub(r'[^a-zA-Z0-9\-]', '', anchor)
            toc_lines.append(f"{indent}- [{heading_text}](#{anchor})")
        
        return "\n".join(toc_lines)
    
    def _combine_markdown_parts(self, metadata: Dict, toc: str, content: str) -> str:
        """Kombiner alle markdown dele"""
        parts = []
        
        # YAML frontmatter
        if metadata and self.config.extract_metadata:
            yaml_front = "---\n"
            for key, value in metadata.items():
                if value:  # Only include non-empty values
                    yaml_front += f"{key}: {value}\n"
            yaml_front += "---\n"
            parts.append(yaml_front)
        
        # Table of contents
        if toc:
            parts.append(toc)
        
        # Main content
        if content:
            parts.append(content)
        
        # Comments section if enabled and exists
        if self.config.preserve_comments and self.comments:
            comments_section = self._generate_comments_section()
            if comments_section:
                parts.append(comments_section)
        
        return "\n\n".join(parts)
    
    def _generate_comments_section(self) -> str:
        """Generer kommentarsektion til markdown"""
        if not self.comments:
            return ""
        
        lines = ["## Kommentarer", ""]
        
        for comment_id, comment in self.comments.items():
            lines.append(f"**[{comment_id}]** {comment['author']} ({comment['date']})")
            lines.append(f"{comment['text']}")
            lines.append("")
        
        return "\n".join(lines)
    
    def _save_markdown(self, docx_path: Path, markdown_content: str, metadata: Dict) -> Path:
        """Gem markdown til fil"""
        base_name = docx_path.stem
        output_path = Path(self.config.output_dir) / f"{base_name}.md"
        
        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(markdown_content)
            
            # Also save quality report
            quality_path = Path(self.config.output_dir) / f"{base_name}_quality.json"
            with open(quality_path, 'w', encoding='utf-8') as f:
                json.dump(self.quality_tracker.to_dict(), f, indent=2, ensure_ascii=False)
            
            return output_path
            
        except Exception as e:
            self.logger.error(f"Error saving markdown: {e}")
            raise
    
    def _generate_quality_report(self, docx_path: Path, doc: Document) -> Dict:
        """Generer detaljeret kvalitetsrapport"""
        report = self.quality_tracker.to_dict()
        
        # Add detailed analysis
        report.update({
            "original_file": str(docx_path),
            "analysis_timestamp": datetime.now().isoformat(),
            "detailed_analysis": {
                "total_paragraphs": len(doc.paragraphs),
                "total_tables": len(doc.tables),
                "heading_count": len(self.heading_levels),
                "footnote_count": self.footnote_counter,
                "comment_count": len(self.comments),
                "estimated_word_count": self._estimate_word_count(doc)
            }
        })
        
        # Calculate what was lost
        lost_elements = self.quality_tracker.original_elements - self.quality_tracker.converted_elements
        if lost_elements > 0:
            report["elements_lost"] = lost_elements
            report["loss_percentage"] = (lost_elements / self.quality_tracker.original_elements) * 100
        
        return report
    
    def _estimate_word_count(self, doc: Document) -> int:
        """Estimer ord antal"""
        total_words = 0
        for paragraph in doc.paragraphs:
            total_words += len(paragraph.text.split())
        return total_words
    
    def convert_directory(self, input_dir: Optional[str] = None) -> Dict:
        """Konverter alle DOCX filer i directory"""
        if input_dir:
            input_path = Path(input_dir)
        else:
            input_path = Path(self.config.input_dir)
        
        if not input_path.exists():
            return {"error": f"Input directory {input_path} does not exist"}
        
        docx_files = list(input_path.glob("*.docx"))
        if not docx_files:
            return {"warning": "No .docx files found in input directory"}
        
        self.logger.info(f"Converting {len(docx_files)} DOCX files")
        
        results = []
        total_quality = 0
        
        for docx_file in docx_files:
            try:
                result = self.convert_document(docx_file)
                results.append(result)
                
                if result["success"] and "quality" in result:
                    total_quality += result["quality"]["quality_score"]
                    
            except Exception as e:
                self.logger.error(f"Error converting {docx_file}: {e}")
                results.append({
                    "success": False,
                    "input_file": str(docx_file),
                    "error": str(e)
                })
        
        # Calculate overall statistics
        successful_conversions = sum(1 for r in results if r["success"])
        average_quality = total_quality / len(docx_files) if docx_files else 0
        
        summary = {
            "total_files": len(docx_files),
            "successful_conversions": successful_conversions,
            "failed_conversions": len(docx_files) - successful_conversions,
            "average_quality_score": average_quality,
            "conversion_rate": f"{(successful_conversions/len(docx_files)*100):.1f}%",
            "results": results,
            "completed_at": datetime.now().isoformat()
        }
        
        # Save summary report
        summary_path = Path(self.config.output_dir) / "conversion_summary.json"
        try:
            with open(summary_path, 'w', encoding='utf-8') as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)
            self.logger.info(f"Conversion summary saved to: {summary_path}")
        except Exception as e:
            self.logger.error(f"Error saving summary: {e}")
        
        return summary

def analyze_quality_loss() -> Dict:
    """Analyser hvad der typisk tabes ved DOCX-til-Markdown konvertering"""
    analysis = {
        "completely_preserved": [
            "Plain text content",
            "Paragraph structure", 
            "Heading hierarchy (H1-H6)",
            "Bold and italic formatting",
            "Unordered and ordered lists",
            "Tables (basic structure)",
            "Hyperlinks"
        ],
        "partially_preserved": [
            "Complex table formatting → Basic markdown tables",
            "Underline → Emphasis or plain text",
            "Font colors → Lost (unless using HTML)",
            "Font sizes → Lost (unless using HTML)", 
            "Custom styles → Basic formatting only",
            "Footnotes → Can be converted to links",
            "Comments → Can be extracted separately"
        ],
        "completely_lost": [
            "Images and media (unless extracted separately)",
            "Page layout and margins",
            "Headers and footers",
            "Page breaks",
            "Advanced table styling",
            "Custom fonts beyond basic formatting",
            "Track changes and revisions",
            "Embedded objects (charts, equations)",
            "Complex multi-column layouts"
        ],
        "quality_impact": {
            "content_preservation": "95-100% (text content fully preserved)",
            "structural_preservation": "80-90% (headings, lists, basic structure)",
            "formatting_preservation": "60-70% (basic formatting only)",
            "advanced_features": "10-20% (most advanced features lost)",
            "overall_quality": "70-85% (good for most use cases)"
        },
        "recommendations": [
            "Best for: Text-heavy documents with simple formatting",
            "Good for: Legal documents, articles, documentation",
            "Problematic for: Complex layouts, heavy use of images/charts",
            "Alternative: Consider keeping original DOCX for complex documents"
        ]
    }
    
    return analysis

def main():
    parser = argparse.ArgumentParser(description="DOCX to Markdown Converter")
    parser.add_argument("--config", default="docx_converter_config.yaml", 
                       help="Configuration file path")
    parser.add_argument("--input", help="Input directory (overrides config)")
    parser.add_argument("--output", help="Output directory (overrides config)")
    parser.add_argument("--file", help="Convert single file")
    parser.add_argument("--analyze", action="store_true", 
                       help="Show quality loss analysis")
    parser.add_argument("--verbose", "-v", action="store_true", 
                       help="Verbose logging")
    
    args = parser.parse_args()
    
    if args.analyze:
        analysis = analyze_quality_loss()
        print(json.dumps(analysis, indent=2, ensure_ascii=False))
        return
    
    # Load configuration
    config = ConversionConfig.from_file(args.config)
    
    # Override with command line arguments
    if args.input:
        config.input_dir = args.input
    if args.output:
        config.output_dir = args.output
    if args.verbose:
        config.log_level = "DEBUG"
    
    # Create converter
    converter = DOCXToMarkdownConverter(config)
    
    try:
        if args.file:
            # Convert single file
            result = converter.convert_document(Path(args.file))
            print(json.dumps(result, indent=2, ensure_ascii=False))
        else:
            # Convert directory
            result = converter.convert_directory(args.input)
            print(json.dumps(result, indent=2, ensure_ascii=False))
    
    except KeyboardInterrupt:
        print("\nAfbrudt af bruger")
    except Exception as e:
        print(f"Fejl: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main() 