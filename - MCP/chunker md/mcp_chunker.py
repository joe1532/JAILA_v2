#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Robust MCP-Specifik LBKG Chunker med Fallback, Validation og Intelligent Cache
Håndterer alle AI fejl gracefully og validerer output kvalitet
"""

import os
import re
import json
import uuid
import yaml
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import hashlib
import openai
import time
import jsonschema
from jsonschema import validate, ValidationError
from dataclasses import dataclass, field
from threading import Lock
from collections import defaultdict
import asyncio
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import multiprocessing

# Markdown parsing classes
@dataclass
class MarkdownChunk:
    """Represents a markdown-based legal chunk"""
    header_level: int
    header_text: str
    content: str
    line_start: int
    line_end: int
    hierarchy_path: List[str]
    chunk_type: str  # "afsnit", "paragraf", "stykke", "punkt", "note"
    section_info: Dict[str, str]
    note_references: List[Dict[str, str]]

@dataclass 
class MarkdownSection:
    """Represents a hierarchical section in markdown"""
    level: int
    title: str
    content: str
    subsections: List['MarkdownSection']
    line_start: int
    line_end: int

class MarkdownLegalParser:
    """Parser for Danish legal documents in markdown format"""
    
    def __init__(self):
        self.header_patterns = {
            1: r'^#\s*$',  # Main sections
            2: r'^##\s*$',  # Paragraphs  
            3: r'^###\s*$',  # Subsections (stk.)
            4: r'^####\s*$'  # Points/numbers
        }
        self.note_pattern = r'\((\d+)\)'
        self.paragraph_pattern = r'§\s*(\d+[A-Z]*)'
        self.stk_pattern = r'Stk\.\s*(\d+)'
        
    def parse_document(self, content: str) -> List[MarkdownChunk]:
        """Parse markdown document into hierarchical chunks"""
        lines = content.split('\n')
        chunks = []
        current_hierarchy = ['', '', '', '']  # Track current path at each level
        
        i = 0
        while i < len(lines):
            line = lines[i].strip()
            
            # Check for markdown headers
            header_level = self._get_header_level(line)
            if header_level > 0:
                # Found header, process the chunk
                chunk_start = i
                content_start = i + 1
                
                # Skip empty line after header if present
                if content_start < len(lines) and not lines[content_start].strip():
                    content_start += 1
                
                # Find content until next header or end
                content_lines = []
                j = content_start
                
                while j < len(lines):
                    if self._get_header_level(lines[j].strip()) > 0:
                        break
                    content_lines.append(lines[j])
                    j += 1
                
                # Extract content and create chunk
                chunk_content = '\n'.join(content_lines).strip()
                if chunk_content:  # Only create chunk if there's content
                    
                    # Get header content (next non-empty line after header marker)
                    header_text = ""
                    if content_start < len(lines):
                        header_text = lines[content_start].strip()
                    
                    # Update hierarchy path
                    current_hierarchy[header_level - 1] = header_text
                    for k in range(header_level, 4):
                        current_hierarchy[k] = ''
                    
                    # Determine chunk type and extract section info
                    chunk_type, section_info = self._analyze_chunk_type(header_text, header_level)
                    
                    # Detect note references
                    note_refs = self._extract_note_references(chunk_content)
                    
                    chunk = MarkdownChunk(
                        header_level=header_level,
                        header_text=header_text,
                        content=chunk_content,
                        line_start=chunk_start,
                        line_end=j-1,
                        hierarchy_path=[h for h in current_hierarchy if h],
                        chunk_type=chunk_type,
                        section_info=section_info,
                        note_references=note_refs
                    )
                    chunks.append(chunk)
                
                i = j - 1  # Continue from where we left off
            
            i += 1
        
        return chunks
    
    def _get_header_level(self, line: str) -> int:
        """Get markdown header level (1-4) or 0 if not a header"""
        for level, pattern in self.header_patterns.items():
            if re.match(pattern, line):
                return level
        return 0
    
    def _analyze_chunk_type(self, header_text: str, level: int) -> Tuple[str, Dict[str, str]]:
        """Analyze chunk type and extract section information"""
        section_info = {}
        
        if level == 1:
            # Main section (AFSNIT)
            chunk_type = "afsnit"
            if "AFSNIT" in header_text:
                section_info["afsnit"] = header_text
                
        elif level == 2:
            # Paragraph (§)
            chunk_type = "paragraf"
            para_match = re.search(self.paragraph_pattern, header_text)
            if para_match:
                section_info["paragraf"] = para_match.group(1)
                
        elif level == 3:
            # Subsection (Stk.)
            chunk_type = "stykke"
            stk_match = re.search(self.stk_pattern, header_text)
            if stk_match:
                section_info["stykke"] = stk_match.group(1)
                
        elif level == 4:
            # Point/number
            chunk_type = "punkt"
            # Extract number if present
            if re.match(r'^\d+', header_text):
                section_info["nummer"] = re.match(r'^(\d+)', header_text).group(1)
        
        else:
            chunk_type = "ukategoriseret"
            
        return chunk_type, section_info
    
    def _extract_note_references(self, content: str) -> List[Dict[str, str]]:
        """Extract note references from content"""
        note_refs = []
        for match in re.finditer(self.note_pattern, content):
            note_refs.append({
                "note_number": match.group(1),
                "char_offset": match.start(),
                "context": content[max(0, match.start()-20):match.end()+20]
            })
        return note_refs

# Konfiguration
@dataclass
class ChunkerConfig:
    """Konfiguration for MCP Chunker"""
    input_dir: str = "input"
    output_dir: str = "output"
    cache_dir: str = "cache"
    raw_cache_dir: str = "cache/raw"
    schema_dir: str = "schemas"
    model_name: str = "gpt-4.1-nano-2025-04-14"
    max_retries: int = 3
    retry_delay: float = 1.0
    rate_limit_requests_per_minute: int = 60
    rate_limit_tokens_per_minute: int = 100000
    chunk_size_min: int = 100
    chunk_size_max: int = 2000
    log_level: str = "INFO"
    enable_async: bool = True
    max_workers: int = 4
    enable_parallel_processing: bool = True
    enable_resume: bool = True
    batch_size: int = 10
    progress_bar: bool = True
    
    @classmethod
    def from_file(cls, config_path: str) -> 'ChunkerConfig':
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
class ProcessingMetrics:
    """Metrics for tracking processing performance"""
    total_documents: int = 0
    total_chunks: int = 0
    successful_chunks: int = 0
    failed_chunks: int = 0
    cached_chunks: int = 0
    processing_time: float = 0.0
    api_calls: int = 0
    api_errors: int = 0
    start_time: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> Dict:
        return {
            "total_documents": self.total_documents,
            "total_chunks": self.total_chunks,
            "successful_chunks": self.successful_chunks,
            "failed_chunks": self.failed_chunks,
            "cached_chunks": self.cached_chunks,
            "processing_time": self.processing_time,
            "api_calls": self.api_calls,
            "api_errors": self.api_errors,
            "success_rate": self.successful_chunks / max(self.total_chunks, 1) * 100,
            "cache_hit_rate": self.cached_chunks / max(self.total_chunks, 1) * 100,
            "error_rate": self.api_errors / max(self.api_calls, 1) * 100,
            "chunks_per_second": self.total_chunks / max(self.processing_time, 1),
            "start_time": self.start_time.isoformat()
        }

@dataclass
class BatchProgress:
    """Progress tracking for batch processing"""
    total_documents: int = 0
    processed_documents: int = 0
    total_chunks: int = 0
    processed_chunks: int = 0
    failed_chunks: int = 0
    current_document: str = ""
    estimated_time_remaining: float = 0.0
    
    def update_document(self, document_name: str, total_chunks: int):
        """Update progress for new document"""
        self.current_document = document_name
        self.total_chunks += total_chunks
        
    def update_chunk(self, success: bool = True):
        """Update progress for processed chunk"""
        self.processed_chunks += 1
        if not success:
            self.failed_chunks += 1
    
    def complete_document(self):
        """Mark document as completed"""
        self.processed_documents += 1
        self.current_document = ""
    
    def get_progress_dict(self) -> Dict:
        """Get progress as dictionary"""
        return {
            "documents": {
                "processed": self.processed_documents,
                "total": self.total_documents,
                "percentage": (self.processed_documents / max(self.total_documents, 1)) * 100
            },
            "chunks": {
                "processed": self.processed_chunks,
                "total": self.total_chunks,
                "failed": self.failed_chunks,
                "percentage": (self.processed_chunks / max(self.total_chunks, 1)) * 100
            },
            "current_document": self.current_document,
            "estimated_time_remaining": self.estimated_time_remaining
        }

class RateLimiter:
    """Rate limiter for API calls"""
    
    def __init__(self, requests_per_minute: int = 30, tokens_per_minute: int = 50000):
        self.requests_per_minute = requests_per_minute
        self.tokens_per_minute = tokens_per_minute
        self.request_times = []
        self.token_usage = []
        self.lock = Lock()
        
    def acquire(self, estimated_tokens: int = 1000) -> bool:
        """Acquire permission for API call"""
        with self.lock:
            now = time.time()
            
            # Clean old entries
            self.request_times = [t for t in self.request_times if now - t < 60]
            self.token_usage = [(t, tokens) for t, tokens in self.token_usage if now - t < 60]
            
            # Check limits
            if len(self.request_times) >= self.requests_per_minute:
                return False
                
            total_tokens = sum(tokens for _, tokens in self.token_usage)
            if total_tokens + estimated_tokens > self.tokens_per_minute:
                return False
            
            # Record usage
            self.request_times.append(now)
            self.token_usage.append((now, estimated_tokens))
            return True
    
    def get_wait_time(self) -> float:
        """Get time to wait before next request"""
        with self.lock:
            if not self.request_times:
                return 0.0
            return max(0, 60 - (time.time() - self.request_times[0]))

class IntelligentCacheManager:
    """Intelligent cache system til OpenAI responses"""
    
    def __init__(self, config: ChunkerConfig):
        self.config = config
        self.cache_dir = Path(config.cache_dir)
        self.raw_cache_dir = Path(config.raw_cache_dir)
        self.logger = logging.getLogger(__name__)
        
        # Opret cache directories
        self.cache_dir.mkdir(exist_ok=True)
        self.raw_cache_dir.mkdir(exist_ok=True)
        
        # Cache statistics
        self.cache_hits = 0
        self.cache_misses = 0
        
    def get_cache_key(self, prompt: str) -> str:
        return hashlib.md5(prompt.encode("utf-8")).hexdigest()
    
    def get_cached_analysis(self, prompt: str) -> Optional[Dict]:
        key = self.get_cache_key(prompt)
        cache_file = self.cache_dir / f"{key}.json"
        if cache_file.exists():
            try:
                with open(cache_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    # Check cache validity
                    if self._is_cache_valid(data):
                        self.cache_hits += 1
                        self.logger.debug(f"Cache hit for key {key}")
                        return data
                    else:
                        self.logger.warning(f"Invalid cache entry for key {key}")
                        cache_file.unlink()  # Remove invalid cache
            except Exception as e:
                self.logger.error(f"Error reading cache file {cache_file}: {e}")
                
        self.cache_misses += 1
        return None
    
    def save_analysis_to_cache(self, prompt: str, analysis: Dict) -> None:
        try:
            key = self.get_cache_key(prompt)
            cache_file = self.cache_dir / f"{key}.json"
            
            # Add cache metadata
            analysis["_cache_metadata"] = {
                "created": datetime.now().isoformat(),
                "prompt_hash": key,
                "version": "1.0"
            }
            
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(analysis, f, indent=2, ensure_ascii=False)
                
            self.logger.debug(f"Saved analysis to cache: {cache_file}")
        except Exception as e:
            self.logger.error(f"Error saving to cache: {e}")

    def save_raw_response(self, prompt: str, raw: str) -> None:
        try:
            key = self.get_cache_key(prompt)
            raw_file = self.raw_cache_dir / f"{key}.raw"
            with open(raw_file, "w", encoding="utf-8") as f:
                f.write(raw)
        except Exception as e:
            self.logger.error(f"Error saving raw response: {e}")

    def try_recover_from_raw(self, prompt: str) -> Optional[str]:
        key = self.get_cache_key(prompt)
        raw_file = self.raw_cache_dir / f"{key}.raw"
        if raw_file.exists():
            try:
                with open(raw_file, "r", encoding="utf-8") as f:
                    return f.read()
            except Exception as e:
                self.logger.error(f"Error reading raw file: {e}")
        return None

    def _is_cache_valid(self, analysis: Dict) -> bool:
        """Validate cache entry"""
        try:
            # Check required fields
            if not ("metadata" in analysis and "embedding_text" in analysis):
                return False
            
            # Check cache age (max 30 days)
            if "_cache_metadata" in analysis:
                created_str = analysis["_cache_metadata"].get("created")
                if created_str:
                    created = datetime.fromisoformat(created_str)
                    if (datetime.now() - created).days > 30:
                        return False
            
            return True
        except Exception as e:
            self.logger.error(f"Error validating cache: {e}")
            return False

    def get_cache_stats(self) -> Dict:
        """Get cache performance statistics"""
        total_requests = self.cache_hits + self.cache_misses
        return {
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "hit_rate": self.cache_hits / max(total_requests, 1) * 100,
            "total_requests": total_requests
        }

    def cleanup_old_cache(self, max_age_days: int = 30) -> Dict:
        """Clean up old cache files"""
        now = datetime.now()
        deleted = []
        
        for folder in [self.cache_dir, self.raw_cache_dir]:
            for file in folder.glob("*"):
                if file.is_file():
                    try:
                        age = now - datetime.fromtimestamp(file.stat().st_mtime)
                        if age.days > max_age_days:
                            file.unlink()
                            deleted.append(str(file))
                    except Exception as e:
                        self.logger.error(f"Error processing file {file}: {e}")
        
        return {"deleted_files": deleted, "count": len(deleted)}

class RobustFallbackHandler:
    """Failover og fallback logik ved AI fejl"""
    
    def __init__(self, config: ChunkerConfig):
        self.config = config
        self.schema_dir = Path(config.schema_dir)
        self.logger = logging.getLogger(__name__)
        self.schemas = self._load_json_schemas()
        self.rate_limiter = RateLimiter(
            config.rate_limit_requests_per_minute,
            config.rate_limit_tokens_per_minute
        )
        
        # Setup OpenAI
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable not set")
        self.client = openai.OpenAI(api_key=api_key)
        
        # Error tracking
        self.error_counts = defaultdict(int)
        self.last_errors = []
    
    def _load_json_schemas(self) -> Dict[str, Dict]:
        """Load JSON schemas for validation"""
        schemas = {}
        if not self.schema_dir.exists():
            self.logger.warning(f"Schema directory {self.schema_dir} not found")
            return schemas
            
        for schema_file in self.schema_dir.glob("*.json"):
            try:
                with open(schema_file, "r", encoding="utf-8") as f:
                    schema_name = schema_file.stem
                    schemas[schema_name] = json.load(f)
                    self.logger.debug(f"Loaded schema: {schema_name}")
            except Exception as e:
                self.logger.error(f"Error loading schema {schema_file}: {e}")
        return schemas

    def safe_openai_call(self, prompt: str, schema_name: str = "chunk") -> Optional[Dict]:
        """Make safe OpenAI API call with retries and rate limiting"""
        for attempt in range(self.config.max_retries):
            try:
                # Wait for rate limit
                while not self.rate_limiter.acquire():
                    wait_time = self.rate_limiter.get_wait_time()
                    if wait_time > 0:
                        self.logger.debug(f"Rate limit reached, waiting {wait_time:.1f}s")
                        time.sleep(wait_time)
                
                # Make API call
                self.logger.debug(f"Making OpenAI API call (attempt {attempt + 1})")
                response = self.client.chat.completions.create(
                    model=self.config.model_name,
                    messages=[
                        {"role": "system", "content": "Du er en ekspert i dansk lovgivning. Returner kun valid JSON."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.1,
                    max_tokens=2000
                )
                
                if not response.choices or not response.choices[0].message.content:
                    raise ValueError("Empty response from OpenAI")
                    
                raw_text = response.choices[0].message.content
                self.logger.debug(f"Received response: {len(raw_text)} characters")
                
                # Process response
                cleaned = self._clean_json_response(raw_text)
                parsed = self._parse_and_validate(cleaned, schema_name)
                
                return parsed
                
            except Exception as e:
                self.error_counts[type(e).__name__] += 1
                self.last_errors.append({
                    "timestamp": datetime.now().isoformat(),
                    "error": str(e),
                    "attempt": attempt + 1
                })
                
                # Keep only last 10 errors
                if len(self.last_errors) > 10:
                    self.last_errors.pop(0)
                
                self.logger.warning(f"API call failed (attempt {attempt + 1}): {e}")
                
                if attempt < self.config.max_retries - 1:
                    sleep_time = self.config.retry_delay * (2 ** attempt)  # Exponential backoff
                    self.logger.debug(f"Retrying in {sleep_time:.1f}s")
                    time.sleep(sleep_time)
                else:
                    self.logger.error(f"All {self.config.max_retries} attempts failed")
                    return self._handle_general_error(prompt, str(e))
        
        return None

    def _parse_and_validate(self, raw: str, schema_name: str) -> Dict:
        """Parse and validate JSON response"""
        try:
            data = json.loads(raw)
            
            # Validate against schema if available
            if schema_name in self.schemas:
                validate(data, self.schemas[schema_name])
                self.logger.debug(f"Response validated against schema: {schema_name}")
            else:
                self.logger.warning(f"Schema {schema_name} not found, skipping validation")
            
            return data
            
        except json.JSONDecodeError as e:
            self.logger.error(f"JSON parsing failed: {e}")
            # Try to extract JSON from markdown or other formats
            json_match = re.search(r'\{.*\}', raw, re.DOTALL)
            if json_match:
                try:
                    return json.loads(json_match.group())
                except json.JSONDecodeError:
                    pass
            raise ValueError(f"JSON parsing failed: {e}")
            
        except ValidationError as ve:
            self.logger.error(f"Schema validation failed: {ve.message}")
            raise ValueError(f"Schema validation failed: {ve.message}")

    def _clean_json_response(self, text: str) -> str:
        """Clean JSON response from markdown or other formats"""
        # Remove markdown code blocks
        text = re.sub(r'^```json\s*', '', text, flags=re.MULTILINE)
        text = re.sub(r'^```\s*$', '', text, flags=re.MULTILINE)
        
        # Remove leading/trailing whitespace
        text = text.strip()
        
        # Find JSON object if embedded in text
        json_match = re.search(r'\{.*\}', text, re.DOTALL)
        if json_match:
            return json_match.group()
        
        return text

    def _handle_general_error(self, prompt: str, message: str) -> Dict:
        """Handle general errors with fallback response"""
        self.logger.error(f"Generating fallback response for error: {message}")
        
        # Try to extract basic info from prompt
        fallback_text = prompt[:500] if len(prompt) > 500 else prompt
        
        return {
            "metadata": {
                "status": "fallback",
                "error": message,
                "law_id": "unknown",
                "year": datetime.now().year,
                "title": "Fallback Chunk",
                "chunk_id": str(uuid.uuid4()),
                "structure_id": "0",
                "summary": "Automatisk genereret fallback chunk pga. AI fejl"
            },
            "embedding_text": fallback_text,
            "quality_score": 0.1  # Very low quality score
        }

    def get_error_statistics(self) -> Dict:
        """Get error statistics for monitoring"""
        return {
            "error_counts": dict(self.error_counts),
            "last_errors": self.last_errors,
            "total_errors": sum(self.error_counts.values())
        }

class ChunkQualityValidator:
    """Valider chunk struktur, indhold og kvalitet"""
    
    def __init__(self, config: ChunkerConfig):
        self.config = config
        self.logger = logging.getLogger(__name__)

    def validate_chunk_structure(self, chunk: Dict) -> bool:
        """Validate basic chunk structure"""
        required_fields = ["metadata", "embedding_text"]
        return all(field in chunk for field in required_fields)

    def validate_chunk_quality(self, chunk: Dict) -> Dict:
        """Comprehensive chunk quality validation"""
        quality_report = {
            "overall_score": 0.0,
            "checks": {},
            "recommendations": []
        }
        
        # Structure validation
        quality_report["checks"]["structure"] = self.validate_chunk_structure(chunk)
        
        # Required fields validation
        quality_report["checks"]["required_fields"] = self._validate_required_fields(chunk)
        
        # Content quality validation
        content_score = self._validate_content_quality(chunk)
        quality_report["checks"]["content_quality"] = content_score
        
        # Hierarchy validation
        quality_report["checks"]["hierarchy"] = self._validate_hierarchy(chunk)
        
        # AI analysis validation
        quality_report["checks"]["ai_analysis"] = self._validate_ai_analysis(chunk)
        
        # Calculate overall score
        quality_report["overall_score"] = self._calculate_quality_score(quality_report["checks"])
        
        # Generate recommendations
        quality_report["recommendations"] = self._generate_quality_recommendations(chunk, quality_report["checks"])
        
        return quality_report

    def _validate_required_fields(self, chunk: Dict) -> bool:
        """Validate required metadata fields"""
        if "metadata" not in chunk:
            return False
            
        required_fields = ["law_id", "year", "title", "chunk_id"]
        return all(field in chunk["metadata"] for field in required_fields)

    def _validate_content_quality(self, chunk: Dict) -> float:
        """Validate content quality and return score (0-1)"""
        content = chunk.get("embedding_text", "")
        length = len(content)
        
        # Length score
        if self.config.chunk_size_min <= length <= self.config.chunk_size_max:
            length_score = 1.0
        elif length < self.config.chunk_size_min:
            length_score = length / self.config.chunk_size_min
        else:
            length_score = max(0.5, 1.0 - (length - self.config.chunk_size_max) / self.config.chunk_size_max)
        
        # Content complexity score
        complexity_score = min(1.0, len(content.split()) / 50)  # Aim for ~50 words minimum
        
        # Legal content indicators
        legal_indicators = ["§", "stk.", "nr.", "jf.", "lov", "bekendtgørelse", "artikel"]
        legal_score = sum(1 for indicator in legal_indicators if indicator in content.lower()) / len(legal_indicators)
        
        return (length_score + complexity_score + legal_score) / 3

    def _validate_hierarchy(self, chunk: Dict) -> bool:
        """Validate hierarchical structure"""
        if "metadata" not in chunk:
            return False
            
        structure_id = chunk["metadata"].get("structure_id", "")
        return bool(re.match(r"^\d+(\.\d+)*$", structure_id))

    def _validate_ai_analysis(self, chunk: Dict) -> bool:
        """Validate AI analysis presence"""
        if "metadata" not in chunk:
            return False
            
        return "summary" in chunk["metadata"] and bool(chunk["metadata"]["summary"])

    def _calculate_quality_score(self, checks: Dict) -> float:
        """Calculate overall quality score"""
        weights = {
            "structure": 0.3,
            "required_fields": 0.2,
            "content_quality": 0.3,
            "hierarchy": 0.1,
            "ai_analysis": 0.1
        }
        
        score = 0.0
        for check, weight in weights.items():
            if check in checks:
                value = checks[check]
                if isinstance(value, bool):
                    score += weight if value else 0
                else:
                    score += weight * value
        
        return score

    def _generate_quality_recommendations(self, chunk: Dict, checks: Dict) -> List[str]:
        """Generate quality improvement recommendations"""
        recommendations = []
        
        if not checks.get("structure", True):
            recommendations.append("Chunk mangler grundlæggende struktur")
        
        if not checks.get("required_fields", True):
            recommendations.append("Chunk mangler påkrævede metadata felter")
        
        content_quality = checks.get("content_quality", 0)
        if content_quality < 0.5:
            recommendations.append("Indhold kvalitet er lav - overvej at forbedre tekst")
        
        if not checks.get("hierarchy", True):
            recommendations.append("Hierarkisk struktur ID er ugyldigt")
        
        if not checks.get("ai_analysis", True):
            recommendations.append("AI analyse mangler eller er tom")
        
        return recommendations

class BatchRunner:
    """Batch runner with progress tracking and parallel processing"""
    
    def __init__(self, config: ChunkerConfig):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.progress = BatchProgress()
        self.resume_file = Path(config.output_dir) / "batch_resume.json"
        self.processed_files = set()
        
        # Load resume data if available
        if config.enable_resume and self.resume_file.exists():
            self._load_resume_data()
    
    def _load_resume_data(self):
        """Load resume data from previous run"""
        try:
            with open(self.resume_file, 'r', encoding='utf-8') as f:
                resume_data = json.load(f)
                self.processed_files = set(resume_data.get('processed_files', []))
                self.logger.info(f"Loaded resume data: {len(self.processed_files)} files already processed")
        except Exception as e:
            self.logger.error(f"Error loading resume data: {e}")
    
    def _save_resume_data(self):
        """Save resume data for future runs"""
        try:
            resume_data = {
                'processed_files': list(self.processed_files),
                'last_update': datetime.now().isoformat()
            }
            with open(self.resume_file, 'w', encoding='utf-8') as f:
                json.dump(resume_data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            self.logger.error(f"Error saving resume data: {e}")
    
    def run_batch(self, chunker: 'MCPChunkerRobust') -> Dict:
        """Run batch processing with progress tracking"""
        input_path = Path(self.config.input_dir)
        if not input_path.exists():
            self.logger.error(f"Input directory {input_path} does not exist")
            return {"error": f"Input directory {input_path} does not exist"}
        
        # Get all markdown files
        all_files = list(input_path.glob("*.md"))
        if not all_files:
            self.logger.warning("No .md files found in input directory")
            return {"warning": "No .md files found"}
        
        # Filter out already processed files if resume is enabled
        if self.config.enable_resume:
            remaining_files = [f for f in all_files if f.name not in self.processed_files]
            if len(remaining_files) != len(all_files):
                self.logger.info(f"Resuming: {len(remaining_files)} files remaining, {len(self.processed_files)} already processed")
            files_to_process = remaining_files
        else:
            files_to_process = all_files
        
        if not files_to_process:
            self.logger.info("All files already processed!")
            return {"message": "All files already processed"}
        
        # Initialize progress
        self.progress.total_documents = len(files_to_process)
        
        # Choose processing method
        if self.config.enable_parallel_processing and len(files_to_process) > 1:
            return self._run_parallel_batch(chunker, files_to_process)
        else:
            return self._run_sequential_batch(chunker, files_to_process)
    
    def _run_sequential_batch(self, chunker: 'MCPChunkerRobust', files: List[Path]) -> Dict:
        """Run sequential batch processing with progress bar"""
        results = []
        
        with tqdm(total=len(files), desc="Processing documents", 
                 disable=not self.config.progress_bar) as pbar:
            
            for file_path in files:
                pbar.set_description(f"Processing {file_path.name}")
                
                try:
                    # Update progress
                    self.progress.current_document = file_path.name
                    
                    # Process document
                    result = chunker.process_document(file_path)
                    results.append(result)
                    
                    # Update progress
                    self.progress.complete_document()
                    self.processed_files.add(file_path.name)
                    
                    # Save resume data periodically
                    if self.config.enable_resume:
                        self._save_resume_data()
                    
                    # Update progress bar
                    pbar.update(1)
                    pbar.set_postfix({
                        'Success': len([r for r in results if 'error' not in r]),
                        'Errors': len([r for r in results if 'error' in r])
                    })
                    
                except Exception as e:
                    self.logger.error(f"Error processing {file_path}: {e}")
                    results.append({"error": str(e), "file": str(file_path)})
                    pbar.update(1)
        
        return self._generate_batch_report(results)
    
    def _run_parallel_batch(self, chunker: 'MCPChunkerRobust', files: List[Path]) -> Dict:
        """Run parallel batch processing with progress bar"""
        results = []
        max_workers = min(self.config.max_workers, len(files))
        
        with tqdm(total=len(files), desc="Processing documents (parallel)", 
                 disable=not self.config.progress_bar) as pbar:
            
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                # Submit all tasks
                future_to_file = {
                    executor.submit(chunker.process_document, file_path): file_path 
                    for file_path in files
                }
                
                # Process completed tasks
                for future in as_completed(future_to_file):
                    file_path = future_to_file[future]
                    
                    try:
                        result = future.result()
                        results.append(result)
                        
                        # Update progress
                        self.progress.complete_document()
                        self.processed_files.add(file_path.name)
                        
                        # Save resume data periodically
                        if self.config.enable_resume:
                            self._save_resume_data()
                        
                        # Update progress bar
                        pbar.update(1)
                        pbar.set_postfix({
                            'Success': len([r for r in results if 'error' not in r]),
                            'Errors': len([r for r in results if 'error' in r]),
                            'Workers': max_workers
                        })
                        
                    except Exception as e:
                        self.logger.error(f"Error processing {file_path}: {e}")
                        results.append({"error": str(e), "file": str(file_path)})
                        pbar.update(1)
        
        return self._generate_batch_report(results)
    
    def _generate_batch_report(self, results: List[Dict]) -> Dict:
        """Generate comprehensive batch processing report"""
        successful = [r for r in results if 'error' not in r]
        failed = [r for r in results if 'error' in r]
        
        total_chunks = sum(r.get('chunks', 0) for r in successful)
        
        report = {
            "batch_summary": {
                "total_files": len(results),
                "successful_files": len(successful),
                "failed_files": len(failed),
                "total_chunks_generated": total_chunks,
                "success_rate": len(successful) / max(len(results), 1) * 100,
                "processing_mode": "parallel" if self.config.enable_parallel_processing else "sequential",
                "resume_enabled": self.config.enable_resume
            },
            "progress": self.progress.get_progress_dict(),
            "results": results,
            "failed_files": [r for r in results if 'error' in r],
            "completed_at": datetime.now().isoformat()
        }
        
        # Save batch report
        report_file = Path(self.config.output_dir) / "batch_report.json"
        try:
            with open(report_file, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2, ensure_ascii=False)
            self.logger.info(f"Batch report saved to: {report_file}")
        except Exception as e:
            self.logger.error(f"Error saving batch report: {e}")
        
        # Clean up resume file on successful completion
        if self.config.enable_resume and len(failed) == 0:
            try:
                self.resume_file.unlink(missing_ok=True)
                self.logger.info("Batch completed successfully, removed resume file")
            except Exception as e:
                self.logger.error(f"Error removing resume file: {e}")
        
        return report
    
    def get_status(self) -> Dict:
        """Get current batch processing status"""
        return {
            "progress": self.progress.get_progress_dict(),
            "processed_files": list(self.processed_files),
            "resume_available": self.resume_file.exists() if self.config.enable_resume else False
        }

class MCPChunkerRobust:
    """Robust dokumentchunker til lovdata"""
    
    def __init__(self, config: ChunkerConfig):
        self.config = config
        self.cache = IntelligentCacheManager(config)
        self.fallback = RobustFallbackHandler(config)
        self.validator = ChunkQualityValidator(config)
        self.metrics = ProcessingMetrics()
        self.logger = self._setup_logging()
        self.markdown_parser = MarkdownLegalParser()
        
        # Ensure output directory exists
        Path(config.output_dir).mkdir(exist_ok=True)
    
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
    
    def process_document(self, filepath: Path) -> Dict:
        """Process a single markdown document using hierarchical parsing"""
        start_time = time.time()
        self.logger.info(f"Processing document: {filepath}")
        
        try:
            # Read markdown file
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Parse markdown structure
            markdown_chunks = self.markdown_parser.parse_document(content)
            
            self.metrics.total_documents += 1
            processed_chunks = []
            
            # Process with progress bar if enabled and many chunks
            if self.config.progress_bar and len(markdown_chunks) > 20:
                chunks_iter = tqdm(enumerate(markdown_chunks), total=len(markdown_chunks), 
                                 desc=f"Processing {filepath.name}", leave=False)
            else:
                chunks_iter = enumerate(markdown_chunks)
            
            for i, md_chunk in chunks_iter:
                self.metrics.total_chunks += 1
                
                try:
                    chunk = self._process_markdown_chunk_to_legal_chunk(md_chunk, i, filepath.name)
                    if chunk:
                        processed_chunks.append(chunk)
                        self.metrics.successful_chunks += 1
                    else:
                        self.metrics.failed_chunks += 1
                except Exception as e:
                    self.logger.error(f"Error processing chunk {i}: {e}")
                    self.metrics.failed_chunks += 1
            
            # Save results
            result = self._save_processing_result(filepath.name, processed_chunks)
            
            processing_time = time.time() - start_time
            self.metrics.processing_time += processing_time
            
            self.logger.info(f"Document processed: {len(processed_chunks)} chunks in {processing_time:.1f}s")
            
            return result
            
        except Exception as e:
            self.logger.error(f"Error processing document {filepath}: {e}")
            self.metrics.failed_chunks += 1
            return {"error": str(e), "file": str(filepath)}

    def _process_markdown_chunk_to_legal_chunk(self, md_chunk: MarkdownChunk, chunk_index: int, filename: str) -> Optional[Dict]:
        """Process a markdown chunk to legal chunk with AI analysis"""
        prompt = self._build_hierarchical_chunk_prompt(md_chunk, chunk_index, filename)
        
        # Try cache first
        cached = self.cache.get_cached_analysis(prompt)
        if cached:
            self.metrics.cached_chunks += 1
            return cached
        
        # Call AI
        self.metrics.api_calls += 1
        result = self.fallback.safe_openai_call(prompt)
        
        if result:
            # Enhance with hierarchical metadata
            result = self._enhance_with_hierarchical_metadata(result, md_chunk, filename)
            
            # Save to cache
            self.cache.save_analysis_to_cache(prompt, result)
            self.cache.save_raw_response(prompt, json.dumps(result, indent=2, ensure_ascii=False))
            
            # Validate quality
            quality_report = self.validator.validate_chunk_quality(result)
            result["quality_report"] = quality_report
            
            return result
        else:
            self.metrics.api_errors += 1
            return None

    def _build_hierarchical_chunk_prompt(self, md_chunk: MarkdownChunk, chunk_index: int, filename: str) -> str:
        """Build comprehensive prompt for hierarchical markdown chunking"""
        hierarchy_text = " → ".join(md_chunk.hierarchy_path)
        
        return f"""
Analyser følgende lovtekst chunk og generer JSON output til juridisk søgesystem:

**DOKUMENT:** {filename}
**HIERARKI:** {hierarchy_text}
**CHUNK TYPE:** {md_chunk.chunk_type}
**HEADER NIVEAU:** {md_chunk.header_level}

**KRAV TIL JSON OUTPUT:**
1. **metadata** skal indeholde:
   - chunk_id: Unik UUID
   - chunk_type: "{md_chunk.chunk_type}"
   - header_level: {md_chunk.header_level}
   - hierarchy_path: {md_chunk.hierarchy_path}
   - section_info: {md_chunk.section_info}
   - law_title: Kildeskatteloven
   - law_number: "LBK nr. 460 af 2025-04-11"
   - date: "2025-04-11"
   - status: "gældende"
   - summary: Kort, præcis sammendrag
   - keywords: Liste af relevante nøgleord
   - entities: Liste af juridiske enheder
   - rule_type: "hovedregel", "undtagelse", "definition", eller "procedure"
   - rule_type_confidence: 1-100
   - rule_type_explanation: Kort forklaring

2. **text_for_embedding** skal være velstruktureret og søgbar
3. **note_references** skal være: {md_chunk.note_references}

**CHUNK INDHOLD:**
{md_chunk.content}

Returner kun valid JSON uden markdown formatting.
"""

    def _enhance_with_hierarchical_metadata(self, result: Dict, md_chunk: MarkdownChunk, filename: str) -> Dict:
        """Enhance AI result with hierarchical metadata"""
        if "metadata" not in result:
            result["metadata"] = {}
        
        # Add hierarchical information
        result["metadata"].update({
            "chunk_type": md_chunk.chunk_type,
            "header_level": md_chunk.header_level,
            "hierarchy_path": md_chunk.hierarchy_path,
            "section_info": md_chunk.section_info,
            "line_range": [md_chunk.line_start, md_chunk.line_end],
            "source_file": filename,
            "processed_at": datetime.now().isoformat()
        })
        
        # Ensure note references are preserved
        if md_chunk.note_references:
            result["note_references"] = md_chunk.note_references
        
        # Add hierarchical text for embedding if not present
        if "text_for_embedding" not in result:
            hierarchy_text = " → ".join(md_chunk.hierarchy_path)
            result["text_for_embedding"] = f"{hierarchy_text}: {md_chunk.content[:500]}..."
        
        return result

    def _is_relevant_paragraph(self, text: str) -> bool:
        """Check if paragraph is relevant for chunking"""
        # Skip empty paragraphs
        if not text.strip():
            return False
        
        # Skip very short paragraphs
        if len(text.strip()) < 20:
            return False
        
        # Skip paragraphs that are just numbers or symbols
        if re.match(r'^[\d\s\.\-\(\)]+$', text.strip()):
            return False
        
        return True

    def _save_processing_result(self, filename: str, chunks: List[Dict]) -> Dict:
        """Save processing results with metadata"""
        base = Path(filename).stem
        output_file = Path(self.config.output_dir) / f"{base}_chunks.json"
        
        # Prepare comprehensive result
        result = {
            "metadata": {
                "source_file": filename,
                "processed_at": datetime.now().isoformat(),
                "total_chunks": len(chunks),
                "processing_config": {
                    "model": self.config.model_name,
                    "chunk_size_range": [self.config.chunk_size_min, self.config.chunk_size_max]
                }
            },
            "chunks": chunks,
            "quality_summary": self._generate_quality_summary(chunks)
        }
        
        try:
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
            
            self.logger.info(f"Results saved to: {output_file}")
            return {"success": True, "output_file": str(output_file), "chunks": len(chunks)}
            
        except Exception as e:
            self.logger.error(f"Error saving results: {e}")
            return {"error": str(e)}

    def _generate_quality_summary(self, chunks: List[Dict]) -> Dict:
        """Generate quality summary for all chunks"""
        if not chunks:
            return {"average_quality": 0.0, "total_chunks": 0}
        
        quality_scores = []
        for chunk in chunks:
            quality_report = chunk.get("quality_report", {})
            quality_scores.append(quality_report.get("overall_score", 0.0))
        
        return {
            "average_quality": sum(quality_scores) / len(quality_scores),
            "min_quality": min(quality_scores),
            "max_quality": max(quality_scores),
            "total_chunks": len(chunks),
            "high_quality_chunks": sum(1 for score in quality_scores if score > 0.8),
            "low_quality_chunks": sum(1 for score in quality_scores if score < 0.5)
        }

    def process_all_documents(self) -> Dict:
        """Process all documents using batch runner"""
        batch_runner = BatchRunner(self.config)
        return batch_runner.run_batch(self)

    def get_status(self) -> Dict:
        """Get current processing status"""
        return {
            "metrics": self.metrics.to_dict(),
            "cache_stats": self.cache.get_cache_stats(),
            "error_stats": self.fallback.get_error_statistics(),
            "config": {
                "model": self.config.model_name,
                "rate_limits": {
                    "requests_per_minute": self.config.rate_limit_requests_per_minute,
                    "tokens_per_minute": self.config.rate_limit_tokens_per_minute
                }
            }
        }

# CLI-kørsel
def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="MCP Chunker - Robust dokumentchunker med batch processing")
    parser.add_argument("--config", default="chunker_config.yaml", help="Configuration file")
    parser.add_argument("--input", help="Input directory (overrides config)")
    parser.add_argument("--output", help="Output directory (overrides config)")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose logging")
    parser.add_argument("--status", action="store_true", help="Show current status")
    parser.add_argument("--no-ai", action="store_true", help="Run without AI - generate fallback chunks only")
    parser.add_argument("--no-parallel", action="store_true", help="Disable parallel processing")
    parser.add_argument("--no-progress", action="store_true", help="Disable progress bar")
    parser.add_argument("--no-resume", action="store_true", help="Disable resume functionality")
    parser.add_argument("--workers", type=int, help="Number of parallel workers")
    parser.add_argument("--batch-size", type=int, help="Batch size for processing")
    
    args = parser.parse_args()
    
    # Load configuration
    config = ChunkerConfig.from_file(args.config)
    
    # Override with command line arguments
    if args.input:
        config.input_dir = args.input
    if args.output:
        config.output_dir = args.output
    if args.verbose:
        config.log_level = "DEBUG"
    if args.no_parallel:
        config.enable_parallel_processing = False
    if args.no_progress:
        config.progress_bar = False
    if args.no_resume:
        config.enable_resume = False
    if args.workers:
        config.max_workers = args.workers
    if args.batch_size:
        config.batch_size = args.batch_size
    
    # Create chunker
    chunker = MCPChunkerRobust(config)
    
    try:
        if args.status:
            # Show status including batch progress
            status = chunker.get_status()
            if config.enable_resume:
                batch_runner = BatchRunner(config)
                status["batch_status"] = batch_runner.get_status()
            print(json.dumps(status, indent=2, ensure_ascii=False))
        else:
            # Process all documents using batch runner
            result = chunker.process_all_documents()
            print(json.dumps(result, indent=2, ensure_ascii=False))
    
    except KeyboardInterrupt:
        print("\nAfbrudt af bruger")
    except Exception as e:
        print(f"Fejl: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
