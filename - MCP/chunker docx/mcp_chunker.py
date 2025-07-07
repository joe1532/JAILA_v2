#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Robust MCP-Specifik LBKG Chunker med Fallback, Validation og Intelligent Cache
Håndterer alle Gemini fejl gracefully og validerer output kvalitet
"""

import os
import re
import json
import uuid
import yaml
import logging
from pathlib import Path
from docx import Document
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import hashlib
import google.generativeai as genai
import time
import jsonschema
from jsonschema import validate, ValidationError
from dataclasses import dataclass, field
from threading import Lock
from collections import defaultdict
import asyncio
from concurrent.futures import ThreadPoolExecutor

# Konfiguration
@dataclass
class ChunkerConfig:
    """Konfiguration for MCP Chunker"""
    input_dir: str = "input"
    output_dir: str = "output"
    cache_dir: str = "cache"
    raw_cache_dir: str = "cache/raw"
    schema_dir: str = "schemas"
    model_name: str = "gemini-pro"
    max_retries: int = 3
    retry_delay: float = 1.0
    rate_limit_requests_per_minute: int = 30
    rate_limit_tokens_per_minute: int = 50000
    chunk_size_min: int = 100
    chunk_size_max: int = 2000
    log_level: str = "INFO"
    enable_async: bool = True
    max_workers: int = 4
    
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
    """Intelligent cache system til Gemini responses"""
    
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
        
        # Setup Gemini
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY environment variable not set")
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(config.model_name)
        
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

    def safe_gemini_call(self, prompt: str, schema_name: str = "chunk") -> Optional[Dict]:
        """Make safe Gemini API call with retries and rate limiting"""
        for attempt in range(self.config.max_retries):
            try:
                # Wait for rate limit
                while not self.rate_limiter.acquire():
                    wait_time = self.rate_limiter.get_wait_time()
                    if wait_time > 0:
                        self.logger.debug(f"Rate limit reached, waiting {wait_time:.1f}s")
                        time.sleep(wait_time)
                
                # Make API call
                self.logger.debug(f"Making Gemini API call (attempt {attempt + 1})")
                response = self.model.generate_content(prompt)
                
                if not response.text:
                    raise ValueError("Empty response from Gemini")
                    
                raw_text = response.text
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

class MCPChunkerRobust:
    """Robust dokumentchunker til lovdata"""
    
    def __init__(self, config: ChunkerConfig):
        self.config = config
        self.cache = IntelligentCacheManager(config)
        self.fallback = RobustFallbackHandler(config)
        self.validator = ChunkQualityValidator(config)
        self.metrics = ProcessingMetrics()
        self.logger = self._setup_logging()
        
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
        """Process a single document"""
        start_time = time.time()
        self.logger.info(f"Processing document: {filepath}")
        
        try:
            doc = Document(filepath)
            chunks = []
            
            self.metrics.total_documents += 1
            
            for i, para in enumerate(doc.paragraphs):
                if not self._is_relevant_paragraph(para.text):
                    continue
                
                self.metrics.total_chunks += 1
                
                try:
                    chunk = self._process_paragraph_to_chunk(para.text, i)
                    if chunk:
                        chunks.append(chunk)
                        self.metrics.successful_chunks += 1
                    else:
                        self.metrics.failed_chunks += 1
                except Exception as e:
                    self.logger.error(f"Error processing paragraph {i}: {e}")
                    self.metrics.failed_chunks += 1
            
            # Save results
            result = self._save_processing_result(filepath.name, chunks)
            
            processing_time = time.time() - start_time
            self.metrics.processing_time += processing_time
            
            self.logger.info(f"Document processed: {len(chunks)} chunks in {processing_time:.1f}s")
            
            return result
            
        except Exception as e:
            self.logger.error(f"Error processing document {filepath}: {e}")
            self.metrics.failed_chunks += 1
            return {"error": str(e), "file": str(filepath)}

    def _process_paragraph_to_chunk(self, text: str, paragraph_index: int) -> Optional[Dict]:
        """Process a single paragraph to chunk"""
        prompt = self._build_chunk_prompt(text, paragraph_index)
        
        # Try cache first
        cached = self.cache.get_cached_analysis(prompt)
        if cached:
            self.metrics.cached_chunks += 1
            return cached
        
        # Call AI
        self.metrics.api_calls += 1
        result = self.fallback.safe_gemini_call(prompt)
        
        if result:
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

    def _build_chunk_prompt(self, text: str, paragraph_index: int) -> str:
        """Build comprehensive prompt for chunking"""
        return f"""
Chunk følgende lovtekst til MCP-format med følgende krav:

1. Metadata skal indeholde:
   - law_id: ID for loven
   - year: År for loven
   - title: Titel på loven
   - chunk_id: Unik ID for chunken
   - structure_id: Hierarkisk ID (f.eks. "1.2.3")
   - summary: Kort sammendrag af indholdet

2. Embedding text skal være velstruktureret og søgbar

3. Chunk størrelse mellem {self.config.chunk_size_min} og {self.config.chunk_size_max} tegn

Paragraph {paragraph_index + 1}:
{text}

Returner kun valid JSON.
"""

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
        """Process all documents in input directory"""
        input_path = Path(self.config.input_dir)
        if not input_path.exists():
            self.logger.error(f"Input directory {input_path} does not exist")
            return {"error": f"Input directory {input_path} does not exist"}
        
        doc_files = list(input_path.glob("*.docx"))
        if not doc_files:
            self.logger.warning("No .docx files found in input directory")
            return {"warning": "No .docx files found"}
        
        self.logger.info(f"Processing {len(doc_files)} documents")
        
        results = []
        for doc_file in doc_files:
            try:
                result = self.process_document(doc_file)
                results.append(result)
            except Exception as e:
                self.logger.error(f"Error processing {doc_file}: {e}")
                results.append({"error": str(e), "file": str(doc_file)})
        
        # Generate final report
        final_report = self._generate_final_report(results)
        return final_report

    def _generate_final_report(self, results: List[Dict]) -> Dict:
        """Generate comprehensive final report"""
        report = {
            "summary": self.metrics.to_dict(),
            "cache_stats": self.cache.get_cache_stats(),
            "error_stats": self.fallback.get_error_statistics(),
            "processing_results": results,
            "completed_at": datetime.now().isoformat()
        }
        
        # Save report
        report_file = Path(self.config.output_dir) / "processing_report.json"
        try:
            with open(report_file, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2, ensure_ascii=False)
            self.logger.info(f"Processing report saved to: {report_file}")
        except Exception as e:
            self.logger.error(f"Error saving report: {e}")
        
        return report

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
    
    parser = argparse.ArgumentParser(description="MCP Chunker - Robust dokumentchunker")
    parser.add_argument("--config", default="chunker_config.yaml", help="Configuration file")
    parser.add_argument("--input", help="Input directory (overrides config)")
    parser.add_argument("--output", help="Output directory (overrides config)")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose logging")
    parser.add_argument("--status", action="store_true", help="Show current status")
    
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
    
    # Create chunker
    chunker = MCPChunkerRobust(config)
    
    try:
        if args.status:
            status = chunker.get_status()
            print(json.dumps(status, indent=2, ensure_ascii=False))
        else:
            # Process all documents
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
