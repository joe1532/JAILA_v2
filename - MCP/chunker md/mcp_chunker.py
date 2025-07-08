#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Robust MCP-Specifik LBKG Chunker med Fallback, Validation og Intelligent Cache
Håndterer alle Gemini fejl gracefully og validerer output kvalitet
Implementerer nøjagtig note-håndtering fra chunkerlbkg.py
"""

import os
import re
import json
import uuid
import yaml
import logging
from pathlib import Path
import markdown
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

# ============= NOTE HANDLING FUNCTIONS FROM CHUNKERLBKG.PY =============

def parse_notes(paragraphs):
    """Parser noter fra paragraffer - EKSAKT som i chunkerlbkg.py"""
    notes = {}
    note_re = re.compile(r'^\((\d+)\)\s*(.+)')
    for p in paragraphs:
        m = note_re.match(p)
        if m:
            notes[m.group(1)] = m.group(2).strip()
    return notes

def remove_note_references(text: str, chunk_id: str) -> Tuple[str, List[Dict]]:
    """
    Fjerner notehenvisninger i parentes fra teksten og returnerer:
    - En ren tekst til embeddings (uden parentes-noter)
    - Liste over note-referencer med deres position og genereret note_id
    
    EKSAKT som i chunkerlbkg.py
    """
    note_refs = []
    clean_text_parts = []  # Til embeddings (uden noter)
    last_index = 0

    # Søg efter notemønstret (X) hvor X er et tal
    for match in re.finditer(r'\((\d+)\)', text):
        start, end = match.span()
        note_number = match.group(1)
        note_id = f"note_{chunk_id}_{note_number}"

        # Tilføj tekst før henvisningen
        text_before = text[last_index:start]
        clean_text_parts.append(text_before)
        
        # Clean-versionen får ikke notehenvisningen overhovedet

        # Registrér note-reference med kontekst
        context_start = max(0, start - 30)  # Op til 30 tegn før noten
        context_end = min(len(text), end + 30)  # Op til 30 tegn efter noten
        
        note_refs.append({
            "note_number": note_number,
            "note_id": note_id,
            "char_offset": len(''.join(clean_text_parts)),  # Position i den rene tekst
            "context": text[context_start:context_end].strip()
        })

        last_index = end

    # Tilføj evt. resttekst
    text_after = text[last_index:]
    clean_text_parts.append(text_after)
    
    clean_text = ''.join(clean_text_parts)  # Til embeddings

    return clean_text, note_refs

def tag_domsreferencer(text):
    """Tilføjer <dom> tags omkring domreferencer i teksten - EKSAKT som i chunkerlbkg.py"""
    # Udvidede mønstre til at fange flere formater
    patterns = [
        r'\bSKM\.? ?(?:\d{4}[\.-])? ?\d+(?:[ \.]?\d+)? ?[A-ZÆØÅ]+\b',  # SKM 2023 7 HR, SKM.2023.7.HR, SKM 2003 405 HR
        r'\bTfS\.? ?(?:\d{4}[\.-])? ?\d+(?:[ \.]?[A-ZÆØÅ]+)?(?:[ \.]?\d+)?(?:[ \.]?[A-ZÆØÅ]+)?',  # TfS 1998 354 H, TfS.1998.354.H, TfS 1995 137 LSR
        r'\bU\.? ?(?:\d{4}[\.-])? ?\d+(?:[\.\/]\d+)?(?:[ \.]?[A-ZÆØÅ]+)?(?:[ \.]?\d+)?',  # U 2004.234, U.2004/234H
        r'\bLSR\.? ?(?:\d{4}[\.-])? ?\d+(?:[ \.]?[A-ZÆØÅ]+)?(?:[ \.]?\d+)?(?:[ \.]?[A-ZÆØÅ]+)?',  # LSR 2022 42, LSR.2022.42.SR
        r'\b(?:Vestre|Østre|Højesterets)\.? ?[Ll]andsrets? ?[Dd]om af \d{1,2}\.? ?[a-zæøå]+ \d{4}\b',  # Vestre Landsrets Dom af 12. juni 2018
        r'\b(?:Højesterets|HR)\.? ?[Dd]om af \d{1,2}\.? ?[a-zæøå]+ \d{4}\b'  # Højesterets Dom af 4. marts 2022
    ]
    combined_pattern = re.compile('|'.join(patterns), re.IGNORECASE)

    def replacer(match):
        raw = match.group(0)
        dom_id = re.sub(r'\s+', '', raw).replace("/", ".").replace(" ", "")
        return f'<dom id="{dom_id}">{raw}</dom>'

    return combined_pattern.sub(replacer, text)

def extract_dom_references(text):
    """Udtrækker domsreferencer fra teksten - EKSAKT som i chunkerlbkg.py"""
    references = []
    dom_pattern = re.compile(r'<dom\s+id="([^"]+)">([^<]+)</dom>')
    
    for match in dom_pattern.finditer(text):
        dom_id = match.group(1)
        dom_text = match.group(2)
        references.append({"id": dom_id, "text": dom_text})
    
    return references

def tag_jv_referencer(text):
    """Tilføjer <jv> tags omkring JV-referencer - EKSAKT som i chunkerlbkg.py"""
    # Mønstre til at fange JV-referencer baseret på dit eksempel
    patterns = [
        # Den juridiske vejledning 2025-1 - A.A Processuelle regler for Skatteforvaltningens opgaver
        r'\bDen juridiske vejledning \d{4}-\d+ - [A-Z]\.[A-Z](?:\.[A-Z])* [^\n\r]+',
        
        # Vejledning om Den juridiske vejledning 2025-1
        r'\bVejledning om Den juridiske vejledning \d{4}-\d+',
        
        # Kortere former som "JV 2025-1 A.A"
        r'\bJV\.? ?\d{4}-\d+ [A-Z]\.[A-Z](?:\.[A-Z])*(?:\s+[^\n\r,\.;]+)?',
        
        # "Den juridiske vejledning" efterfulgt af år og sektion
        r'\bDen juridiske vejledning,? ?\d{4}-\d+,? ?[A-Z]\.[A-Z](?:\.[A-Z])*(?:\s+[^\n\r,\.;]+)?',
        
        # Generisk "JV" reference
        r'\bJV\.? ?\d{4}-\d+(?:\s+[A-Z]\.[A-Z](?:\.[A-Z])*)?(?:\s+[^\n\r,\.;]+)?'
    ]
    
    combined_pattern = re.compile('|'.join(patterns), re.IGNORECASE)

    def replacer(match):
        raw = match.group(0).strip()
        
        # Generer et unikt ID baseret på JV-referencen
        jv_id = re.sub(r'\s+', '_', raw)  # Erstat mellemrum med underscore
        jv_id = re.sub(r'[^\w\-_\.]', '', jv_id)  # Fjern specielle tegn undtagen punktum, bindestreg og underscore
        jv_id = jv_id.lower()  # Konverter til små bogstaver
        
        # Generer link URL til den relevante JV-bestemmelse
        # Udtræk år og sektion fra referencen
        year_match = re.search(r'(\d{4})-(\d+)', raw)
        section_match = re.search(r'([A-Z]\.[A-Z](?:\.[A-Z])*)', raw, re.IGNORECASE)
        
        link_url = ""
        if year_match and section_match:
            year = year_match.group(1)
            version = year_match.group(2)
            section = section_match.group(1).upper()
            
            # Generer link til SKAT's JV (dette kan tilpasses til den faktiske URL-struktur)
            link_url = f"https://skat.dk/display.aspx?oid={year}-{version}-{section}"
        
        return f'<jv id="{jv_id}" link="{link_url}">{raw}</jv>'

    return combined_pattern.sub(replacer, text)

def extract_jv_references(text):
    """Udtrækker JV-referencer fra teksten - EKSAKT som i chunkerlbkg.py"""
    references = []
    jv_pattern = re.compile(r'<jv\s+id="([^"]+)"(?:\s+link="([^"]*)")?>([^<]+)</jv>')
    
    for match in jv_pattern.finditer(text):
        jv_id = match.group(1)
        jv_link = match.group(2) if match.group(2) else ""
        jv_text = match.group(3)
        references.append({
            "id": jv_id, 
            "text": jv_text,
            "link": jv_link
        })
    
    return references

def process_chunk_with_notes(chunk):
    """
    Behandler en chunk og dens noter for domsreferencer.
    Returnerer altid en liste af chunks, hvor den første er hovedchunken
    og de efterfølgende er note-chunks (hvis der er nogen).
    
    EKSAKT som i chunkerlbkg.py
    """
    # Opret en liste til resultater
    result_chunks = []
    
    # Håndter tom chunk
    if not chunk:
        return result_chunks
    
    # Kopier chunken, så vi ikke ændrer den originale
    chunk_copy = chunk.copy() if isinstance(chunk, dict) else {"text": str(chunk), "type": "tekst", "chunk_id": str(uuid.uuid4())}
    
    # Sikre at chunk_copy har et chunk_id
    if "chunk_id" not in chunk_copy:
        chunk_copy["chunk_id"] = str(uuid.uuid4())
    
    # Tag domsreferencer og JV-referencer i hovedteksten
    if "text" in chunk_copy and isinstance(chunk_copy["text"], str):
        # Tag først domsreferencer
        chunk_copy["text"] = tag_domsreferencer(chunk_copy["text"])
        
        # Tag derefter JV-referencer
        chunk_copy["text"] = tag_jv_referencer(chunk_copy["text"])
        
        # Tilføj type, hvis den ikke findes
        if "type" not in chunk_copy:
            chunk_copy["type"] = "paragraf"
        
        # Udtræk domsreferencer fra hovedteksten
        dom_refs = extract_dom_references(chunk_copy["text"])
        
        # Gem dom_references som liste af tekster
        if dom_refs:
            chunk_copy["dom_references"] = [ref["text"] for ref in dom_refs]
        
        # Udtræk JV-referencer fra hovedteksten
        jv_refs = extract_jv_references(chunk_copy["text"])
        
        # Gem jv_references som liste af objekter med text og link
        if jv_refs:
            chunk_copy["jv_references"] = jv_refs
        
        # Behandl notehenvisninger i teksten
        if "chunk_id" in chunk_copy:
            # Gem den oprindelige tekst med parentes-noter
            original_text = chunk_copy["text"]
            
            # Fjern notehenvisninger fra teksten
            clean_text, note_refs = remove_note_references(original_text, chunk_copy["chunk_id"])
            
            # Brug ren tekst uden noter som primær tekst
            chunk_copy["text"] = clean_text
            
            # Gem note-referencer hvis der er nogen
            if note_refs:
                chunk_copy["note_references"] = note_refs
    
    # Behandl noter hvis der er nogen
    note_chunks = []
    if "notes" in chunk_copy and chunk_copy["notes"]:
        if isinstance(chunk_copy["notes"], dict):
            for note_number, note_text in chunk_copy["notes"].items():
                if isinstance(note_text, str):
                    # Tag domsreferencer i noten
                    tagged_note_text = tag_domsreferencer(note_text)
                    
                    # Tag også JV-referencer i noten
                    tagged_note_text = tag_jv_referencer(tagged_note_text)
                    
                    # Udtræk domsreferencer fra note
                    note_dom_refs = extract_dom_references(tagged_note_text)
                    dom_references = [ref["text"] for ref in note_dom_refs] if note_dom_refs else []
                    
                    # Udtræk JV-referencer fra note
                    note_jv_refs = extract_jv_references(tagged_note_text)
                    jv_references = note_jv_refs if note_jv_refs else []
                    
                    # Udtræk paragraf-reference fra hovedchunken
                    paragraph_ref = ""
                    if "paragraph" in chunk_copy:
                        paragraph_ref = chunk_copy["paragraph"]
                    elif "header" in chunk_copy:
                        paragraph_ref = chunk_copy["header"]
                    
                    # Opret en separat chunk for denne note
                    note_chunk_id = str(uuid.uuid4())
                    note_chunk = {
                        "chunk_id": note_chunk_id,
                        "type": "notes",
                        "note_number": note_number,  # Gem notenummeret eksplicit
                        "text": tagged_note_text,  # Ren tekst bruges også til embeddings
                        "related_paragraph_chunk_id": chunk_copy["chunk_id"],
                        "related_paragraph_text": chunk_copy["text"][:100] + "...",  # Preview af paragrafteksten
                        "related_paragraph_ref": paragraph_ref,  # Paragraf-reference som noten hører til
                        "dom_references": dom_references,
                        "jv_references": jv_references
                    }
                    
                    # Kopier relevante felter fra hovedchunken
                    for field in ["paragraph", "section", "title", "law_number", "status", "date"]:
                        if field in chunk_copy:
                            note_chunk[field] = chunk_copy[field]
                    
                    # Kopier stk og nr fra hovedchunken
                    if "stk" in chunk_copy:
                        if isinstance(chunk_copy["stk"], list):
                            note_chunk["stk"] = ",".join(chunk_copy["stk"]) if chunk_copy["stk"] else ""
                        elif isinstance(chunk_copy["stk"], str):
                            note_chunk["stk"] = chunk_copy["stk"]
                    else:
                        note_chunk["stk"] = ""
                        
                    if "nr" in chunk_copy:
                        if isinstance(chunk_copy["nr"], list):
                            note_chunk["nr"] = ",".join(chunk_copy["nr"]) if chunk_copy["nr"] else ""
                        elif isinstance(chunk_copy["nr"], str):
                            note_chunk["nr"] = chunk_copy["nr"]
                    else:
                        note_chunk["nr"] = ""
                    
                    # Tilføj note_chunk til note_chunks liste
                    note_chunks.append(note_chunk)
        
        # Hvis der er note-chunks, tilføj dem til resultatet
        if note_chunks:
            # Opdater hovedchunkens related_note_chunks med ID'er på note-chunks
            chunk_copy["related_note_chunks"] = [nc["chunk_id"] for nc in note_chunks]
        
        # Fjern notes-feltet fra hovedchunken (kun beholder referencer)
        if "notes" in chunk_copy:
            del chunk_copy["notes"]
    
    # Forbedrer note-referencer hvis der er både note-referencer og note-chunks
    if "note_references" in chunk_copy and note_chunks:
        # Opdater note-referencer med chunk_id for note-chunks
        for ref in chunk_copy["note_references"]:
            note_number = ref.get("note_number")
            if note_number:
                # Find den tilsvarende note-chunk
                for note_chunk in note_chunks:
                    if note_chunk.get("note_number") == note_number:
                        # Tilføj direkte reference til note-chunken
                        ref["note_chunk_id"] = note_chunk["chunk_id"]
                        break
    
    # Tilføj hovedchunken først til resultatet
    result_chunks.append(chunk_copy)
    
    # Tilføj note-chunks til resultatet
    if note_chunks:
        result_chunks.extend(note_chunks)
    
    return result_chunks

# ============= ORIGINAL MCP CHUNKER CLASSES =============

# Konfiguration
@dataclass
class ChunkerConfig:
    """Konfiguration for MCP Chunker"""
    input_dir: str = "input"
    output_dir: str = "output"
    cache_dir: str = "cache"
    raw_cache_dir: str = "cache/raw"
    schema_dir: str = "schemas"
    model_name: str = "gemini-1.5-pro-latest"
    max_retries: int = 3
    retry_delay: float = 1.0
    rate_limit_requests_per_minute: int = 30
    rate_limit_tokens_per_minute: int = 50000
    chunk_size_min: int = 100
    chunk_size_max: int = 2000
    log_level: str = "INFO"
    enable_async: bool = True
    max_workers: int = 4
    no_ai_mode: bool = False
    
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
        
        # Danish legal content indicators
        legal_indicators = [
            "§", "stk.", "nr.", "jf.", "lov", "bekendtgørelse", "artikel",
            "litra", "lovbek", "cirkulære", "vejledning", "afgørelse",
            "skattepligtig", "fradrag", "beskatning", "indkomst"
        ]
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
        """Process a single markdown document"""
        start_time = time.time()
        self.logger.info(f"Processing document: {filepath}")
        
        try:
            # Read markdown file
            with open(filepath, 'r', encoding='utf-8') as f:
                markdown_content = f.read()
            
            # Preprocess legal content to add markdown headers
            preprocessed_content = self._preprocess_legal_content(markdown_content)
            
            # Parse markdown into sections
            sections = self._parse_markdown_sections(preprocessed_content)
            chunks = []
            
            self.metrics.total_documents += 1
            
            for i, section in enumerate(sections):
                if not self._is_relevant_section(section):
                    continue
                
                self.metrics.total_chunks += 1
                
                try:
                    chunk = self._process_section_to_chunk(section, i)
                    if chunk:
                        chunks.append(chunk)
                        self.metrics.successful_chunks += 1
                    else:
                        self.metrics.failed_chunks += 1
                except Exception as e:
                    self.logger.error(f"Error processing section {i}: {e}")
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

    def _preprocess_legal_content(self, content: str) -> str:
        """
        Preprocess legal content to add markdown headers for better chunking.
        Converts legal structure (AFSNIT, §, stk.) to markdown headers.
        """
        lines = content.split('\n')
        processed_lines = []
        
        for line in lines:
            # Skip YAML front matter
            if line.strip().startswith('---'):
                processed_lines.append(line)
                continue
                
            # Convert AFSNIT to # header (level 1)
            afsnit_match = re.match(r'^(AFSNIT\s+[IVXLCDM]+)\s*\.?\s*(.*)', line, re.IGNORECASE)
            if afsnit_match:
                afsnit_text = afsnit_match.group(1).strip()
                afsnit_desc = afsnit_match.group(2).strip()
                if afsnit_desc:
                    processed_lines.append(f"# {afsnit_text}. {afsnit_desc}")
                else:
                    processed_lines.append(f"# {afsnit_text}")
                continue
            
            # Convert § paragraphs to ## header (level 2)
            paragraph_match = re.match(r'^§\s*(\d+[A-Za-z]?)\s*\.?\s*(.*)', line)
            if paragraph_match:
                para_num = paragraph_match.group(1)
                para_text = paragraph_match.group(2).strip()
                if para_text:
                    # Extract first part of paragraph text for header
                    header_text = para_text[:80] + "..." if len(para_text) > 80 else para_text
                    processed_lines.append(f"## § {para_num}. {header_text}")
                else:
                    processed_lines.append(f"## § {para_num}")
                continue
            
            # Convert Stk. to ### header (level 3)
            stk_match = re.match(r'^Stk\.\s*(\d+)\s*\.?\s*(.*)', line, re.IGNORECASE)
            if stk_match:
                stk_num = stk_match.group(1)
                stk_text = stk_match.group(2).strip()
                if stk_text:
                    # Extract first part for header
                    header_text = stk_text[:60] + "..." if len(stk_text) > 60 else stk_text
                    processed_lines.append(f"### Stk. {stk_num}. {header_text}")
                else:
                    processed_lines.append(f"### Stk. {stk_num}")
                # Also add the original line as content
                processed_lines.append(line)
                continue
            
            # Convert lovtitle to # header if it appears standalone
            if re.match(r'^[A-ZÆØÅ][a-zæøåA-ZÆØÅ\s]+loven?\s*$', line.strip()) and len(line.strip()) < 50:
                processed_lines.append(f"# {line.strip()}")
                continue
            
            # Keep other lines unchanged
            processed_lines.append(line)
        
        return '\n'.join(processed_lines)

    def _parse_markdown_sections(self, content: str) -> List[Dict]:
        """Parse markdown content into logical sections, recognizing both headers and legal paragraphs"""
        sections = []
        current_section = {
            "header": "",
            "level": 0,
            "content": "",
            "structure_id": ""
        }
        
        lines = content.split('\n')
        section_counter = {'1': 0, '2': 0, '3': 0, '4': 0, '5': 0, '6': 0}
        paragraph_counter = 0
        
        for line in lines:
            # Check for markdown headers first
            header_match = re.match(r'^(#{1,6})\s+(.+)$', line)
            # Check for legal paragraphs (§ 1., § 2., etc.)
            paragraph_match = re.match(r'^§\s*(\d+[A-Za-z]?)\s*\.?\s*(.*)', line)
            # Check for legal sections (AFSNIT I., AFSNIT II., etc.)
            section_match = re.match(r'^(AFSNIT\s+[IVXLCDM]+)\s*\.?\s*(.*)', line, re.IGNORECASE)
            
            if header_match:
                # Save previous section if it has content
                if current_section["content"].strip():
                    sections.append(current_section.copy())
                
                # Start new section
                level = len(header_match.group(1))
                header_text = header_match.group(2).strip()
                
                # Update counters
                section_counter[str(level)] += 1
                # Reset lower level counters
                for i in range(level + 1, 7):
                    section_counter[str(i)] = 0
                
                # Build structure ID
                structure_parts = []
                for i in range(1, level + 1):
                    if section_counter[str(i)] > 0:
                        structure_parts.append(str(section_counter[str(i)]))
                structure_id = '.'.join(structure_parts)
                
                current_section = {
                    "header": header_text,
                    "level": level,
                    "content": line + '\n',
                    "structure_id": structure_id
                }
            elif paragraph_match:
                # Save previous section if it has content
                if current_section["content"].strip():
                    sections.append(current_section.copy())
                
                # Start new section for legal paragraph
                paragraph_counter += 1
                paragraph_num = paragraph_match.group(1)
                paragraph_text = paragraph_match.group(2).strip() if paragraph_match.group(2) else ""
                
                header_text = f"§ {paragraph_num}"
                if paragraph_text:
                    header_text += f" - {paragraph_text}"
                
                current_section = {
                    "header": header_text,
                    "level": 2,  # Treat paragraphs as level 2
                    "content": line + '\n',
                    "structure_id": str(paragraph_counter)
                }
            elif section_match:
                # Save previous section if it has content
                if current_section["content"].strip():
                    sections.append(current_section.copy())
                
                # Start new section for legal section
                section_text = section_match.group(1).strip()
                section_desc = section_match.group(2).strip() if section_match.group(2) else ""
                
                header_text = section_text
                if section_desc:
                    header_text += f" - {section_desc}"
                
                current_section = {
                    "header": header_text,
                    "level": 1,  # Treat sections as level 1
                    "content": line + '\n',
                    "structure_id": f"section_{len(sections) + 1}"
                }
            else:
                # Add line to current section
                current_section["content"] += line + '\n'
        
        # Add final section
        if current_section["content"].strip():
            sections.append(current_section)
        
        return sections
    
    def _is_relevant_section(self, section: Dict) -> bool:
        """Check if section is relevant for chunking"""
        content = section.get("content", "")
        
        # Skip empty sections
        if not content.strip():
            return False
        
        # Skip very short sections (less than 50 chars)
        if len(content.strip()) < 50:
            return False
        
        # Skip sections that are just headers
        if section.get("header") and len(content.strip()) < len(section["header"]) + 10:
            return False
        
        return True
    
    def _process_section_to_chunk(self, section: Dict, section_index: int) -> Optional[Dict]:
        """Process a single markdown section to chunk"""
        prompt = self._build_markdown_chunk_prompt(section, section_index)
        
        # Try cache first
        cached = self.cache.get_cached_analysis(prompt)
        if cached:
            self.metrics.cached_chunks += 1
            return cached
        
        # Check if no-AI mode is enabled
        if getattr(self.config, 'no_ai_mode', False):
            # Generate fallback response without AI call
            result = self._generate_fallback_chunk(section, section_index)
            if result:
                # Save to cache for consistency
                self.cache.save_analysis_to_cache(prompt, result)
                # Validate quality
                quality_report = self.validator.validate_chunk_quality(result)
                result["quality_report"] = quality_report
                return result
            else:
                self.metrics.api_errors += 1
                return None
        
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

    def _generate_fallback_chunk(self, section: Dict, section_index: int) -> Dict:
        """Generate a fallback chunk without AI analysis"""
        header = section.get("header", "")
        content = section.get("content", "")
        structure_id = section.get("structure_id", "")
        level = section.get("level", 0)
        
        # Extract basic law info from content
        law_id = "unknown"
        year = datetime.now().year
        title = header if header else "Ukendt sektion"
        
        # Try to extract year from content
        year_match = re.search(r'(\d{4})', content)
        if year_match:
            year = int(year_match.group(1))
        
        # Clean content for embedding
        clean_content = re.sub(r'^#{1,6}\s+', '', content)  # Remove header markers
        clean_content = clean_content.strip()
        
        # Limit content size
        if len(clean_content) > self.config.chunk_size_max:
            clean_content = clean_content[:self.config.chunk_size_max] + "..."
        
        return {
            "metadata": {
                "law_id": law_id,
                "year": year,
                "title": title,
                "chunk_id": str(uuid.uuid4()),
                "structure_id": structure_id,
                "summary": f"Fallback chunk for {title}",
                "status": "fallback"
            },
            "embedding_text": clean_content,
            "quality_score": 0.5  # Medium quality for fallback
        }

    def _build_markdown_chunk_prompt(self, section: Dict, section_index: int) -> str:
        """Build comprehensive prompt for markdown chunking"""
        header = section.get("header", "")
        content = section.get("content", "")
        structure_id = section.get("structure_id", "")
        level = section.get("level", 0)
        
        return f"""
Chunk følgende juridiske markdown sektion til MCP-format med følgende krav:

1. VIGTIG: BEVAR ALLE juridiske henvisninger præcist:
   - § henvisninger (f.eks. "§ 2, stk. 1, nr. 3")  
   - Lovforkortelser (f.eks. "LL § 16, stk. 2", "KGL § 17")
   - Fodnoter og numre (f.eks. "(1)", "(2)", "nr. 1-5")
   - Kombinerede henvisninger (f.eks. "jf. § 6b")

2. Metadata skal indeholde:
   - law_id: ID for loven (udled fra indholdet)
   - year: År for loven (udled fra indholdet)  
   - title: Titel på sektionen
   - chunk_id: Generer unik UUID
   - structure_id: "{structure_id}"
   - summary: Kort sammendrag af sektionens juridiske indhold

3. Embedding text skal:
   - Bevare alle juridiske strukturer (§, stk., nr., litra)
   - Være søgbar for juridiske begreber
   - Indeholde komplette henvisninger
   - Størrelse mellem {self.config.chunk_size_min} og {self.config.chunk_size_max} tegn

Markdown sektion {section_index + 1}:
Header: {header}
Level: {level}
Structure ID: {structure_id}
Content:
{content}

Returner kun valid JSON der matcher chunk schema. BEVAR alle juridiske referencer og nummerering.
"""



    def _save_processing_result(self, filename: str, chunks: List[Dict]) -> Dict:
        """Save processing results in JSONL format (one JSON per line)"""
        base = Path(filename).stem
        output_file = Path(self.config.output_dir) / f"{base}_chunks.jsonl"
        
        try:
            # Save chunks in JSONL format - one JSON object per line
            with open(output_file, "w", encoding="utf-8") as f:
                for chunk in chunks:
                    f.write(json.dumps(chunk, ensure_ascii=False) + '\n')
            
            # Also save metadata separately
            metadata_file = Path(self.config.output_dir) / f"{base}_metadata.json"
            metadata = {
                "source_file": filename,
                "processed_at": datetime.now().isoformat(),
                "total_chunks": len(chunks),
                "processing_config": {
                    "model": self.config.model_name,
                    "chunk_size_range": [self.config.chunk_size_min, self.config.chunk_size_max]
                },
                "quality_summary": self._generate_quality_summary(chunks)
            }
            
            with open(metadata_file, "w", encoding="utf-8") as f:
                json.dump(metadata, f, indent=2, ensure_ascii=False)
            
            self.logger.info(f"Results saved to: {output_file}")
            self.logger.info(f"Metadata saved to: {metadata_file}")
            return {"success": True, "output_file": str(output_file), "metadata_file": str(metadata_file), "chunks": len(chunks)}
            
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
        
        doc_files = list(input_path.glob("*.md"))
        if not doc_files:
            self.logger.warning("No .md files found in input directory")
            return {"warning": "No .md files found"}
        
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
    parser.add_argument("--no-ai", action="store_true", help="Run without AI - generate fallback chunks only")
    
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
    if getattr(args, 'no_ai', False):
        config.no_ai_mode = True
    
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
