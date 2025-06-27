#!/usr/bin/env python3
"""
Temporal Retriever for JAILA RAG System
Handles version-aware queries with automatic newest version selection as default
"""

import time
import logging
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime, date
import re
import weaviate

logger = logging.getLogger(__name__)

@dataclass
class VersionInfo:
    """Information about a specific version"""
    law_version: str
    effective_from: str
    effective_to: Optional[str]
    chunk_count: int
    is_current: bool

@dataclass
class TemporalResult:
    """Result from temporal query"""
    chunks: List[Dict[str, Any]]
    version_used: str
    effective_date: str
    query_date: Optional[str]
    fallback_used: bool
    version_info: Optional[VersionInfo]

@dataclass
class ComparisonResult:
    """Result from version comparison"""
    version1_chunks: List[Dict[str, Any]]
    version2_chunks: List[Dict[str, Any]]
    version1_info: VersionInfo
    version2_info: VersionInfo
    differences: List[Dict[str, Any]]
    comparison_summary: str

class TemporalRetriever:
    """
    Temporal-aware retriever that handles multiple versions of legal documents
    
    Key Features:
    - Automatic newest version selection as default
    - Point-in-time queries ("retstilstand på X tidspunkt")
    - Version comparison capabilities
    - Fallback to newest version when specific version not found
    """
    
    def __init__(self, client: weaviate.Client, verbose: bool = False):
        self.client = client
        self.verbose = verbose
        self.version_cache = {}  # Cache for version information
        
        if self.verbose:
            logger.info("🕐 TemporalRetriever initialized with newest-version-first strategy")
    
    def query(self, query: str, target_date: Optional[str] = None, 
              law_version: Optional[str] = None, limit: int = 10) -> TemporalResult:
        """
        Main temporal query method
        
        Args:
            query: Search query
            target_date: Target date (YYYY-MM-DD) for point-in-time query
            law_version: Specific version to query (optional)
            limit: Maximum results
            
        Returns:
            TemporalResult with version-aware results
        """
        if self.verbose:
            logger.info(f"🕐 Temporal Query: '{query}'")
            if target_date:
                logger.info(f"   Target date: {target_date}")
            if law_version:
                logger.info(f"   Specific version: {law_version}")
        
        start_time = time.time()
        
        try:
            # Step 1: Determine which version to use
            if law_version:
                # Use specific version if provided
                version_to_use = law_version
                effective_date = self._get_version_effective_date(law_version)
            elif target_date:
                # Find version active at target date
                version_to_use, effective_date = self._find_version_at_date(target_date, query)
            else:
                # DEFAULT: Use newest version
                version_to_use, effective_date = self._get_newest_version(query)
            
            if self.verbose:
                logger.info(f"   Using version: {version_to_use} (effective: {effective_date})")
            
            # Step 2: Execute temporal query
            chunks = self._execute_temporal_query(query, version_to_use, effective_date, limit)
            
            # Step 3: Fallback to newest version if no results and not already using newest
            fallback_used = False
            if not chunks and version_to_use != self._get_newest_version(query)[0]:
                if self.verbose:
                    logger.info("   No results found, falling back to newest version")
                
                newest_version, newest_date = self._get_newest_version(query)
                chunks = self._execute_temporal_query(query, newest_version, newest_date, limit)
                version_to_use = newest_version
                effective_date = newest_date
                fallback_used = True
            
            # Step 4: Get version info
            version_info = self._get_version_info(version_to_use)
            
            execution_time = time.time() - start_time
            if self.verbose:
                logger.info(f"   Found {len(chunks)} results in {execution_time:.3f}s")
            
            return TemporalResult(
                chunks=chunks,
                version_used=version_to_use,
                effective_date=effective_date,
                query_date=target_date,
                fallback_used=fallback_used,
                version_info=version_info
            )
            
        except Exception as e:
            logger.error(f"Temporal query failed: {e}")
            # Emergency fallback to standard search
            return self._emergency_fallback(query, limit)
    
    def compare_versions(self, query: str, version1: str, version2: str, 
                        limit: int = 5) -> ComparisonResult:
        """
        Compare two versions of legal documents
        
        Args:
            query: Search query
            version1: First version to compare
            version2: Second version to compare
            limit: Maximum results per version
            
        Returns:
            ComparisonResult with differences highlighted
        """
        if self.verbose:
            logger.info(f"🔄 Version Comparison: '{query}' ({version1} vs {version2})")
        
        try:
            # Get results from both versions
            v1_date = self._get_version_effective_date(version1)
            v2_date = self._get_version_effective_date(version2)
            
            v1_chunks = self._execute_temporal_query(query, version1, v1_date, limit)
            v2_chunks = self._execute_temporal_query(query, version2, v2_date, limit)
            
            # Get version info
            v1_info = self._get_version_info(version1)
            v2_info = self._get_version_info(version2)
            
            # Analyze differences
            differences = self._analyze_version_differences(v1_chunks, v2_chunks)
            
            # Generate comparison summary
            summary = self._generate_comparison_summary(v1_info, v2_info, differences)
            
            if self.verbose:
                logger.info(f"   Found {len(differences)} differences between versions")
            
            return ComparisonResult(
                version1_chunks=v1_chunks,
                version2_chunks=v2_chunks,
                version1_info=v1_info,
                version2_info=v2_info,
                differences=differences,
                comparison_summary=summary
            )
            
        except Exception as e:
            logger.error(f"Version comparison failed: {e}")
            raise
    
    def get_version_history(self, paragraph: str, law: str) -> List[VersionInfo]:
        """
        Get version history for a specific paragraph
        
        Args:
            paragraph: Paragraph reference (e.g., "§ 16")
            law: Law name (e.g., "Ligningsloven")
            
        Returns:
            List of VersionInfo sorted by effective_from (newest first)
        """
        if self.verbose:
            logger.info(f"📚 Version History: {paragraph} in {law}")
        
        try:
            # Query all versions of the paragraph
            query_builder = self.client.query.get("LegalDocument", [
                "law_version", "effective_from", "effective_to", "chunk_id"
            ]).with_where({
                "operator": "And",
                "operands": [
                    {
                        "path": ["paragraph"],
                        "operator": "Equal",
                        "valueText": paragraph.replace("§", "").strip()
                    },
                    {
                        "path": ["title"],
                        "operator": "Like",
                        "valueText": f"*{law}*"
                    }
                ]
            })
            
            result = query_builder.do()
            
            if not result.get('data', {}).get('Get', {}).get('LegalDocument'):
                return []
            
            # Group by version and create VersionInfo objects
            version_groups = {}
            for chunk in result['data']['Get']['LegalDocument']:
                version = chunk.get('law_version', 'unknown')
                if version not in version_groups:
                    version_groups[version] = {
                        'effective_from': chunk.get('effective_from', ''),
                        'effective_to': chunk.get('effective_to'),
                        'chunks': []
                    }
                version_groups[version]['chunks'].append(chunk)
            
            # Create VersionInfo objects
            version_infos = []
            current_date = datetime.now().strftime('%Y-%m-%d')
            
            for version, data in version_groups.items():
                is_current = (
                    data['effective_from'] <= current_date and
                    (not data['effective_to'] or data['effective_to'] >= current_date)
                )
                
                version_info = VersionInfo(
                    law_version=version,
                    effective_from=data['effective_from'],
                    effective_to=data['effective_to'],
                    chunk_count=len(data['chunks']),
                    is_current=is_current
                )
                version_infos.append(version_info)
            
            # Sort by effective_from (newest first)
            version_infos.sort(key=lambda x: x.effective_from, reverse=True)
            
            if self.verbose:
                logger.info(f"   Found {len(version_infos)} versions")
            
            return version_infos
            
        except Exception as e:
            logger.error(f"Version history query failed: {e}")
            return []
    
    def _get_newest_version(self, query: str) -> Tuple[str, str]:
        """
        Get the newest version for a query (DEFAULT BEHAVIOR)
        
        Returns:
            Tuple of (version, effective_date)
        """
        try:
            # Extract law from query for targeted search
            law_filter = self._detect_law_from_query(query)
            
            query_builder = self.client.query.get("LegalDocument", [
                "law_version", "effective_from"
            ])
            
            if law_filter:
                query_builder = query_builder.with_where({
                    "path": ["title"],
                    "operator": "Like",
                    "valueText": f"*{law_filter}*"
                })
            
            # Get all versions and find the newest
            result = query_builder.with_limit(1000).do()
            
            if not result.get('data', {}).get('Get', {}).get('LegalDocument'):
                return "unknown", datetime.now().strftime('%Y-%m-%d')
            
            # Find newest version by effective_from date
            newest_version = None
            newest_date = "1900-01-01"  # Very old date as starting point
            
            for chunk in result['data']['Get']['LegalDocument']:
                version = chunk.get('law_version', 'unknown')
                effective_from = chunk.get('effective_from', '1900-01-01')
                
                if effective_from > newest_date:
                    newest_date = effective_from
                    newest_version = version
            
            if self.verbose:
                logger.info(f"   Newest version: {newest_version} (effective: {newest_date})")
            
            return newest_version or "unknown", newest_date
            
        except Exception as e:
            logger.error(f"Failed to get newest version: {e}")
            return "unknown", datetime.now().strftime('%Y-%m-%d')
    
    def _find_version_at_date(self, target_date: str, query: str) -> Tuple[str, str]:
        """
        Find the version that was active at a specific date
        
        Args:
            target_date: Target date (YYYY-MM-DD)
            query: Query for law context
            
        Returns:
            Tuple of (version, effective_date)
        """
        try:
            law_filter = self._detect_law_from_query(query)
            
            # Build temporal filter
            where_conditions = [
                {
                    "path": ["effective_from"],
                    "operator": "LessThanEqual",
                    "valueText": target_date
                },
                {
                    "operator": "Or",
                    "operands": [
                        {
                            "path": ["effective_to"],
                            "operator": "GreaterThanEqual",
                            "valueText": target_date
                        },
                        {
                            "path": ["effective_to"],
                            "operator": "IsNull",
                            "valueBoolean": True
                        }
                    ]
                }
            ]
            
            if law_filter:
                where_conditions.append({
                    "path": ["title"],
                    "operator": "Like",
                    "valueText": f"*{law_filter}*"
                })
            
            query_builder = self.client.query.get("LegalDocument", [
                "law_version", "effective_from"
            ]).with_where({
                "operator": "And",
                "operands": where_conditions
            })
            
            result = query_builder.with_limit(100).do()
            
            if not result.get('data', {}).get('Get', {}).get('LegalDocument'):
                # Fallback to newest version
                if self.verbose:
                    logger.info(f"   No version found for {target_date}, using newest")
                return self._get_newest_version(query)
            
            # Find the version with the latest effective_from that's still <= target_date
            best_version = None
            best_date = "1900-01-01"
            
            for chunk in result['data']['Get']['LegalDocument']:
                version = chunk.get('law_version', 'unknown')
                effective_from = chunk.get('effective_from', '1900-01-01')
                
                if effective_from <= target_date and effective_from > best_date:
                    best_date = effective_from
                    best_version = version
            
            if best_version:
                return best_version, best_date
            else:
                # Fallback to newest version
                return self._get_newest_version(query)
                
        except Exception as e:
            logger.error(f"Failed to find version at date {target_date}: {e}")
            return self._get_newest_version(query)
    
    def _execute_temporal_query(self, query: str, version: str, 
                               effective_date: str, limit: int) -> List[Dict[str, Any]]:
        """
        Execute query with version constraints
        
        Args:
            query: Search query
            version: Target version
            effective_date: Effective date for the version
            limit: Maximum results
            
        Returns:
            List of matching chunks
        """
        try:
            # Build query with version filter
            query_builder = self.client.query.get("LegalDocument", [
                "chunk_id", "text", "title", "paragraph", "stk", "nr",
                "law_number", "law_version", "effective_from", "effective_to",
                "rule_type", "summary", "keywords", "entities"
            ])
            
            # Add semantic search
            query_builder = query_builder.with_near_text({"concepts": [query]})
            
            # Add version filter
            where_conditions = []
            
            if version != "unknown":
                where_conditions.append({
                    "path": ["law_version"],
                    "operator": "Equal",
                    "valueText": version
                })
            
            # Add law filter if detected
            law_filter = self._detect_law_from_query(query)
            if law_filter:
                where_conditions.append({
                    "path": ["title"],
                    "operator": "Like",
                    "valueText": f"*{law_filter}*"
                })
            
            # Apply filters
            if where_conditions:
                if len(where_conditions) == 1:
                    query_builder = query_builder.with_where(where_conditions[0])
                else:
                    query_builder = query_builder.with_where({
                        "operator": "And",
                        "operands": where_conditions
                    })
            
            # Execute query
            result = query_builder.with_limit(limit).do()
            
            if result.get('data', {}).get('Get', {}).get('LegalDocument'):
                chunks = result['data']['Get']['LegalDocument']
                
                # Add temporal metadata to each chunk
                for chunk in chunks:
                    chunk['_temporal_metadata'] = {
                        'version_used': version,
                        'effective_date': effective_date,
                        'is_current_version': version == self._get_newest_version(query)[0]
                    }
                
                return chunks
            else:
                return []
                
        except Exception as e:
            logger.error(f"Temporal query execution failed: {e}")
            return []
    
    def _detect_law_from_query(self, query: str) -> Optional[str]:
        """Detect which law is referenced in the query"""
        query_lower = query.lower()
        
        law_patterns = {
            'ligningsloven': ['ligningslov', 'ligningsloven'],
            'kildeskatteloven': ['kildeskat', 'kildeskatteloven'],
            'aktieavancebeskatningsloven': ['aktieavance', 'aktieavancebeskatningsloven'],
            'statsskatteloven': ['statsskat', 'statsskatteloven']
        }
        
        for law, patterns in law_patterns.items():
            if any(pattern in query_lower for pattern in patterns):
                return law
        
        return None
    
    def _get_version_effective_date(self, version: str) -> str:
        """Get effective date for a specific version"""
        try:
            result = self.client.query.get("LegalDocument", [
                "effective_from"
            ]).with_where({
                "path": ["law_version"],
                "operator": "Equal",
                "valueText": version
            }).with_limit(1).do()
            
            if result.get('data', {}).get('Get', {}).get('LegalDocument'):
                return result['data']['Get']['LegalDocument'][0].get('effective_from', '')
            
            return datetime.now().strftime('%Y-%m-%d')
            
        except Exception as e:
            logger.error(f"Failed to get effective date for version {version}: {e}")
            return datetime.now().strftime('%Y-%m-%d')
    
    def _get_version_info(self, version: str) -> VersionInfo:
        """Get detailed information about a version"""
        try:
            # Check cache first
            if version in self.version_cache:
                return self.version_cache[version]
            
            # Query version information
            result = self.client.query.get("LegalDocument", [
                "law_version", "effective_from", "effective_to", "chunk_id"
            ]).with_where({
                "path": ["law_version"],
                "operator": "Equal",
                "valueText": version
            }).with_limit(1000).do()
            
            if not result.get('data', {}).get('Get', {}).get('LegalDocument'):
                return VersionInfo(version, "", None, 0, False)
            
            chunks = result['data']['Get']['LegalDocument']
            effective_from = chunks[0].get('effective_from', '')
            effective_to = chunks[0].get('effective_to')
            
            # Check if current version
            current_date = datetime.now().strftime('%Y-%m-%d')
            is_current = (
                effective_from <= current_date and
                (not effective_to or effective_to >= current_date)
            )
            
            version_info = VersionInfo(
                law_version=version,
                effective_from=effective_from,
                effective_to=effective_to,
                chunk_count=len(chunks),
                is_current=is_current
            )
            
            # Cache the result
            self.version_cache[version] = version_info
            
            return version_info
            
        except Exception as e:
            logger.error(f"Failed to get version info for {version}: {e}")
            return VersionInfo(version, "", None, 0, False)
    
    def _analyze_version_differences(self, v1_chunks: List[Dict], 
                                   v2_chunks: List[Dict]) -> List[Dict[str, Any]]:
        """Analyze differences between two versions"""
        differences = []
        
        # Create maps for easier comparison
        v1_map = {chunk.get('paragraph', ''): chunk for chunk in v1_chunks}
        v2_map = {chunk.get('paragraph', ''): chunk for chunk in v2_chunks}
        
        # Find all paragraphs
        all_paragraphs = set(v1_map.keys()) | set(v2_map.keys())
        
        for paragraph in all_paragraphs:
            v1_chunk = v1_map.get(paragraph)
            v2_chunk = v2_map.get(paragraph)
            
            if v1_chunk and not v2_chunk:
                differences.append({
                    'type': 'removed',
                    'paragraph': paragraph,
                    'description': f'Paragraph {paragraph} was removed',
                    'old_text': v1_chunk.get('text', ''),
                    'new_text': None
                })
            elif v2_chunk and not v1_chunk:
                differences.append({
                    'type': 'added',
                    'paragraph': paragraph,
                    'description': f'Paragraph {paragraph} was added',
                    'old_text': None,
                    'new_text': v2_chunk.get('text', '')
                })
            elif v1_chunk and v2_chunk:
                v1_text = v1_chunk.get('text', '')
                v2_text = v2_chunk.get('text', '')
                
                if v1_text != v2_text:
                    differences.append({
                        'type': 'modified',
                        'paragraph': paragraph,
                        'description': f'Paragraph {paragraph} was modified',
                        'old_text': v1_text,
                        'new_text': v2_text
                    })
        
        return differences
    
    def _generate_comparison_summary(self, v1_info: VersionInfo, v2_info: VersionInfo, 
                                   differences: List[Dict]) -> str:
        """Generate a summary of version comparison"""
        summary_parts = [
            f"Comparison between {v1_info.law_version} ({v1_info.effective_from}) and {v2_info.law_version} ({v2_info.effective_from})",
            f"Found {len(differences)} differences:"
        ]
        
        # Count difference types
        added = len([d for d in differences if d['type'] == 'added'])
        removed = len([d for d in differences if d['type'] == 'removed'])
        modified = len([d for d in differences if d['type'] == 'modified'])
        
        if added:
            summary_parts.append(f"- {added} paragraphs added")
        if removed:
            summary_parts.append(f"- {removed} paragraphs removed")
        if modified:
            summary_parts.append(f"- {modified} paragraphs modified")
        
        return "\n".join(summary_parts)
    
    def _emergency_fallback(self, query: str, limit: int) -> TemporalResult:
        """Emergency fallback to standard search when temporal query fails"""
        try:
            if self.verbose:
                logger.info("   Using emergency fallback to standard search")
            
            # Simple semantic search without version constraints
            result = self.client.query.get("LegalDocument", [
                "chunk_id", "text", "title", "paragraph", "stk", "nr",
                "law_number", "law_version", "effective_from"
            ]).with_near_text({"concepts": [query]}).with_limit(limit).do()
            
            chunks = []
            if result.get('data', {}).get('Get', {}).get('LegalDocument'):
                chunks = result['data']['Get']['LegalDocument']
            
            return TemporalResult(
                chunks=chunks,
                version_used="emergency_fallback",
                effective_date=datetime.now().strftime('%Y-%m-%d'),
                query_date=None,
                fallback_used=True,
                version_info=None
            )
            
        except Exception as e:
            logger.error(f"Emergency fallback failed: {e}")
            return TemporalResult([], "failed", "", None, True, None)