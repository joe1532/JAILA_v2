#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cache Management Script til MCP Chunker
Administrer, analyser og ryd op i cache data
"""

import os
import json
import argparse
import logging
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import hashlib
import yaml
from dataclasses import dataclass

# Konfiguration
@dataclass
class CacheConfig:
    """Konfiguration for cache manager"""
    cache_dir: str = "cache"
    raw_cache_dir: str = "cache/raw"
    max_cache_size_mb: int = 500
    max_raw_size_mb: int = 200
    default_max_age_days: int = 30
    log_level: str = "INFO"
    
    @classmethod
    def from_file(cls, config_path: str) -> 'CacheConfig':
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

class CacheAnalyzer:
    """Analyser cache performance og indhold"""
    
    def __init__(self, config: CacheConfig):
        self.config = config
        self.cache_dir = Path(config.cache_dir)
        self.raw_cache_dir = Path(config.raw_cache_dir)
        self.logger = self._setup_logging()
        
        # Ensure directories exist
        self._ensure_directories()
    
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
    
    def _ensure_directories(self) -> None:
        """Ensure cache directories exist"""
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            self.raw_cache_dir.mkdir(parents=True, exist_ok=True)
            self.logger.info(f"Cache directories ensured: {self.cache_dir}, {self.raw_cache_dir}")
        except Exception as e:
            self.logger.error(f"Failed to create cache directories: {e}")
            raise
    
    def analyze_cache_performance(self) -> Dict:
        """Analyser cache performance og usage"""
        try:
            self.logger.info("Starting cache performance analysis")
            
            # Find alle cache filer
            cache_files = list(self.cache_dir.glob("*.json"))
            raw_files = list(self.raw_cache_dir.glob("*.raw"))
            
            if not cache_files and not raw_files:
                self.logger.warning("No cache files found")
                return {"error": "Ingen cache filer fundet"}
            
            # Analyser cache filer
            cache_analysis = self._analyze_cache_files(cache_files)
            
            # Analyser rå svar
            raw_analysis = self._analyze_raw_files(raw_files)
            
            # Generate health score
            health_score = self._calculate_health_score(cache_analysis, raw_analysis)
            
            # Kombiner
            result = {
                "timestamp": datetime.now().isoformat(),
                "cache_summary": cache_analysis,
                "raw_summary": raw_analysis,
                "health_score": health_score,
                "recommendations": self._generate_recommendations(cache_analysis, raw_analysis)
            }
            
            self.logger.info(f"Analysis completed. Health score: {health_score}/100")
            return result
            
        except Exception as e:
            self.logger.error(f"Error during cache analysis: {e}")
            return {"error": f"Analysis failed: {str(e)}"}

    def _analyze_cache_files(self, files: List[Path]) -> Dict:
        """Analyze cache files with detailed metrics"""
        try:
            if not files:
                return {"total_files": 0, "total_size_mb": 0, "latest_modified": None}
            
            file_sizes = [f.stat().st_size for f in files]
            modification_times = [f.stat().st_mtime for f in files]
            
            stats = {
                "total_files": len(files),
                "total_size_mb": sum(file_sizes) / 1_000_000,
                "average_size_kb": sum(file_sizes) / len(files) / 1000,
                "largest_file_mb": max(file_sizes) / 1_000_000,
                "latest_modified": max(modification_times),
                "oldest_modified": min(modification_times),
                "files_last_week": len([t for t in modification_times 
                                     if datetime.now().timestamp() - t < 7 * 24 * 3600])
            }
            
            self.logger.debug(f"Cache files analysis: {stats}")
            return stats
            
        except Exception as e:
            self.logger.error(f"Error analyzing cache files: {e}")
            return {"error": str(e)}

    def _analyze_raw_files(self, files: List[Path]) -> Dict:
        """Analyze raw files with detailed metrics"""
        try:
            if not files:
                return {"total_files": 0, "total_size_mb": 0, "latest_modified": None}
            
            file_sizes = [f.stat().st_size for f in files]
            modification_times = [f.stat().st_mtime for f in files]
            
            stats = {
                "total_files": len(files),
                "total_size_mb": sum(file_sizes) / 1_000_000,
                "average_size_kb": sum(file_sizes) / len(files) / 1000,
                "largest_file_mb": max(file_sizes) / 1_000_000,
                "latest_modified": max(modification_times),
                "oldest_modified": min(modification_times),
                "files_last_week": len([t for t in modification_times 
                                     if datetime.now().timestamp() - t < 7 * 24 * 3600])
            }
            
            self.logger.debug(f"Raw files analysis: {stats}")
            return stats
            
        except Exception as e:
            self.logger.error(f"Error analyzing raw files: {e}")
            return {"error": str(e)}

    def _calculate_health_score(self, cache_data: Dict, raw_data: Dict) -> int:
        """Calculate cache health score (0-100)"""
        score = 100
        
        # Penalize large cache sizes
        if cache_data.get("total_size_mb", 0) > self.config.max_cache_size_mb:
            score -= 20
        
        if raw_data.get("total_size_mb", 0) > self.config.max_raw_size_mb:
            score -= 15
        
        # Bonus for recent activity
        if cache_data.get("files_last_week", 0) > 0:
            score += 10
        
        # Penalize if no files
        if cache_data.get("total_files", 0) == 0 and raw_data.get("total_files", 0) == 0:
            score = 0
        
        return max(0, min(100, score))

    def _generate_recommendations(self, cache_data: Dict, raw_data: Dict) -> List[str]:
        """Generate intelligent recommendations"""
        recs = []
        
        cache_size = cache_data.get("total_size_mb", 0)
        raw_size = raw_data.get("total_size_mb", 0)
        
        if cache_size > self.config.max_cache_size_mb:
            recs.append(f"Cache fylder {cache_size:.1f} MB – overvej oprydning (grænse: {self.config.max_cache_size_mb} MB)")
        
        if raw_size > self.config.max_raw_size_mb:
            recs.append(f"Raw responses fylder {raw_size:.1f} MB – kan slettes efter brug (grænse: {self.config.max_raw_size_mb} MB)")
        
        if cache_data.get("files_last_week", 0) == 0:
            recs.append("Ingen cache aktivitet den sidste uge – systemet bruges muligvis ikke")
        
        if cache_data.get("total_files", 0) > 1000:
            recs.append("Mange cache filer – overvej at konsolidere eller arkivere gamle")
        
        return recs

    def cleanup_cache(self, max_age_days: Optional[int] = None) -> Dict:
        """Clean up old cache files with detailed reporting"""
        if max_age_days is None:
            max_age_days = self.config.default_max_age_days
        
        try:
            self.logger.info(f"Starting cache cleanup (max age: {max_age_days} days)")
            
            now = datetime.now()
            deleted_files = []
            total_size_freed = 0
            
            for folder in [self.cache_dir, self.raw_cache_dir]:
                if not folder.exists():
                    continue
                    
                for file in folder.glob("*"):
                    if file.is_file():
                        try:
                            file_age = now - datetime.fromtimestamp(file.stat().st_mtime)
                            if file_age.days > max_age_days:
                                file_size = file.stat().st_size
                                file.unlink()
                                deleted_files.append(str(file))
                                total_size_freed += file_size
                        except Exception as e:
                            self.logger.warning(f"Could not process file {file}: {e}")
            
            result = {
                "deleted_files": deleted_files,
                "files_deleted": len(deleted_files),
                "size_freed_mb": total_size_freed / 1_000_000,
                "max_age_days": max_age_days,
                "timestamp": now.isoformat()
            }
            
            self.logger.info(f"Cleanup completed: {len(deleted_files)} files deleted, {total_size_freed/1_000_000:.1f} MB freed")
            return result
            
        except Exception as e:
            self.logger.error(f"Error during cleanup: {e}")
            return {"error": f"Cleanup failed: {str(e)}"}

    def find_duplicate_analyses(self) -> Dict:
        """Find duplicate analyses with improved detection"""
        try:
            self.logger.info("Starting duplicate analysis")
            
            hashes = {}
            duplicates = []
            total_duplicates_size = 0
            
            for file in self.cache_dir.glob("*.json"):
                try:
                    with open(file, "rb") as f:
                        content = f.read()
                        file_hash = hashlib.md5(content).hexdigest()
                        file_size = len(content)
                    
                    if file_hash in hashes:
                        duplicates.append({
                            "file": str(file),
                            "duplicate_of": hashes[file_hash]["file"],
                            "size_mb": file_size / 1_000_000
                        })
                        total_duplicates_size += file_size
                    else:
                        hashes[file_hash] = {
                            "file": str(file),
                            "size": file_size
                        }
                except Exception as e:
                    self.logger.warning(f"Could not process file {file}: {e}")
            
            result = {
                "duplicates": duplicates,
                "total_duplicates": len(duplicates),
                "total_wasted_space_mb": total_duplicates_size / 1_000_000,
                "timestamp": datetime.now().isoformat()
            }
            
            self.logger.info(f"Duplicate analysis completed: {len(duplicates)} duplicates found")
            return result
            
        except Exception as e:
            self.logger.error(f"Error during duplicate analysis: {e}")
            return {"error": f"Duplicate analysis failed: {str(e)}"}

    def export_cache_report(self, output_file: str = "cache_report.json") -> Dict:
        """Export comprehensive cache report"""
        try:
            self.logger.info(f"Exporting cache report to {output_file}")
            
            report = {
                "analysis": self.analyze_cache_performance(),
                "duplicates": self.find_duplicate_analyses(),
                "config": {
                    "cache_dir": str(self.cache_dir),
                    "raw_cache_dir": str(self.raw_cache_dir),
                    "max_cache_size_mb": self.config.max_cache_size_mb,
                    "max_raw_size_mb": self.config.max_raw_size_mb
                }
            }
            
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2, ensure_ascii=False)
            
            self.logger.info(f"Report exported successfully to {output_file}")
            return {"success": True, "report_file": output_file}
            
        except Exception as e:
            self.logger.error(f"Error exporting report: {e}")
            return {"error": f"Export failed: {str(e)}"}

def main():
    parser = argparse.ArgumentParser(description="Cache Management Script")
    parser.add_argument("--config", default="cache_config.yaml", help="Configuration file path")
    parser.add_argument("--cleanup", action="store_true", help="Ryd op i gamle cache filer")
    parser.add_argument("--duplicates", action="store_true", help="Find dubletter")
    parser.add_argument("--report", action="store_true", help="Eksporter cache rapport")
    parser.add_argument("--max_age", type=int, help="Max alder i dage for sletning")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose logging")

    args = parser.parse_args()
    
    # Load configuration
    config = CacheConfig.from_file(args.config)
    if args.verbose:
        config.log_level = "DEBUG"
    
    analyzer = CacheAnalyzer(config)

    try:
        if args.cleanup:
            result = analyzer.cleanup_cache(args.max_age)
            if "error" in result:
                print(f"Fejl: {result['error']}")
            else:
                print(f"Oprydning fuldført: {result['files_deleted']} filer slettet, {result['size_freed_mb']:.1f} MB frigivet")
        elif args.duplicates:
            result = analyzer.find_duplicate_analyses()
            if "error" in result:
                print(f"Fejl: {result['error']}")
            else:
                print(f"Dubletter fundet: {result['total_duplicates']} ({result['total_wasted_space_mb']:.1f} MB spild)")
                if result['duplicates']:
                    print("\nDetaljer:")
                    for dup in result['duplicates']:
                        print(f"  {dup['file']} (dublet af {dup['duplicate_of']})")
        elif args.report:
            result = analyzer.export_cache_report()
            if "error" in result:
                print(f"Fejl: {result['error']}")
            else:
                print(f"Rapport eksporteret til {result['report_file']}")
        else:
            result = analyzer.analyze_cache_performance()
            if "error" in result:
                print(f"Fejl: {result['error']}")
            else:
                print(json.dumps(result, indent=2, ensure_ascii=False))
    
    except KeyboardInterrupt:
        print("\nAfbrudt af bruger")
    except Exception as e:
        print(f"Uventet fejl: {e}")

if __name__ == "__main__":
    main()
