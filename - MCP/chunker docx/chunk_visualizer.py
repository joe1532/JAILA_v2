#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Chunk Structure Visualizer
Analyser og visualiser chunk-struktur fra MCP chunker output
"""

import json
import argparse
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from dataclasses import dataclass
import seaborn as sns
import networkx as nx
from collections import defaultdict, Counter
import pandas as pd

# Set up plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

@dataclass
class ChunkAnalysis:
    """Data struktur for chunk analyse"""
    total_chunks: int = 0
    avg_length: float = 0.0
    min_length: int = 0
    max_length: int = 0
    quality_scores: List[float] = None
    structure_levels: Dict[str, int] = None
    chunk_distribution: Dict[str, int] = None
    semantic_gaps: List[Dict] = None
    
    def __post_init__(self):
        if self.quality_scores is None:
            self.quality_scores = []
        if self.structure_levels is None:
            self.structure_levels = {}
        if self.chunk_distribution is None:
            self.chunk_distribution = {}
        if self.semantic_gaps is None:
            self.semantic_gaps = []

class ChunkVisualizer:
    """Visualiser chunk struktur og kvalitet"""
    
    def __init__(self, output_dir: str = "visualizations"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.logger = self._setup_logging()
        
        # Analysis cache
        self.current_analysis: Optional[ChunkAnalysis] = None
        self.chunks_data: List[Dict] = []
        
    def _setup_logging(self) -> logging.Logger:
        """Setup logging configuration"""
        logger = logging.getLogger(__name__)
        logger.setLevel(logging.INFO)
        
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        
        return logger
    
    def load_chunks(self, chunk_file: Path) -> bool:
        """Load chunks from JSON file"""
        try:
            self.logger.info(f"Loading chunks from: {chunk_file}")
            
            with open(chunk_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Handle different JSON structures
            if 'chunks' in data:
                self.chunks_data = data['chunks']
            elif isinstance(data, list):
                self.chunks_data = data
            else:
                self.logger.error("Unknown JSON structure")
                return False
            
            self.logger.info(f"Loaded {len(self.chunks_data)} chunks")
            return True
            
        except Exception as e:
            self.logger.error(f"Error loading chunks: {e}")
            return False
    
    def analyze_chunks(self) -> ChunkAnalysis:
        """Analyser chunk struktur og kvalitet"""
        if not self.chunks_data:
            self.logger.error("No chunks loaded")
            return ChunkAnalysis()
        
        self.logger.info("Analyzing chunk structure...")
        
        analysis = ChunkAnalysis()
        analysis.total_chunks = len(self.chunks_data)
        
        # Analyze lengths
        lengths = []
        quality_scores = []
        structure_levels = defaultdict(int)
        
        for chunk in self.chunks_data:
            # Text length
            text = chunk.get('embedding_text', '')
            lengths.append(len(text))
            
            # Quality score
            quality_report = chunk.get('quality_report', {})
            score = quality_report.get('overall_score', 0.0)
            quality_scores.append(score)
            
            # Structure analysis
            metadata = chunk.get('metadata', {})
            structure_id = metadata.get('structure_id', '0')
            level = len(structure_id.split('.'))
            structure_levels[f"Level_{level}"] += 1
        
        # Calculate statistics
        if lengths:
            analysis.avg_length = np.mean(lengths)
            analysis.min_length = min(lengths)
            analysis.max_length = max(lengths)
        
        analysis.quality_scores = quality_scores
        analysis.structure_levels = dict(structure_levels)
        
        # Analyze chunk size distribution
        analysis.chunk_distribution = self._analyze_size_distribution(lengths)
        
        # Find semantic gaps
        analysis.semantic_gaps = self._find_semantic_gaps()
        
        self.current_analysis = analysis
        self.logger.info("Chunk analysis completed")
        return analysis
    
    def _analyze_size_distribution(self, lengths: List[int]) -> Dict[str, int]:
        """Analyser størrelsesfordeling af chunks"""
        distribution = {
            "very_small": 0,    # < 100 chars
            "small": 0,         # 100-300 chars
            "medium": 0,        # 300-800 chars
            "large": 0,         # 800-1500 chars
            "very_large": 0     # > 1500 chars
        }
        
        for length in lengths:
            if length < 100:
                distribution["very_small"] += 1
            elif length < 300:
                distribution["small"] += 1
            elif length < 800:
                distribution["medium"] += 1
            elif length < 1500:
                distribution["large"] += 1
            else:
                distribution["very_large"] += 1
        
        return distribution
    
    def _find_semantic_gaps(self) -> List[Dict]:
        """Find potentielle semantiske huller i chunk-strukturen"""
        gaps = []
        
        # Sort chunks by structure_id
        sorted_chunks = sorted(
            self.chunks_data,
            key=lambda x: x.get('metadata', {}).get('structure_id', '0')
        )
        
        prev_structure = None
        for i, chunk in enumerate(sorted_chunks):
            metadata = chunk.get('metadata', {})
            structure_id = metadata.get('structure_id', '0')
            
            if prev_structure:
                # Check for gaps in numbering
                if self._has_structure_gap(prev_structure, structure_id):
                    gaps.append({
                        "type": "structure_gap",
                        "previous": prev_structure,
                        "current": structure_id,
                        "chunk_index": i
                    })
            
            prev_structure = structure_id
        
        return gaps
    
    def _has_structure_gap(self, prev: str, current: str) -> bool:
        """Check if there's a gap in structure numbering"""
        try:
            prev_parts = [int(p) for p in prev.split('.')]
            curr_parts = [int(p) for p in current.split('.')]
            
            # Simple gap detection - can be enhanced
            if len(prev_parts) == len(curr_parts):
                return curr_parts[-1] - prev_parts[-1] > 1
            
        except ValueError:
            pass  # Non-numeric structure IDs
        
        return False
    
    def create_structure_hierarchy(self, save_as: str = "chunk_hierarchy.png") -> Path:
        """Opret hierarkisk visualisering af chunk struktur"""
        if not self.current_analysis:
            self.analyze_chunks()
        
        self.logger.info("Creating structure hierarchy visualization...")
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Create tree structure
        G = nx.DiGraph()
        pos = {}
        
        # Add nodes and edges based on structure_id
        for i, chunk in enumerate(self.chunks_data):
            metadata = chunk.get('metadata', {})
            structure_id = metadata.get('structure_id', f'chunk_{i}')
            title = metadata.get('title', f'Chunk {i}')[:30] + "..."
            
            # Add node
            G.add_node(structure_id, label=title)
            
            # Add edge to parent if applicable
            parts = structure_id.split('.')
            if len(parts) > 1:
                parent_id = '.'.join(parts[:-1])
                if parent_id in G:
                    G.add_edge(parent_id, structure_id)
        
        # Use hierarchical layout
        try:
            pos = nx.spring_layout(G, k=3, iterations=50)
        except:
            pos = nx.random_layout(G)
        
        # Draw the graph
        nx.draw(G, pos, 
                with_labels=True, 
                node_color='lightblue',
                node_size=2000,
                font_size=8,
                font_weight='bold',
                arrows=True,
                ax=ax)
        
        ax.set_title("Chunk Structure Hierarchy", fontsize=16, fontweight='bold')
        
        output_path = self.output_dir / save_as
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"Hierarchy visualization saved: {output_path}")
        return output_path
    
    def create_quality_heatmap(self, save_as: str = "quality_heatmap.png") -> Path:
        """Opret heatmap over chunk kvalitet"""
        if not self.current_analysis:
            self.analyze_chunks()
        
        self.logger.info("Creating quality heatmap...")
        
        # Prepare data for heatmap
        quality_matrix = []
        labels = []
        
        for i, chunk in enumerate(self.chunks_data):
            metadata = chunk.get('metadata', {})
            quality_report = chunk.get('quality_report', {})
            
            structure_id = metadata.get('structure_id', f'chunk_{i}')
            overall_score = quality_report.get('overall_score', 0.0)
            
            # Get individual check scores
            checks = quality_report.get('checks', {})
            scores = [
                1.0 if checks.get('structure', False) else 0.0,
                1.0 if checks.get('required_fields', False) else 0.0,
                checks.get('content_quality', 0.0),
                1.0 if checks.get('hierarchy', False) else 0.0,
                1.0 if checks.get('ai_analysis', False) else 0.0,
                overall_score
            ]
            
            quality_matrix.append(scores)
            labels.append(structure_id)
        
        # Create heatmap
        fig, ax = plt.subplots(figsize=(10, max(8, len(labels) * 0.3)))
        
        quality_array = np.array(quality_matrix)
        
        im = ax.imshow(quality_array, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
        
        # Set ticks and labels
        ax.set_xticks(range(6))
        ax.set_xticklabels([
            'Structure', 'Required\nFields', 'Content\nQuality', 
            'Hierarchy', 'AI Analysis', 'Overall\nScore'
        ], rotation=45, ha='right')
        
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=8)
        
        ax.set_title("Chunk Quality Heatmap", fontsize=16, fontweight='bold')
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Quality Score', rotation=270, labelpad=15)
        
        output_path = self.output_dir / save_as
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"Quality heatmap saved: {output_path}")
        return output_path
    
    def create_size_distribution(self, save_as: str = "size_distribution.png") -> Path:
        """Opret visualisering af chunk størrelse fordeling"""
        if not self.current_analysis:
            self.analyze_chunks()
        
        self.logger.info("Creating size distribution visualization...")
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # 1. Histogram of chunk lengths
        lengths = [len(chunk.get('embedding_text', '')) for chunk in self.chunks_data]
        
        ax1.hist(lengths, bins=30, color='skyblue', alpha=0.7, edgecolor='black')
        ax1.set_xlabel('Chunk Length (characters)')
        ax1.set_ylabel('Frequency')
        ax1.set_title('Distribution of Chunk Lengths')
        ax1.axvline(np.mean(lengths), color='red', linestyle='--', 
                   label=f'Mean: {np.mean(lengths):.0f}')
        ax1.legend()
        
        # 2. Size category pie chart
        categories = list(self.current_analysis.chunk_distribution.keys())
        sizes = list(self.current_analysis.chunk_distribution.values())
        
        ax2.pie(sizes, labels=categories, autopct='%1.1f%%', startangle=90)
        ax2.set_title('Chunk Size Categories')
        
        # 3. Length vs Quality scatter
        quality_scores = [
            chunk.get('quality_report', {}).get('overall_score', 0.0) 
            for chunk in self.chunks_data
        ]
        
        ax3.scatter(lengths, quality_scores, alpha=0.6, color='green')
        ax3.set_xlabel('Chunk Length')
        ax3.set_ylabel('Quality Score')
        ax3.set_title('Length vs Quality Correlation')
        
        # Add trend line
        if lengths and quality_scores:
            z = np.polyfit(lengths, quality_scores, 1)
            p = np.poly1d(z)
            ax3.plot(lengths, p(lengths), "r--", alpha=0.8)
        
        # 4. Structure level distribution
        levels = list(self.current_analysis.structure_levels.keys())
        counts = list(self.current_analysis.structure_levels.values())
        
        ax4.bar(levels, counts, color='orange', alpha=0.7)
        ax4.set_xlabel('Structure Level')
        ax4.set_ylabel('Number of Chunks')
        ax4.set_title('Distribution by Structure Level')
        ax4.tick_params(axis='x', rotation=45)
        
        plt.suptitle('Chunk Size and Structure Analysis', fontsize=16, fontweight='bold')
        
        output_path = self.output_dir / save_as
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"Size distribution saved: {output_path}")
        return output_path
    
    def create_gap_analysis(self, save_as: str = "gap_analysis.png") -> Path:
        """Analyser og visualiser semantiske huller"""
        if not self.current_analysis:
            self.analyze_chunks()
        
        self.logger.info("Creating gap analysis...")
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 1. Timeline of chunks
        structure_ids = []
        quality_scores = []
        
        for chunk in self.chunks_data:
            metadata = chunk.get('metadata', {})
            structure_id = metadata.get('structure_id', '0')
            structure_ids.append(structure_id)
            
            quality_report = chunk.get('quality_report', {})
            score = quality_report.get('overall_score', 0.0)
            quality_scores.append(score)
        
        # Sort by structure_id for timeline
        sorted_data = sorted(zip(structure_ids, quality_scores))
        sorted_ids, sorted_scores = zip(*sorted_data) if sorted_data else ([], [])
        
        x_pos = range(len(sorted_ids))
        colors = ['red' if score < 0.5 else 'yellow' if score < 0.8 else 'green' 
                 for score in sorted_scores]
        
        ax1.scatter(x_pos, sorted_scores, c=colors, alpha=0.7)
        ax1.set_xlabel('Chunk Position (by Structure ID)')
        ax1.set_ylabel('Quality Score')
        ax1.set_title('Chunk Quality Timeline')
        ax1.set_ylim(0, 1)
        
        # Highlight gaps
        for gap in self.current_analysis.semantic_gaps:
            if gap['type'] == 'structure_gap':
                idx = gap['chunk_index']
                if idx < len(x_pos):
                    ax1.axvline(x_pos[idx], color='red', linestyle=':', alpha=0.5)
        
        # 2. Gap summary
        gap_types = Counter([gap['type'] for gap in self.current_analysis.semantic_gaps])
        
        if gap_types:
            labels = list(gap_types.keys())
            counts = list(gap_types.values())
            ax2.bar(labels, counts, color='coral')
            ax2.set_title('Types of Detected Gaps')
            ax2.set_ylabel('Count')
        else:
            ax2.text(0.5, 0.5, 'No gaps detected', 
                    ha='center', va='center', transform=ax2.transAxes,
                    fontsize=14, color='green')
            ax2.set_title('Gap Analysis')
        
        output_path = self.output_dir / save_as
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"Gap analysis saved: {output_path}")
        return output_path
    
    def generate_analysis_report(self, save_as: str = "chunk_analysis_report.json") -> Path:
        """Generer detaljeret analyse rapport"""
        if not self.current_analysis:
            self.analyze_chunks()
        
        self.logger.info("Generating analysis report...")
        
        report = {
            "analysis_timestamp": datetime.now().isoformat(),
            "summary": {
                "total_chunks": self.current_analysis.total_chunks,
                "avg_length": round(self.current_analysis.avg_length, 2),
                "min_length": self.current_analysis.min_length,
                "max_length": self.current_analysis.max_length,
                "avg_quality": round(np.mean(self.current_analysis.quality_scores), 3) if self.current_analysis.quality_scores else 0.0
            },
            "structure_analysis": self.current_analysis.structure_levels,
            "size_distribution": self.current_analysis.chunk_distribution,
            "quality_distribution": {
                "high_quality": sum(1 for s in self.current_analysis.quality_scores if s > 0.8),
                "medium_quality": sum(1 for s in self.current_analysis.quality_scores if 0.5 <= s <= 0.8),
                "low_quality": sum(1 for s in self.current_analysis.quality_scores if s < 0.5)
            },
            "detected_issues": {
                "semantic_gaps": len(self.current_analysis.semantic_gaps),
                "gap_details": self.current_analysis.semantic_gaps
            },
            "recommendations": self._generate_recommendations()
        }
        
        output_path = self.output_dir / save_as
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        self.logger.info(f"Analysis report saved: {output_path}")
        return output_path
    
    def _generate_recommendations(self) -> List[str]:
        """Generer anbefalinger baseret på analyse"""
        recommendations = []
        
        if not self.current_analysis.quality_scores:
            recommendations.append("Ingen kvalitetsdata tilgængelig")
            return recommendations
        
        avg_quality = np.mean(self.current_analysis.quality_scores)
        low_quality_count = sum(1 for s in self.current_analysis.quality_scores if s < 0.5)
        
        # Quality recommendations
        if avg_quality < 0.6:
            recommendations.append("Overordnet lav chunk kvalitet - overvej at justere chunking parametre")
        
        if low_quality_count > self.current_analysis.total_chunks * 0.2:
            recommendations.append(f"{low_quality_count} chunks har lav kvalitet - review disse manuelt")
        
        # Size recommendations
        very_small = self.current_analysis.chunk_distribution.get('very_small', 0)
        very_large = self.current_analysis.chunk_distribution.get('very_large', 0)
        
        if very_small > self.current_analysis.total_chunks * 0.3:
            recommendations.append("Mange meget små chunks - overvej at slå dem sammen")
        
        if very_large > self.current_analysis.total_chunks * 0.1:
            recommendations.append("Nogle chunks er meget store - overvej opdeling")
        
        # Gap recommendations
        if len(self.current_analysis.semantic_gaps) > 0:
            recommendations.append(f"Fundet {len(self.current_analysis.semantic_gaps)} mulige strukturelle huller")
        
        if not recommendations:
            recommendations.append("Chunk struktur ser god ud - ingen større problemer fundet")
        
        return recommendations
    
    def create_comprehensive_dashboard(self, save_as: str = "chunk_dashboard.png") -> Path:
        """Opret komplet dashboard med alle visualiseringer"""
        if not self.current_analysis:
            self.analyze_chunks()
        
        self.logger.info("Creating comprehensive dashboard...")
        
        # Create all individual visualizations
        self.create_structure_hierarchy("temp_hierarchy.png")
        self.create_quality_heatmap("temp_heatmap.png")
        self.create_size_distribution("temp_distribution.png")
        self.create_gap_analysis("temp_gaps.png")
        
        # Create dashboard layout
        fig = plt.figure(figsize=(20, 16))
        
        # Summary text
        summary_ax = plt.subplot2grid((4, 4), (0, 0), colspan=2)
        summary_text = f"""
CHUNK ANALYSIS SUMMARY
├─ Total Chunks: {self.current_analysis.total_chunks}
├─ Avg Length: {self.current_analysis.avg_length:.0f} chars
├─ Avg Quality: {np.mean(self.current_analysis.quality_scores):.2f}
├─ Structure Levels: {len(self.current_analysis.structure_levels)}
└─ Semantic Gaps: {len(self.current_analysis.semantic_gaps)}
        """
        
        summary_ax.text(0.1, 0.5, summary_text, fontsize=12, fontfamily='monospace',
                       verticalalignment='center', transform=summary_ax.transAxes)
        summary_ax.set_title("Analysis Summary", fontweight='bold')
        summary_ax.axis('off')
        
        # Recommendations
        rec_ax = plt.subplot2grid((4, 4), (0, 2), colspan=2)
        recommendations = self._generate_recommendations()
        rec_text = "RECOMMENDATIONS:\n" + "\n".join(f"• {rec}" for rec in recommendations[:5])
        
        rec_ax.text(0.1, 0.5, rec_text, fontsize=10, fontfamily='sans-serif',
                   verticalalignment='center', transform=rec_ax.transAxes,
                   wrap=True)
        rec_ax.set_title("Key Recommendations", fontweight='bold')
        rec_ax.axis('off')
        
        plt.suptitle("MCP Chunk Structure Analysis Dashboard", 
                    fontsize=20, fontweight='bold', y=0.95)
        
        output_path = self.output_dir / save_as
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        # Clean up temp files
        for temp_file in ["temp_hierarchy.png", "temp_heatmap.png", 
                         "temp_distribution.png", "temp_gaps.png"]:
            temp_path = self.output_dir / temp_file
            if temp_path.exists():
                temp_path.unlink()
        
        self.logger.info(f"Dashboard saved: {output_path}")
        return output_path
    
    def visualize_all(self, chunk_file: Path) -> Dict[str, Path]:
        """Opret alle visualiseringer for en chunk fil"""
        if not self.load_chunks(chunk_file):
            return {}
        
        self.logger.info("Creating all visualizations...")
        
        results = {}
        
        try:
            results['hierarchy'] = self.create_structure_hierarchy()
            results['quality_heatmap'] = self.create_quality_heatmap()
            results['size_distribution'] = self.create_size_distribution()
            results['gap_analysis'] = self.create_gap_analysis()
            results['dashboard'] = self.create_comprehensive_dashboard()
            results['report'] = self.generate_analysis_report()
            
            self.logger.info(f"All visualizations created in: {self.output_dir}")
            
        except Exception as e:
            self.logger.error(f"Error creating visualizations: {e}")
        
        return results


def main():
    parser = argparse.ArgumentParser(description="Chunk Structure Visualizer")
    parser.add_argument("chunk_file", help="Path to chunk JSON file")
    parser.add_argument("--output", "-o", default="visualizations", 
                       help="Output directory for visualizations")
    parser.add_argument("--type", "-t", 
                       choices=['all', 'hierarchy', 'quality', 'distribution', 'gaps', 'dashboard'],
                       default='all', help="Type of visualization to create")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose logging")
    
    args = parser.parse_args()
    
    # Setup logging
    if args.verbose:
        logging.basicConfig(level=logging.DEBUG)
    else:
        logging.basicConfig(level=logging.INFO)
    
    # Create visualizer
    visualizer = ChunkVisualizer(args.output)
    chunk_file = Path(args.chunk_file)
    
    if not chunk_file.exists():
        print(f"Error: Chunk file {chunk_file} not found")
        return
    
    # Load and analyze chunks
    if not visualizer.load_chunks(chunk_file):
        print("Error: Could not load chunks")
        return
    
    # Create requested visualizations
    if args.type == 'all':
        results = visualizer.visualize_all(chunk_file)
        print("Created visualizations:")
        for viz_type, path in results.items():
            print(f"  {viz_type}: {path}")
    
    elif args.type == 'hierarchy':
        path = visualizer.create_structure_hierarchy()
        print(f"Hierarchy visualization: {path}")
    
    elif args.type == 'quality':
        path = visualizer.create_quality_heatmap()
        print(f"Quality heatmap: {path}")
    
    elif args.type == 'distribution':
        path = visualizer.create_size_distribution()
        print(f"Size distribution: {path}")
    
    elif args.type == 'gaps':
        path = visualizer.create_gap_analysis()
        print(f"Gap analysis: {path}")
    
    elif args.type == 'dashboard':
        path = visualizer.create_comprehensive_dashboard()
        print(f"Dashboard: {path}")


if __name__ == "__main__":
    main() 