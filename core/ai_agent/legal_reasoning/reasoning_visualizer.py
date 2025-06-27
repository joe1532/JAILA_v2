"""
Reasoning Visualizer for JAILA AI-Agent
Provides visual representations of legal reasoning chains and evidence flows
"""

from dataclasses import dataclass
from typing import List, Dict, Optional, Any, Tuple
from enum import Enum
import logging
import json
from datetime import datetime

logger = logging.getLogger(__name__)

class VisualizationFormat(Enum):
    """Supported visualization formats"""
    HTML = "HTML"
    MARKDOWN = "MARKDOWN"
    JSON = "JSON"
    MERMAID = "MERMAID"
    PLAIN_TEXT = "PLAIN_TEXT"

class NodeType(Enum):
    """Types of nodes in reasoning visualization"""
    FACT = "FACT"
    RULE = "RULE"
    CONDITION = "CONDITION"
    CONCLUSION = "CONCLUSION"
    EVIDENCE = "EVIDENCE"
    GAP = "GAP"

@dataclass
class VisualizationNode:
    """Represents a node in the reasoning visualization"""
    node_id: str
    node_type: NodeType
    label: str
    content: str
    confidence: float
    metadata: Dict[str, Any]
    
class ReasoningVisualizer:
    """Creates visual representations of legal reasoning"""
    
    def __init__(self):
        self.node_counter = 0
        
        # Color schemes for different formats
        self.color_schemes = {
            'html': {
                NodeType.FACT: '#4CAF50',      # Green
                NodeType.RULE: '#2196F3',      # Blue
                NodeType.CONDITION: '#FF9800', # Orange
                NodeType.CONCLUSION: '#9C27B0', # Purple
                NodeType.EVIDENCE: '#607D8B',   # Blue Grey
                NodeType.GAP: '#F44336'        # Red
            },
            'mermaid': {
                NodeType.FACT: 'fill:#4CAF50',
                NodeType.RULE: 'fill:#2196F3',
                NodeType.CONDITION: 'fill:#FF9800',
                NodeType.CONCLUSION: 'fill:#9C27B0',
                NodeType.EVIDENCE: 'fill:#607D8B',
                NodeType.GAP: 'fill:#F44336'
            }
        }
    
    def visualize_subsumption_analysis(self, subsumption_match: Any, 
                                     format_type: VisualizationFormat = VisualizationFormat.HTML) -> str:
        """Create visualization of subsumption analysis"""
        
        # Build visualization nodes
        nodes = []
        edges = []
        
        # Add rule node
        rule_source = getattr(subsumption_match, 'rule_source', 
                             getattr(subsumption_match.rule, 'law_source', 'Unknown Rule'))
        rule_text = getattr(subsumption_match, 'rule_text', 
                           getattr(subsumption_match.rule, 'rule_text', 'Unknown Rule Text'))
        
        rule_node = self._create_node(
            NodeType.RULE,
            f"Regel: {rule_source}",
            rule_text,
            subsumption_match.overall_confidence
        )
        nodes.append(rule_node)
        
        # Add condition nodes and fact connections
        for match in subsumption_match.condition_matches:
            # Condition node - use match_confidence instead of confidence
            # Handle both object and string condition types
            condition_text = getattr(match.condition, 'condition_text', str(match.condition))
            condition_node = self._create_node(
                NodeType.CONDITION,
                f"Betingelse: {condition_text}",
                condition_text,
                match.match_confidence
            )
            nodes.append(condition_node)
            
            # Connect rule to condition
            edges.append((rule_node.node_id, condition_node.node_id, "kræver"))
            
            # Fact node - get fact content from matching_facts
            fact_content = match.matching_facts[0].content if match.matching_facts else "Ingen matchende fakta"
            fact_node = self._create_node(
                NodeType.FACT,
                f"Fakta: {fact_content[:50]}...",
                fact_content,
                match.match_confidence
            )
            nodes.append(fact_node)
            
            # Connect fact to condition
            match_strength = getattr(match, 'match_strength', None)
            strength_text = match_strength.value if match_strength else f"confidence {match.match_confidence:.2f}"
            edges.append((fact_node.node_id, condition_node.node_id, 
                         f"opfylder ({strength_text})"))
        
        # Add missing condition nodes
        for missing in subsumption_match.missing_conditions:
            # Handle both object and string condition types
            missing_text = getattr(missing, 'condition_text', str(missing))
            gap_node = self._create_node(
                NodeType.GAP,
                f"Mangler: {missing_text}",
                missing_text,
                0.0
            )
            nodes.append(gap_node)
            edges.append((rule_node.node_id, gap_node.node_id, "mangler"))
        
        # Add conclusion node
        applicability = getattr(subsumption_match, 'applicability', None)
        applicability_text = applicability.value if applicability else "Analysis Complete"
        reasoning_chain = getattr(subsumption_match, 'reasoning_chain', subsumption_match.explicit_conclusion)
        
        conclusion_node = self._create_node(
            NodeType.CONCLUSION,
            f"Konklusion: {applicability_text}",
            reasoning_chain,
            subsumption_match.overall_confidence
        )
        nodes.append(conclusion_node)
        edges.append((rule_node.node_id, conclusion_node.node_id, "fører til"))
        
        # Generate visualization based on format
        if format_type == VisualizationFormat.HTML:
            return self._generate_html_visualization(nodes, edges, "Subsumptionsanalyse")
        elif format_type == VisualizationFormat.MERMAID:
            return self._generate_mermaid_diagram(nodes, edges, "Subsumptionsanalyse")
        elif format_type == VisualizationFormat.MARKDOWN:
            return self._generate_markdown_visualization(nodes, edges, "Subsumptionsanalyse")
        elif format_type == VisualizationFormat.JSON:
            return self._generate_json_visualization(nodes, edges, "Subsumptionsanalyse")
        else:
            return self._generate_plain_text_visualization(nodes, edges, "Subsumptionsanalyse")
    
    def visualize_evidence_chain(self, evidence_chain: Any, 
                               format_type: VisualizationFormat = VisualizationFormat.HTML) -> str:
        """Create visualization of evidence chain"""
        
        nodes = []
        edges = []
        
        # Add evidence nodes
        for evidence in evidence_chain.evidence_items:
            evidence_node = self._create_node(
                NodeType.EVIDENCE,
                f"Evidens: {evidence.evidence_type.value}",
                evidence.content,
                evidence.confidence,
                {"source": evidence.source_document, "strength": evidence.strength.value}
            )
            nodes.append(evidence_node)
        
        # Add evidence links as edges
        for link in evidence_chain.evidence_links:
            from_node = next((n for n in nodes if n.node_id == link.from_evidence_id), None)
            to_node = next((n for n in nodes if n.node_id == link.to_evidence_id), None)
            
            if from_node and to_node:
                edges.append((from_node.node_id, to_node.node_id, link.relationship_type))
        
        # Add reasoning steps as conclusion nodes
        for step in evidence_chain.reasoning_steps:
            step_node = self._create_node(
                NodeType.CONCLUSION,
                f"Ræsonnering: {step.step_type}",
                step.reasoning,
                step.confidence
            )
            nodes.append(step_node)
            
            # Connect input evidence to reasoning step
            for input_id in step.input_evidence:
                edges.append((input_id, step_node.node_id, "input til"))
        
        # Generate visualization
        if format_type == VisualizationFormat.HTML:
            return self._generate_html_visualization(nodes, edges, "Evidenskæde")
        elif format_type == VisualizationFormat.MERMAID:
            return self._generate_mermaid_diagram(nodes, edges, "Evidenskæde")
        elif format_type == VisualizationFormat.MARKDOWN:
            return self._generate_markdown_visualization(nodes, edges, "Evidenskæde")
        elif format_type == VisualizationFormat.JSON:
            return self._generate_json_visualization(nodes, edges, "Evidenskæde")
        else:
            return self._generate_plain_text_visualization(nodes, edges, "Evidenskæde")
    
    def visualize_fact_gaps(self, gap_analysis: Any, 
                          format_type: VisualizationFormat = VisualizationFormat.HTML) -> str:
        """Create visualization of fact gaps"""
        
        nodes = []
        edges = []
        
        # Add missing fact nodes
        for missing_fact in gap_analysis.missing_facts:
            gap_node = self._create_node(
                NodeType.GAP,
                f"Mangler: {missing_fact.description}",
                missing_fact.question_text,
                0.0,
                {
                    "importance": missing_fact.importance.value,
                    "category": missing_fact.category.value,
                    "impact": missing_fact.confidence_impact
                }
            )
            nodes.append(gap_node)
        
        # Group by category for better visualization
        categories = {}
        for node in nodes:
            category = node.metadata.get("category", "UNKNOWN")
            if category not in categories:
                categories[category] = []
            categories[category].append(node)
        
        # Generate visualization
        if format_type == VisualizationFormat.HTML:
            return self._generate_gap_html_visualization(categories, "Faktamangler")
        elif format_type == VisualizationFormat.MERMAID:
            return self._generate_gap_mermaid_diagram(categories, "Faktamangler")
        elif format_type == VisualizationFormat.MARKDOWN:
            return self._generate_gap_markdown_visualization(categories, "Faktamangler")
        elif format_type == VisualizationFormat.JSON:
            return self._generate_json_visualization(nodes, edges, "Faktamangler")
        else:
            return self._generate_gap_plain_text_visualization(categories, "Faktamangler")
    
    def _create_node(self, node_type: NodeType, label: str, content: str, 
                    confidence: float, metadata: Dict[str, Any] = None) -> VisualizationNode:
        """Create a visualization node"""
        self.node_counter += 1
        node_id = f"node_{self.node_counter}"
        
        return VisualizationNode(
            node_id=node_id,
            node_type=node_type,
            label=label,
            content=content,
            confidence=confidence,
            metadata=metadata or {}
        )
    
    def _generate_html_visualization(self, nodes: List[VisualizationNode], 
                                   edges: List[Tuple[str, str, str]], title: str) -> str:
        """Generate HTML visualization with interactive elements"""
        
        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>{title}</title>
            <style>
                .reasoning-container {{
                    font-family: Arial, sans-serif;
                    max-width: 1200px;
                    margin: 0 auto;
                    padding: 20px;
                }}
                .node {{
                    border: 2px solid #ddd;
                    border-radius: 8px;
                    padding: 15px;
                    margin: 10px;
                    display: inline-block;
                    min-width: 200px;
                    max-width: 300px;
                    box-shadow: 0 2px 4px rgba(0,0,0,0.1);
                }}
                .node-label {{
                    font-weight: bold;
                    margin-bottom: 8px;
                }}
                .node-content {{
                    font-size: 0.9em;
                    color: #666;
                    margin-bottom: 8px;
                }}
                .confidence-bar {{
                    width: 100%;
                    height: 8px;
                    background-color: #eee;
                    border-radius: 4px;
                    overflow: hidden;
                }}
                .confidence-fill {{
                    height: 100%;
                    background-color: #4CAF50;
                    transition: width 0.3s ease;
                }}
                .edge {{
                    margin: 5px 0;
                    padding: 5px;
                    background-color: #f5f5f5;
                    border-left: 3px solid #2196F3;
                }}
            </style>
        </head>
        <body>
            <div class="reasoning-container">
                <h1>{title}</h1>
                <div class="nodes-section">
                    <h2>Elementer</h2>
        """
        
        # Add nodes
        for node in nodes:
            color = self.color_schemes['html'].get(node.node_type, '#888')
            confidence_percent = int(node.confidence * 100)
            
            html += f"""
                    <div class="node" style="border-color: {color};">
                        <div class="node-label" style="color: {color};">{node.label}</div>
                        <div class="node-content">{node.content[:100]}{'...' if len(node.content) > 100 else ''}</div>
                        <div class="confidence-bar">
                            <div class="confidence-fill" style="width: {confidence_percent}%; background-color: {color};"></div>
                        </div>
                        <small>Tillid: {confidence_percent}%</small>
                    </div>
            """
        
        # Add edges
        html += """
                </div>
                <div class="edges-section">
                    <h2>Forbindelser</h2>
        """
        
        for from_id, to_id, label in edges:
            from_node = next((n for n in nodes if n.node_id == from_id), None)
            to_node = next((n for n in nodes if n.node_id == to_id), None)
            
            if from_node and to_node:
                html += f"""
                    <div class="edge">
                        <strong>{from_node.label}</strong> → <em>{label}</em> → <strong>{to_node.label}</strong>
                    </div>
                """
        
        html += """
                </div>
            </div>
        </body>
        </html>
        """
        
        return html
    
    def _generate_mermaid_diagram(self, nodes: List[VisualizationNode], 
                                edges: List[Tuple[str, str, str]], title: str) -> str:
        """Generate Mermaid diagram"""
        
        mermaid = f"graph TD\n"
        mermaid += f"    title[{title}]\n\n"
        
        # Add nodes
        for node in nodes:
            node_shape = self._get_mermaid_shape(node.node_type)
            safe_label = node.label.replace('[', '(').replace(']', ')').replace('"', "'")
            mermaid += f"    {node.node_id}{node_shape[0]}{safe_label}{node_shape[1]}\n"
        
        mermaid += "\n"
        
        # Add edges
        for from_id, to_id, label in edges:
            safe_label = label.replace('[', '(').replace(']', ')').replace('"', "'")
            mermaid += f"    {from_id} -->|{safe_label}| {to_id}\n"
        
        mermaid += "\n"
        
        # Add styling
        for node in nodes:
            color = self.color_schemes['mermaid'].get(node.node_type, 'fill:#888')
            mermaid += f"    classDef {node.node_id}Class {color}\n"
            mermaid += f"    class {node.node_id} {node.node_id}Class\n"
        
        return mermaid
    
    def _get_mermaid_shape(self, node_type: NodeType) -> Tuple[str, str]:
        """Get Mermaid shape for node type"""
        shapes = {
            NodeType.FACT: ("[", "]"),          # Rectangle
            NodeType.RULE: ("((", "))"),        # Circle
            NodeType.CONDITION: ("{", "}"),     # Rhombus
            NodeType.CONCLUSION: ("([", "])"),  # Stadium
            NodeType.EVIDENCE: ("[", "]"),      # Rectangle
            NodeType.GAP: ("[[", "]]")         # Subroutine
        }
        return shapes.get(node_type, ("[", "]"))
    
    def _generate_markdown_visualization(self, nodes: List[VisualizationNode], 
                                       edges: List[Tuple[str, str, str]], title: str) -> str:
        """Generate Markdown visualization"""
        
        md = f"# {title}\n\n"
        
        # Group nodes by type
        nodes_by_type = {}
        for node in nodes:
            if node.node_type not in nodes_by_type:
                nodes_by_type[node.node_type] = []
            nodes_by_type[node.node_type].append(node)
        
        # Add nodes by type
        for node_type, type_nodes in nodes_by_type.items():
            md += f"## {node_type.value}\n\n"
            for node in type_nodes:
                confidence_bar = "🟩" * int(node.confidence * 10) + "⬜" * (10 - int(node.confidence * 10))
                md += f"### {node.label}\n"
                md += f"**Tillid:** {confidence_bar} ({node.confidence:.1%})\n\n"
                md += f"{node.content}\n\n"
        
        # Add relationships
        if edges:
            md += "## Forbindelser\n\n"
            for from_id, to_id, label in edges:
                from_node = next((n for n in nodes if n.node_id == from_id), None)
                to_node = next((n for n in nodes if n.node_id == to_id), None)
                
                if from_node and to_node:
                    md += f"- **{from_node.label}** → *{label}* → **{to_node.label}**\n"
            md += "\n"
        
        return md
    
    def _generate_json_visualization(self, nodes: List[VisualizationNode], 
                                   edges: List[Tuple[str, str, str]], title: str) -> str:
        """Generate JSON visualization data"""
        
        data = {
            "title": title,
            "timestamp": datetime.now().isoformat(),
            "nodes": [],
            "edges": []
        }
        
        # Add nodes
        for node in nodes:
            data["nodes"].append({
                "id": node.node_id,
                "type": node.node_type.value,
                "label": node.label,
                "content": node.content,
                "confidence": node.confidence,
                "metadata": node.metadata
            })
        
        # Add edges
        for from_id, to_id, label in edges:
            data["edges"].append({
                "from": from_id,
                "to": to_id,
                "label": label
            })
        
        return json.dumps(data, indent=2, ensure_ascii=False)
    
    def _generate_plain_text_visualization(self, nodes: List[VisualizationNode], 
                                         edges: List[Tuple[str, str, str]], title: str) -> str:
        """Generate plain text visualization"""
        
        text = f"{title}\n{'=' * len(title)}\n\n"
        
        # Group nodes by type
        nodes_by_type = {}
        for node in nodes:
            if node.node_type not in nodes_by_type:
                nodes_by_type[node.node_type] = []
            nodes_by_type[node.node_type].append(node)
        
        # Add nodes by type
        for node_type, type_nodes in nodes_by_type.items():
            text += f"{node_type.value}\n{'-' * len(node_type.value)}\n"
            for i, node in enumerate(type_nodes, 1):
                text += f"{i}. {node.label} (tillid: {node.confidence:.1%})\n"
                text += f"   {node.content[:100]}{'...' if len(node.content) > 100 else ''}\n\n"
        
        # Add relationships
        if edges:
            text += "FORBINDELSER\n-----------\n"
            for from_id, to_id, label in edges:
                from_node = next((n for n in nodes if n.node_id == from_id), None)
                to_node = next((n for n in nodes if n.node_id == to_id), None)
                
                if from_node and to_node:
                    text += f"• {from_node.label} → [{label}] → {to_node.label}\n"
            text += "\n"
        
        return text
    
    def _generate_gap_html_visualization(self, categories: Dict[str, List[VisualizationNode]], title: str) -> str:
        """Generate HTML visualization for fact gaps"""
        
        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>{title}</title>
            <style>
                .gap-container {{
                    font-family: Arial, sans-serif;
                    max-width: 1000px;
                    margin: 0 auto;
                    padding: 20px;
                }}
                .category {{
                    margin: 20px 0;
                    border: 1px solid #ddd;
                    border-radius: 8px;
                    overflow: hidden;
                }}
                .category-header {{
                    background-color: #f5f5f5;
                    padding: 15px;
                    font-weight: bold;
                    border-bottom: 1px solid #ddd;
                }}
                .gap-item {{
                    padding: 15px;
                    border-bottom: 1px solid #eee;
                }}
                .gap-item:last-child {{
                    border-bottom: none;
                }}
                .importance-critical {{ border-left: 4px solid #F44336; }}
                .importance-high {{ border-left: 4px solid #FF9800; }}
                .importance-medium {{ border-left: 4px solid #FFC107; }}
                .importance-low {{ border-left: 4px solid #4CAF50; }}
            </style>
        </head>
        <body>
            <div class="gap-container">
                <h1>{title}</h1>
        """
        
        for category, nodes in categories.items():
            html += f"""
                <div class="category">
                    <div class="category-header">{category} ({len(nodes)} mangler)</div>
            """
            
            for node in nodes:
                importance = node.metadata.get("importance", "LOW").lower()
                html += f"""
                    <div class="gap-item importance-{importance}">
                        <strong>{node.label}</strong><br>
                        <em>{node.content}</em><br>
                        <small>Vigtighed: {node.metadata.get("importance", "UNKNOWN")}</small>
                    </div>
                """
            
            html += "</div>"
        
        html += """
            </div>
        </body>
        </html>
        """
        
        return html
    
    def _generate_gap_mermaid_diagram(self, categories: Dict[str, List[VisualizationNode]], title: str) -> str:
        """Generate Mermaid diagram for fact gaps"""
        
        mermaid = f"graph TD\n"
        mermaid += f"    title[{title}]\n\n"
        
        for category, nodes in categories.items():
            category_id = category.replace(" ", "_").lower()
            mermaid += f"    {category_id}[{category}]\n"
            
            for node in nodes:
                importance = node.metadata.get("importance", "LOW")
                safe_label = node.label.replace('[', '(').replace(']', ')').replace('"', "'")
                mermaid += f"    {node.node_id}[[{safe_label}]]\n"
                mermaid += f"    {category_id} --> {node.node_id}\n"
        
        return mermaid
    
    def _generate_gap_markdown_visualization(self, categories: Dict[str, List[VisualizationNode]], title: str) -> str:
        """Generate Markdown visualization for fact gaps"""
        
        md = f"# {title}\n\n"
        
        for category, nodes in categories.items():
            md += f"## {category} ({len(nodes)} mangler)\n\n"
            
            for node in nodes:
                importance = node.metadata.get("importance", "UNKNOWN")
                importance_emoji = {
                    "CRITICAL": "🚨",
                    "HIGH": "⚠️",
                    "MEDIUM": "📋",
                    "LOW": "📝"
                }.get(importance, "❓")
                
                md += f"### {importance_emoji} {node.label}\n"
                md += f"**Vigtighed:** {importance}\n\n"
                md += f"{node.content}\n\n"
        
        return md
    
    def _generate_gap_plain_text_visualization(self, categories: Dict[str, List[VisualizationNode]], title: str) -> str:
        """Generate plain text visualization for fact gaps"""
        
        text = f"{title}\n{'=' * len(title)}\n\n"
        
        for category, nodes in categories.items():
            text += f"{category} ({len(nodes)} mangler)\n{'-' * (len(category) + 20)}\n"
            
            for i, node in enumerate(nodes, 1):
                importance = node.metadata.get("importance", "UNKNOWN")
                text += f"{i}. [{importance}] {node.label}\n"
                text += f"   {node.content}\n\n"
        
        return text

# Utility functions
def create_reasoning_visualizer() -> ReasoningVisualizer:
    """Factory function to create reasoning visualizer"""
    return ReasoningVisualizer()

def visualize_complete_analysis(subsumption_match: Any, evidence_chain: Any, 
                              gap_analysis: Any, format_type: VisualizationFormat = VisualizationFormat.HTML) -> Dict[str, str]:
    """Create complete visualization package"""
    visualizer = create_reasoning_visualizer()
    
    return {
        "subsumption": visualizer.visualize_subsumption_analysis(subsumption_match, format_type),
        "evidence_chain": visualizer.visualize_evidence_chain(evidence_chain, format_type),
        "fact_gaps": visualizer.visualize_fact_gaps(gap_analysis, format_type)
    } 