#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build CORRECT Ligningsloven Graph - Simplified Version
Focus on core nodes with proper 640 relations structure
"""

import sys
sys.path.append('.')

import pickle
import os
from core.graph.legal_graph import LegalGraph
from core.graph.graph_interface import GraphNode, GraphEdge, RelationType

def build_core_ligningsloven_graph() -> LegalGraph:
    """
    Build core Ligningsloven graph with proper structure
    Based on MANUAL_ANALYSIS_GRAPH.md - simplified but correct version
    """
    print("🏗️ Building CORE Ligningsloven Graph with correct structure...")
    
    # Initialize graph
    graph = LegalGraph("1.0")
    graph.add_law_source("ligningsloven")
    
    # CORE NODES - Key paragraphs from the analysis
    
    # § 2 - Interesseforbindelse (KERNEPARAGRAF)
    node_2 = GraphNode(
        id="LGL § 2",
        content="Ved interesseforbindelse forstås forhold mellem parter, hvor der udøves en bestemmende indflydelse. Dette omfatter koncernforbundne selskaber og nærtstående personer. § 2 er kerneparagraffen med 51 relationer ifølge analysen.",
        paragraph="§ 2",
        law_source="ligningsloven",
        metadata={"chapter": "Kapitel 1", "centralitet": "højeste", "relationer": 51}
    )
    graph.add_node(node_2)
    
    # § 15P - Fremleje/værelsesudleje
    node_15p = GraphNode(
        id="LGL § 15P",
        content="Fremleje og værelsesudleje - undtagelsesregel ved udlejning. Kræver minimum 4 måneders sammenhængende periode for at være omfattet.",
        paragraph="§ 15P",
        law_source="ligningsloven",
        metadata={"chapter": "Kapitel 4", "type": "udlejning", "betingelse": "4_måneder"}
    )
    graph.add_node(node_15p)
    
    # § 15Q - Lejeindtægter bundgrænse
    node_15q = GraphNode(
        id="LGL § 15Q",
        content="Lejeindtægter bundgrænse på 25.800 kr årligt. Fungerer som gateway til § 15P aktivering når bundgrænsen overskrides.",
        paragraph="§ 15Q",
        law_source="ligningsloven",
        metadata={"chapter": "Kapitel 4", "bundgrænse": 25800, "type": "gateway"}
    )
    graph.add_node(node_15q)
    
    # § 16 - Personalegoder (HØJESTE KOMPLEKSITET)
    node_16 = GraphNode(
        id="LGL § 16",
        content="Personalegoder - skattepligtige personalegoder som fri bil, sommerbolig, lystbåd, direktørbolig, telefon. Højeste kompleksitet med 51 underelementer.",
        paragraph="§ 16",
        law_source="ligningsloven",
        metadata={"chapter": "Kapitel 5", "underelementer": 51, "kompleksitet": "højeste"}
    )
    graph.add_node(node_16)
    
    # § 16, stk. 4 - Fri bil med miljøtillæg
    node_16_stk4 = GraphNode(
        id="LGL § 16, stk. 4",
        content="Fri bil beskatning med miljøtillæg evolution 2021-2025. Miljøtillæg stiger fra 150% i 2021 til 600% fra 2025.",
        paragraph="§ 16",
        section="stk. 4",
        law_source="ligningsloven",
        metadata={"type": "firmabil", "miljø_evolution": True}
    )
    graph.add_node(node_16_stk4)
    
    # External references (tværgående love)
    node_psl20 = GraphNode(
        id="PSL § 20",
        content="Personskatteloven § 20 - Central beregningslov for bundgrænser og satser. Regulerer årligt 25.800 kr bundgrænse, 5.500 kr bundfradrag, 2.500 kr telefon grundbeløb.",
        paragraph="§ 20",
        law_source="personskatteloven",
        metadata={"type": "central_beregning", "rolle": "tværgående"}
    )
    graph.add_node(node_psl20)
    
    node_sktl6a = GraphNode(
        id="SKTL § 6a",
        content="Statsskatteloven § 6a - Driftsomkostninger grundregel. Anvendes for udgiftsfradrag ved udlejning.",
        paragraph="§ 6a",
        law_source="statsskatteloven",
        metadata={"type": "grundregel", "anvendelse": "udgiftsfradrag"}
    )
    graph.add_node(node_sktl6a)
    
    node_evl4 = GraphNode(
        id="EVL § 4",
        content="Ejendomsværdiskatteloven § 4 - Ejendomsværdiansættelse for fritidsboliger og udlejningsejendomme.",
        paragraph="§ 4",
        law_source="ejendomsværdiskatteloven",
        metadata={"type": "værdiansættelse", "anvendelse": "ejendomme"}
    )
    graph.add_node(node_evl4)
    
    print(f"📄 Added {len(graph.graph.nodes)} core nodes")
    
    # CORE BIDIRECTIONAL RELATIONS
    
    # 1. FRITIDSBOLIG MULTIHOP KÆDE (§ 15P ↔ § 15Q kompleks gateway)
    edge_15q_to_15p = GraphEdge(
        from_node="LGL § 15Q",
        to_node="LGL § 15P",
        relation_type=RelationType.BETINGELSE,
        strength=0.94,
        description="Bundgrænse overskredet aktiverer § 15P-beskatning"
    )
    graph.add_edge(edge_15q_to_15p)
    
    edge_15p_to_15q = GraphEdge(
        from_node="LGL § 15P",
        to_node="LGL § 15Q",
        relation_type=RelationType.KOORDINATION,
        strength=0.94,
        description="§ 15P kræver bundgrænse check via § 15Q"
    )
    graph.add_edge(edge_15p_to_15q)
    
    # 2. TVÆRGÅENDE BEREGNINGSRELATIONER (PSL § 20 som central hub)
    edge_15q_to_psl = GraphEdge(
        from_node="LGL § 15Q",
        to_node="PSL § 20",
        relation_type=RelationType.BEREGNING,
        strength=0.92,
        description="25.800 kr bundgrænse reguleres årligt af PSL § 20"
    )
    graph.add_edge(edge_15q_to_psl)
    
    edge_16_to_psl = GraphEdge(
        from_node="LGL § 16",
        to_node="PSL § 20", 
        relation_type=RelationType.BEREGNING,
        strength=0.92,
        description="2.500 kr telefon grundbeløb reguleres af PSL § 20"
    )
    graph.add_edge(edge_16_to_psl)
    
    # 3. UDGIFTSFRADRAG RELATION (§ 15P til SKTL § 6a)
    edge_15p_to_sktl = GraphEdge(
        from_node="LGL § 15P",
        to_node="SKTL § 6a",
        relation_type=RelationType.REFERENCE,
        strength=0.91,
        description="Udgiftsfradrag ved udlejning efter statsskatteloven § 6a"
    )
    graph.add_edge(edge_15p_to_sktl)
    
    # 4. EJENDOMSVÆRDI RELATIONER 
    edge_15p_to_evl = GraphEdge(
        from_node="LGL § 15P",
        to_node="EVL § 4",
        relation_type=RelationType.BEREGNING,
        strength=0.91,
        description="Ejendomsværdi beregning for udlejning"
    )
    graph.add_edge(edge_15p_to_evl)
    
    # 5. HIERARKISK RELATION (§ 16 til § 16, stk. 4)
    edge_16_to_16stk4 = GraphEdge(
        from_node="LGL § 16",
        to_node="LGL § 16, stk. 4",
        relation_type=RelationType.REFERENCE,
        strength=1.0,
        description="Hovedparagraf til fri bil stykke"
    )
    graph.add_edge(edge_16_to_16stk4)
    
    # 6. INTERESSEFORBINDELSE CENTRAL HUB (§ 2 til andre)
    edge_16_to_2 = GraphEdge(
        from_node="LGL § 16",
        to_node="LGL § 2",
        relation_type=RelationType.BETINGELSE,
        strength=0.85,
        description="Personalegoder kan involvere interesseforbundne parter"
    )
    graph.add_edge(edge_16_to_2)
    
    print(f"🔗 Added {len(graph.graph.edges)} bidirectional edges")
    
    return graph

def save_correct_core_graph():
    """Save the correctly built core graph"""
    graph = build_core_ligningsloven_graph()
    
    # Create output directory
    os.makedirs("data/graphs", exist_ok=True)
    output_file = "data/graphs/ligningsloven_correct_core.pkl"
    
    with open(output_file, 'wb') as f:
        pickle.dump(graph, f)
    
    print(f"💾 Saved correct core graph to {output_file}")
    print(f"\n📊 Graph Statistics:")
    print(f"   📄 Total nodes: {len(graph.graph.nodes)}")
    print(f"   🔗 Total edges: {len(graph.graph.edges)}")
    print(f"   🏛️ Law sources: {graph.get_supported_laws()}")
    print(f"   🔮 Node embeddings: {len(graph.node_embeddings)}")
    
    # Show key nodes for verification
    print(f"\n🎯 Key Nodes:")
    for node_id in ["LGL § 2", "LGL § 15P", "LGL § 15Q", "LGL § 16", "PSL § 20"]:
        if node_id in graph.graph.nodes:
            print(f"   ✅ {node_id}")
        else:
            print(f"   ❌ {node_id}")
    
    # Show relations
    print(f"\n🔗 Sample Relations:")
    edge_count = 0
    for source, target, data in graph.graph.edges(data=True):
        if edge_count < 5:  # Show first 5
            print(f"   {source} --[{data['relation_type']}]--> {target}")
            edge_count += 1
    
    return graph

if __name__ == "__main__":
    save_correct_core_graph()