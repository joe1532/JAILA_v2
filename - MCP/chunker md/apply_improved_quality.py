#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Anvend forbedret kvalitetssystem på eksisterende chunks
"""

import json
from pathlib import Path
from typing import Dict

def improved_chunk_quality(chunk: Dict) -> Dict:
    """Forbedret kvalitetssystem der tager højde for chunk størrelse"""
    content_length = len(chunk.get("embedding_text", ""))
    tags = chunk.get("tags", [])
    legal_concepts = chunk.get("legal_concepts", [])
    
    # Størrelses-kategorier
    if content_length <= 300:
        size_category = "small"
        tag_threshold = 1
        concept_threshold = 1
        base_score = 0.7  # Højere base for små chunks
    elif content_length <= 1000:
        size_category = "medium"
        tag_threshold = 2
        concept_threshold = 2
        base_score = 0.6
    else:
        size_category = "large"
        tag_threshold = 3
        concept_threshold = 3
        base_score = 0.5
    
    # Adaptive scoring
    tag_score = 0.25 if len(tags) >= tag_threshold else (len(tags) / tag_threshold) * 0.25
    concept_score = 0.2 if len(legal_concepts) >= concept_threshold else (len(legal_concepts) / concept_threshold) * 0.2
    
    # Juridisk densitet bonus
    density_bonus = 0
    if content_length > 0:
        content = chunk.get("embedding_text", "").lower()
        juridical_indicators = ["§", "stk.", "nr.", "bopæl", "skattepligtig", "beskatning", "indkomst", "fradrag"]
        indicator_count = sum(1 for indicator in juridical_indicators if indicator in content)
        juridical_density = min(1.0, indicator_count / 4)  # Max ved 4+ indikatorer
        
        if size_category == "small" and juridical_density > 0.5:
            density_bonus = 0.15 * juridical_density
    
    total_score = base_score + tag_score + concept_score + density_bonus
    
    # Forbedrede anbefalinger
    recommendations = []
    if len(tags) < tag_threshold:
        if size_category == "small":
            recommendations.append(f"Lille chunk: kunne bruge {tag_threshold}-2 tags")
        else:
            recommendations.append(f"{size_category.title()} chunk: tilføj {tag_threshold}+ tags")
    
    # Positiv feedback for gode små chunks
    if size_category == "small" and total_score > 0.85:
        recommendations.append("✅ Vellykket kompakt chunk med høj juridisk værdi")
    elif size_category == "medium" and total_score > 0.85:
        recommendations.append("✅ Godt balanceret chunk med passende detaljegrad")
    
    return {
        "overall_score": min(1.0, total_score),
        "size_category": size_category,
        "juridical_density": density_bonus / 0.15 if density_bonus > 0 else 0,
        "recommendations": recommendations,
        "improvement_notes": f"Evalueret som {size_category} chunk med tilpassede kriterier"
    }

def analyze_existing_chunks():
    """Analyser eksisterende chunks med nyt kvalitetssystem"""
    jsonl_file = Path("output/Kildeskatteloven (2025-04-11 nr. 460)_with_markdown_chunks.jsonl")
    
    if not jsonl_file.exists():
        print(f"❌ Fil ikke fundet: {jsonl_file}")
        return
    
    chunks = []
    with open(jsonl_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                chunks.append(json.loads(line))
    
    print(f"📊 ANALYSE AF {len(chunks)} CHUNKS MED FORBEDRET KVALITETSSYSTEM\n")
    
    quality_stats = {"small": [], "medium": [], "large": []}
    
    for i, chunk in enumerate(chunks[:10]):  # Vis første 10
        old_score = chunk.get("quality_report", {}).get("overall_score", 0)
        new_assessment = improved_chunk_quality(chunk)
        new_score = new_assessment["overall_score"]
        
        content_length = len(chunk.get("embedding_text", ""))
        tags_count = len(chunk.get("tags", []))
        
        print(f"📄 Chunk {i+1} ({content_length} tegn, {tags_count} tags)")
        print(f"   🔴 Gammelt score: {old_score:.3f} ({old_score*100:.1f}%)")
        print(f"   🟢 Nyt score: {new_score:.3f} ({new_score*100:.1f}%)")
        print(f"   📈 Kategori: {new_assessment['size_category']}")
        
        if new_assessment['juridical_density'] > 0:
            print(f"   ⚡ Juridisk densitet: {new_assessment['juridical_density']:.2f}")
        
        improvement = (new_score - old_score) * 100
        print(f"   📊 Ændring: {improvement:+.1f} procentpoint")
        
        for rec in new_assessment['recommendations']:
            print(f"   💡 {rec}")
        
        quality_stats[new_assessment['size_category']].append(new_score)
        print()
    
    # Sammenfatning
    print("📈 SAMMENFATNING:")
    for category, scores in quality_stats.items():
        if scores:
            avg_score = sum(scores) / len(scores)
            print(f"   {category.title()} chunks: {len(scores)} stk, gns. {avg_score:.3f} ({avg_score*100:.1f}%)")

if __name__ == "__main__":
    analyze_existing_chunks() 