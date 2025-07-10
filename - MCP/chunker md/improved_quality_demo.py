#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Demonstration af forbedret størrelses-tilpasset kvalitetssystem
Viser forskellen mellem gammelt og nyt kvalitetssystem
"""

import json
from typing import Dict, List

def old_quality_system(chunk: Dict) -> Dict:
    """Gammelt system - straffer små chunks"""
    tags = chunk.get("tags", [])
    legal_concepts = chunk.get("legal_concepts", [])
    
    # Fast scoring uanset størrelse
    tag_score = 0.2 if len(tags) >= 3 else 0.1  # Kræver 3+ tags
    concept_score = 0.15 if len(legal_concepts) >= 2 else 0.05
    
    total_score = tag_score + concept_score + 0.5  # Base score
    
    recommendations = []
    if len(tags) < 3:
        recommendations.append("For få juridiske tags - tilføj flere relevante faglige begreber")
    if len(legal_concepts) < 2:
        recommendations.append("For få juridiske koncepter")
    
    return {
        "score": min(1.0, total_score),
        "recommendations": recommendations,
        "system": "old"
    }

def new_quality_system(chunk: Dict) -> Dict:
    """Nyt system - tilpasset chunk størrelse"""
    content_length = len(chunk.get("embedding_text", ""))
    tags = chunk.get("tags", [])
    legal_concepts = chunk.get("legal_concepts", [])
    
    # Størrelses-baserede tærskler
    if content_length <= 300:
        size_category = "small"
        tag_threshold = 1
        concept_threshold = 1
        base_score = 0.6  # Højere base for små chunks
    elif content_length <= 1000:
        size_category = "medium"
        tag_threshold = 2
        concept_threshold = 2
        base_score = 0.5
    else:
        size_category = "large"
        tag_threshold = 3
        concept_threshold = 3
        base_score = 0.4
    
    # Adaptive scoring
    tag_score = 0.2 if len(tags) >= tag_threshold else (len(tags) / tag_threshold) * 0.2
    concept_score = 0.15 if len(legal_concepts) >= concept_threshold else (len(legal_concepts) / concept_threshold) * 0.15
    
    # Juridisk densitet bonus for små chunks
    density_bonus = 0
    if size_category == "small":
        content = chunk.get("embedding_text", "").lower()
        juridical_indicators = ["§", "stk.", "nr.", "bopæl", "skattepligtig", "beskatning"]
        indicator_count = sum(1 for indicator in juridical_indicators if indicator in content)
        if indicator_count >= 2:
            density_bonus = 0.1
    
    total_score = base_score + tag_score + concept_score + density_bonus
    
    # Størrelses-tilpassede anbefalinger
    recommendations = []
    if len(tags) < tag_threshold:
        if size_category == "small":
            recommendations.append(f"Lille chunk: tilføj {tag_threshold}-2 relevante tags")
        else:
            recommendations.append(f"{size_category.title()} chunk: tilføj {tag_threshold}-{tag_threshold+2} tags")
    
    if len(legal_concepts) < concept_threshold:
        recommendations.append(f"Tilføj {concept_threshold}+ juridiske koncepter for {size_category} chunk")
    
    # Positiv feedback
    if size_category == "small" and total_score > 0.8:
        recommendations.append("✅ Godt struktureret lille chunk med høj juridisk densitet")
    
    return {
        "score": min(1.0, total_score),
        "recommendations": recommendations,
        "system": "new",
        "size_category": size_category,
        "density_bonus": density_bonus
    }

def demonstrate_improvement():
    """Demonstrer forbedring med eksempel chunks"""
    
    # Test chunks fra din data
    small_chunk = {
        "embedding_text": "2. (3) personer, der uden at have bopæl her i landet opholder sig her i et tidsrum af mindst 6 måneder, heri medregnet kortvarige ophold i udlandet på grund af ferie eller lignende,",
        "tags": ["bopæl"],
        "legal_concepts": ["bopæl"],
        "section": "",
        "law": ""
    }
    
    medium_chunk = {
        "embedding_text": "9) Erhverver indkomst i form af udbetalinger som nævnt i pensionsbeskatningslovens § 20, stk. 1 og 2, indkomstskattepligtige udbetalinger omfattet af pensionsbeskatningslovens § 46, stk. 1, indkomst i form af kontante udbetalinger af efterlønsbidrag som nævnt i pensionsbeskatningslovens § 49 A, stk. 3 og 5, samt indkomst i form af kontante tilbagebetalinger af fleksydelsesbidrag som nævnt i pensionsbeskatningslovens § 49 B, stk. 3 og 5.",
        "tags": ["indkomstskat", "skattelov"],
        "legal_concepts": ["indkomst"],
        "section": "§ 20",
        "law": ""
    }
    
    large_chunk = {
        "embedding_text": "A" * 2000 + " omfatter mange juridiske koncepter og detaljerede regler med § og stk. referencer samt bopæl og skattepligtig information",
        "tags": ["indkomstskat", "fradrag", "bopæl", "hjemsted", "skattepligt", "dobbeltbeskatning", "ansættelse"],
        "legal_concepts": ["skattepligt", "skattepligtig", "fradrag", "beskatning", "indkomst", "bopæl"],
        "section": "§ 6",
        "law": "Kildeskatteloven"
    }
    
    test_chunks = [
        ("Lille chunk (177 tegn)", small_chunk),
        ("Mellem chunk (415 tegn)", medium_chunk), 
        ("Stor chunk (2000+ tegn)", large_chunk)
    ]
    
    print("🔍 SAMMENLIGNING AF KVALITETSSYSTEMER\n")
    
    for name, chunk in test_chunks:
        print(f"📄 {name}")
        print(f"   Længde: {len(chunk['embedding_text'])} tegn")
        print(f"   Tags: {len(chunk['tags'])} - {chunk['tags']}")
        print(f"   Koncepter: {len(chunk['legal_concepts'])} - {chunk['legal_concepts']}")
        
        old_result = old_quality_system(chunk)
        new_result = new_quality_system(chunk)
        
        print(f"\n   🔴 GAMMELT SYSTEM:")
        print(f"      Score: {old_result['score']:.3f} ({old_result['score']*100:.1f}%)")
        for rec in old_result['recommendations']:
            print(f"      - {rec}")
        
        print(f"\n   🟢 NYT SYSTEM:")
        print(f"      Score: {new_result['score']:.3f} ({new_result['score']*100:.1f}%)")
        print(f"      Kategori: {new_result['size_category']}")
        if new_result['density_bonus'] > 0:
            print(f"      Densitets bonus: +{new_result['density_bonus']:.1f}")
        for rec in new_result['recommendations']:
            print(f"      - {rec}")
        
        improvement = (new_result['score'] - old_result['score']) * 100
        print(f"\n   📈 FORBEDRING: {improvement:+.1f} procentpoint")
        print("   " + "="*50)

if __name__ == "__main__":
    demonstrate_improvement() 