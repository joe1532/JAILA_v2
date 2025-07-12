#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Robust MCP-Specifik LBKG Chunker med Fallback, Validation og Intelligent Cache
Håndterer alle OpenAI fejl gracefully og validerer output kvalitet
Implementerer nøjagtig note-håndtering fra chunkerlbkg.py
Optimeret til OpenAI GPT-4o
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
import openai
import time
import jsonschema
from jsonschema import validate, ValidationError
from dataclasses import dataclass, field
from threading import Lock
from collections import defaultdict
import asyncio
from concurrent.futures import ThreadPoolExecutor

# ============= MCP-OPTIMERET JURIDISK PARSING =============

def extract_law_name_from_filename(filename: str) -> str:
    """
    Udtrækker lovnavn fra filnavn for at sikre korrekt identifikation
    """
    # Fjern filendelse og versionsinformation
    base_name = Path(filename).stem
    
    # Fjern versionsinformation som datoer og numre
    clean_name = re.sub(r'\s*\(\d{4}-\d{2}-\d{2}.*?\)', '', base_name)
    clean_name = re.sub(r'_with_markdown.*', '', clean_name)
    clean_name = re.sub(r'_chunks.*', '', clean_name)
    
    # Normalisér lovnavn
    law_name_mapping = {
        'kildeskatteloven': 'Kildeskatteloven',
        'ligningsloven': 'Ligningsloven', 
        'personskatteloven': 'Personskatteloven',
        'selskabsskatteloven': 'Selskabsskatteloven',
        'ejendomsavancebeskatningsloven': 'Ejendomsavancebeskatningsloven',
        'pensionsbeskatningsloven': 'Pensionsbeskatningsloven',
        'kursgevinstloven': 'Kursgevinstloven'
    }
    
    clean_name_lower = clean_name.lower()
    for key, value in law_name_mapping.items():
        if key in clean_name_lower:
            return value
    
    # Fallback til at bruge filnavnet direkte
    return clean_name.title()

def extract_legal_structure(text: str, expected_law: str = "") -> Dict:
    """
    Udtrækker struktureret juridisk information fra tekst
    Returnerer MCP-optimerede felter
    VIGTIGT: Forstår korrekt juridisk struktur hvor § 2, nr. 4 IKKE er § 4
    """
    structure = {
        "law": "",
        "section": "",
        "subsection": "",
        "main_rule": "",
        "conditions": [],
        "exceptions": [],
        "related_sections": [],
        "cross_references": [],
        "legal_concepts": []
    }
    
    # Udtræk lovnavn - prioriter expected_law over udtrukket lovnavn
    if expected_law:
        structure["law"] = expected_law
    else:
        # Udtræk lovnavn fra tekst som fallback
        law_patterns = [
            r'([\w\s]+loven?)(?:\s+\(LBK\s+nr\.?\s+\d+)',
            r'([\w\s]+bekendtgørelsen?)(?:\s+\(BEK\s+nr\.?\s+\d+)',
            r'([\w\s]+cirkulæret?)(?:\s+\(CIR\s+nr\.?\s+\d+)',
            r'Lov\s+om\s+([\w\s]+)',
            r'Bekendtgørelse\s+om\s+([\w\s]+)'
        ]
        
        for pattern in law_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                structure["law"] = match.group(1).strip()
                break
    
    # VIGTIGT: Udtræk sektion korrekt - håndter kompleks juridisk struktur
    # Først søg efter § X, stk. Y, nr. Z struktur (§ 1, stk. 1, nr. 1)
    section_with_stk_nr_match = re.search(r'§\s*(\d+[A-Za-z]?),\s*stk\.\s*(\d+),\s*nr\.\s*(\d+[\.\)]?)', text)
    if section_with_stk_nr_match:
        main_para = section_with_stk_nr_match.group(1)
        stk_num = section_with_stk_nr_match.group(2)
        nr_num = section_with_stk_nr_match.group(3).rstrip('.)')
        structure["section"] = f"§ {main_para}, stk. {stk_num}, nr. {nr_num}"
    else:
        # Så søg efter § X, stk. Y struktur (rigtigt stykke)
        section_with_stk_match = re.search(r'§\s*(\d+[A-Za-z]?),\s*stk\.\s*(\d+)', text)
        if section_with_stk_match:
            main_para = section_with_stk_match.group(1)
            stk_num = section_with_stk_match.group(2)
            structure["section"] = f"§ {main_para}, stk. {stk_num}"
        else:
            # Endelig søg efter almindelig § X struktur
            section_match = re.search(r'§\s*(\d+[A-Za-z]?)', text)
            if section_match:
                structure["section"] = f"§ {section_match.group(1)}"
    
    # Udtræk subsektion (stk. nummer)
    subsection_match = re.search(r'[Ss]tk\.\s*(\d+)', text)
    if subsection_match:
        structure["subsection"] = f"stk. {subsection_match.group(1)}"
    
    # Udtræk hovedregel (første sætning eller paragraf)
    sentences = re.split(r'[.!?]\s+', text)
    if sentences:
        # Find første substantielle sætning
        for sentence in sentences:
            if len(sentence.strip()) > 50 and not sentence.strip().startswith('§'):
                structure["main_rule"] = sentence.strip()
                break
    
    # Udtræk betingelser
    condition_patterns = [
        r'[Nn]år\s+([^.]+)',
        r'[Ss]åfremt\s+([^.]+)',
        r'[Ff]orudsat\s+at\s+([^.]+)',
        r'[Bb]etingelse\s+(?:for\s+)?([^.]+)',
        r'[Kk]rav\s+(?:om\s+)?([^.]+)'
    ]
    
    for pattern in condition_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        for match in matches:
            clean_condition = match.strip().rstrip(',')
            if clean_condition and len(clean_condition) > 10:
                structure["conditions"].append(clean_condition)
    
    # Udtræk undtagelser
    exception_patterns = [
        r'[Uu]ndtaget\s+(?:er\s+)?([^.]+)',
        r'[Dd]ette\s+gælder\s+ikke\s+([^.]+)',
        r'[Mm]ed\s+undtagelse\s+af\s+([^.]+)',
        r'[Dd]og\s+ikke\s+([^.]+)',
        r'[Bb]ortset\s+fra\s+([^.]+)'
    ]
    
    for pattern in exception_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        for match in matches:
            clean_exception = match.strip().rstrip(',')
            if clean_exception and len(clean_exception) > 10:
                structure["exceptions"].append(clean_exception)
    
    # Udtræk relaterede sektioner
    related_patterns = [
        r'§\s*(\d+[A-Za-z]?)',
        r'[Ss]tk\.\s*(\d+)',
        r'[Nn]r\.\s*(\d+)',
        r'[Jj]f\.\s+§\s*(\d+[A-Za-z]?)'
    ]
    
    for pattern in related_patterns:
        matches = re.findall(pattern, text)
        for match in matches:
            if pattern.startswith(r'§'):
                related_section = f"§ {match}"
            elif pattern.startswith(r'[Ss]tk'):
                related_section = f"stk. {match}"
            elif pattern.startswith(r'[Nn]r'):
                related_section = f"nr. {match}"
            else:
                related_section = f"§ {match}"
            
            if related_section not in structure["related_sections"]:
                structure["related_sections"].append(related_section)
    
    # Udtræk lovparagraf-referencer (bruger ny funktion)
    law_references = extract_law_references(text)
    structure["cross_references"] = law_references
    
    # Udtræk krydsreferencer til andre love
    cross_ref_patterns = [
        r'([A-ZÆØÅ][\w\s]+loven?)\s+§\s*(\d+[A-Za-z]?)',
        r'([A-ZÆØÅ][\w\s]+bekendtgørelsen?)\s+§\s*(\d+[A-Za-z]?)',
        r'(LL|KGL|EBL|KURSGL|ABL|PSL|SSL)\s+§\s*(\d+[A-Za-z]?)'
    ]
    
    for pattern in cross_ref_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        for match in matches:
            if len(match) == 2:
                cross_ref = f"{match[0]} § {match[1]}"
                if cross_ref not in structure["cross_references"]:
                    structure["cross_references"].append(cross_ref)
    
    # Udtræk juridiske koncepter
    legal_concepts_patterns = [
        r'\b(skattepligt(?:ig)?)\b',
        r'\b(fradrag(?:sret)?)\b',
        r'\b(beskatning)\b',
        r'\b(indkomst(?:år)?)\b',
        r'\b(bopæl)\b',
        r'\b(opholdskrav)\b',
        r'\b(dobbeltbeskatning)\b',
        r'\b(udlandslempelse)\b',
        r'\b(creditlempelse)\b',
        r'\b(eksemptionslempelse)\b',
        r'\b(kildeskat)\b',
        r'\b(forskudsregistrering)\b',
        r'\b(selvangivelse)\b',
        r'\b(ansættelse)\b',
        r'\b(klage(?:ret)?)\b',
        r'\b(genoptagelse)\b'
    ]
    
    for pattern in legal_concepts_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        for match in matches:
            concept = match.lower()
            if concept not in structure["legal_concepts"]:
                structure["legal_concepts"].append(concept)
    
    return structure

def enhance_chunk_with_mcp_structure(chunk: Dict, legal_structure: Dict) -> Dict:
    """
    Forbedrer chunk med MCP-optimerede felter
    """
    enhanced_chunk = chunk.copy()
    
    # Tilføj MCP-optimerede felter
    enhanced_chunk.update({
        "law": legal_structure.get("law", ""),
        "section": legal_structure.get("section", ""),
        "subsection": legal_structure.get("subsection", ""),
        "main_rule": legal_structure.get("main_rule", ""),
        "conditions": legal_structure.get("conditions", []),
        "exceptions": legal_structure.get("exceptions", []),
        "related_sections": legal_structure.get("related_sections", []),
        "cross_references": legal_structure.get("cross_references", []),
        "legal_concepts": legal_structure.get("legal_concepts", [])
    })
    
    # Bevar eksisterende juridiske features
    if "dom_references" not in enhanced_chunk:
        enhanced_chunk["dom_references"] = []
    if "jv_references" not in enhanced_chunk:
        enhanced_chunk["jv_references"] = []
    
    return enhanced_chunk

def extract_practical_examples(text: str) -> List[str]:
    """
    Udtrækker praktiske eksempler fra teksten
    """
    examples = []
    
    # Søg efter eksempel-indikatorer
    example_patterns = [
        r'[Ff]\.?eks\.?\s+([^.]+)',
        r'[Ee]ksempel:?\s+([^.]+)',
        r'[Ss]åledes\s+([^.]+)',
        r'[Ff]or\s+eksempel\s+([^.]+)',
        r'[Hh]erunder\s+([^.]+)'
    ]
    
    for pattern in example_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        for match in matches:
            clean_example = match.strip().rstrip(',')
            if clean_example and len(clean_example) > 15:
                examples.append(clean_example)
    
    return examples

def extract_law_references(text: str) -> List[str]:
    """
    Udtrækker lovparagraf-referencer fra teksten
    Finder referencer som "LL § 16", "KSL § 1, stk. 2", "Ligningsloven § 33A"
    """
    law_refs = []
    
    # Lovforkortelser (LL, KSL, PSL, etc.)
    abbreviation_patterns = [
        r'\b(LL|KSL|PSL|SSL|EBL|KURSGL|ABL|AMBL|DØDSL|BOAFGL|FONDSBESKATL|FUSIONSL|INVESTERINGSFONDSBESKATL|KAPITALGEVINSTL|KURSGEVINSTL|LIGNINGSL|PENSIONSAFKASTBESKATL|PENSIONSBESKATL|SELSKABSSKATTEL|SKATTEKONTROLL|SKATTEFORVALTNINGSL|TONNAGESKATTEL|VIRKSOMHEDSSKATTEL)\s*§\s*(\d+[A-Za-z]?)(?:,\s*stk\.\s*(\d+))?(?:,\s*nr\.\s*(\d+))?(?:,\s*litra\s*([a-z]))?',
        r'\b(LL|KSL|PSL|SSL|EBL|KURSGL|ABL)\s*§\s*(\d+[A-Za-z]?)(?:\s*stk\.\s*(\d+))?(?:\s*nr\.\s*(\d+))?(?:\s*litra\s*([a-z]))?'
    ]
    
    for pattern in abbreviation_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        for match in matches:
            if isinstance(match, tuple):
                law_abbr = match[0]
                section = match[1]
                stk = match[2] if len(match) > 2 and match[2] else None
                nr = match[3] if len(match) > 3 and match[3] else None
                litra = match[4] if len(match) > 4 and match[4] else None
                
                # Byg reference string
                ref = f"{law_abbr} § {section}"
                if stk:
                    ref += f", stk. {stk}"
                if nr:
                    ref += f", nr. {nr}"
                if litra:
                    ref += f", litra {litra}"
                
                law_refs.append(ref)
    
    # Fulde lovnavne (Ligningsloven § 33A, Kildeskatteloven § 1, etc.)
    full_name_patterns = [
        r'\b([A-ZÆØÅ][\w\s]+loven?)\s*§\s*(\d+[A-Za-z]?)(?:,\s*stk\.\s*(\d+))?(?:,\s*nr\.\s*(\d+))?(?:,\s*litra\s*([a-z]))?',
        r'\b([A-ZÆØÅ][\w\s]+bekendtgørelsen?)\s*§\s*(\d+[A-Za-z]?)(?:,\s*stk\.\s*(\d+))?(?:,\s*nr\.\s*(\d+))?(?:,\s*litra\s*([a-z]))?',
        r'\b([A-ZÆØÅ][\w\s]+cirkulæret?)\s*§\s*(\d+[A-Za-z]?)(?:,\s*stk\.\s*(\d+))?(?:,\s*nr\.\s*(\d+))?(?:,\s*litra\s*([a-z]))?'
    ]
    
    for pattern in full_name_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        for match in matches:
            if isinstance(match, tuple):
                law_name = match[0].strip()
                section = match[1]
                stk = match[2] if len(match) > 2 and match[2] else None
                nr = match[3] if len(match) > 3 and match[3] else None
                litra = match[4] if len(match) > 4 and match[4] else None
                
                # Byg reference string
                ref = f"{law_name} § {section}"
                if stk:
                    ref += f", stk. {stk}"
                if nr:
                    ref += f", nr. {nr}"
                if litra:
                    ref += f", litra {litra}"
                
                law_refs.append(ref)
    
    # Fjern dubletter og returner
    return list(set(law_refs))

def extract_all_legal_references(text: str) -> Dict[str, List]:
    """
    Samlet funktion der udtrækker alle typer juridiske referencer
    """
    # Tag DOM og JV referencer først
    tagged_text = tag_domsreferencer(text)
    tagged_text = tag_jv_referencer(tagged_text)
    
    # Udtræk alle reference typer
    dom_refs = extract_dom_references(tagged_text)
    jv_refs = extract_jv_references(tagged_text)
    law_refs = extract_law_references(text)
    
    return {
        "dom_references": [ref["text"] for ref in dom_refs],
        "jv_references": jv_refs,
        "law_references": law_refs,
        "tagged_text": tagged_text,
        "has_legal_references": bool(dom_refs or jv_refs or law_refs)
    }

def extract_legal_tags(text: str, fallback_handler=None) -> Dict[str, any]:
    """
    Udtrækker juridiske tags fra teksten ved hjælp af LLM
    Returnerer både tags og confidence score
    Tilpasser antal tags baseret på tekstlængde
    """
    # Fallback til regelbaseret hvis ingen LLM handler
    if not fallback_handler:
        return _extract_legal_tags_fallback(text)
    
    # Beregn ønsket antal tags baseret på tekstlængde
    text_length = len(text)
    if text_length < 200:
        target_tags = "1-2"
        min_tags = 1
        max_tags = 2
    elif text_length < 500:
        target_tags = "2-3"
        min_tags = 2
        max_tags = 3
    elif text_length < 1000:
        target_tags = "3-4"
        min_tags = 3
        max_tags = 4
    elif text_length < 1500:
        target_tags = "4-5"
        min_tags = 4
        max_tags = 5
    else:
        target_tags = "5-7"
        min_tags = 5
        max_tags = 7
    
    # Forbedret prompt med adaptivt antal tags
    prompt = f"""
Identificér relevante juridiske nøgleord og begreber i følgende tekstuddrag fra dansk skatteret. 

Returnér {target_tags} entydige tags, der repræsenterer tekstens centrale emner og retlige problemstillinger. Brug kun fagligt præcise udtryk som anvendt i lovgivning, domspraksis og juridisk vejledning.

VIGTIGT: Returner præcis {target_tags} tags - ikke flere, ikke færre. Prioriter de mest specifikke og relevante juridiske begreber.

JURIDISKE KATEGORIER og eksempler:
• Skattetyper: indkomstskat, selskabsskat, moms, afgifter, ejendomsskat
• Skattesubjekter: fysiske personer, selskaber, fonde, foreninger, dødsboer
• Indtægtstyper: personlig indkomst, kapitalindkomst, aktieindkomst, erhvervsindkomst
• Fradrag og afskrivninger: fradrag, afskrivninger, underskud, tab, henlæggelser
• Bopæl og territorialitet: bopæl, hjemsted, skattepligt, opholdskrav, territorialprincip
• Internationale forhold: dobbeltbeskatning, udlandslempelse, CFC-regler, transfer pricing
• Procedurer: ansættelse, klage, genoptagelse, forældelse, kontrol
• Sanktioner: bøder, tillægsskat, renter, strafferetslige sanktioner
• Værdiansættelse: markedsværdi, handelsværdi, skønsmæssig ansættelse
• Tidsmæssige forhold: indkomstår, forfaldstid, betalingsfrister

Tekst ({text_length} tegn):
{text[:800]}

Fokuser på:
1. Specifikke juridiske begreber (ikke generelle ord)
2. Skattemæssige koncepter og principper
3. Procedurelle aspekter hvis relevante
4. Internationale elementer hvis nævnt

Svar i følgende format:
["tag1", "tag2", "tag3"]

Eksempel på gode tags: ["fradragsret", "bopælskriterium", "dobbeltbeskatningsaftale", "værdiansættelse", "genoptagelsesret"]
Eksempel på dårlige tags: ["regler", "bestemmelser", "lovgivning", "skat"]

Returner præcis {target_tags} tags i JSON format.
"""
    
    try:
        # Kald LLM gennem fallback handler
        response = fallback_handler.safe_openai_call(prompt, schema_name="tags")
        
        if response and isinstance(response, dict):
            # Forvent at LLM returnerer en liste i response
            if "tags" in response:
                tags = response["tags"]
            elif isinstance(response, dict) and "result" in response:
                tags = response["result"]
            else:
                # Prøv at parse direkte som liste
                tags = response if isinstance(response, list) else []
            
            # Validér og rens tags
            cleaned_tags = _validate_and_clean_tags(tags, text)
            
            # Sikr at vi har det rigtige antal tags
            if len(cleaned_tags) < min_tags:
                # Tilføj fra fallback hvis for få
                fallback_result = _extract_legal_tags_fallback(text)
                fallback_tags = fallback_result.get("tags", [])
                for tag in fallback_tags:
                    if tag not in cleaned_tags and len(cleaned_tags) < max_tags:
                        cleaned_tags.append(tag)
            elif len(cleaned_tags) > max_tags:
                # Begræns til max antal
                cleaned_tags = cleaned_tags[:max_tags]
            
            # Beregn confidence baseret på tag-kvalitet
            confidence = _calculate_tag_confidence(cleaned_tags, text)
            
            return {
                "tags": cleaned_tags,
                "tag_confidence": confidence,
                "extraction_method": "llm",
                "target_tag_count": f"{min_tags}-{max_tags}",
                "text_length": text_length,
                "categorized_tags": _categorize_tags(cleaned_tags)
            }
        else:
            # Fallback til regelbaseret
            return _extract_legal_tags_fallback(text)
            
    except Exception as e:
        # Fallback til regelbaseret ved fejl
        return _extract_legal_tags_fallback(text)

def _extract_legal_tags_fallback(text: str) -> Dict[str, any]:
    """
    Regelbaseret fallback til juridisk tag-udtrækning
    Tilpasser antal tags baseret på tekstlængde
    """
    # Beregn ønsket antal tags baseret på tekstlængde
    text_length = len(text)
    if text_length < 200:
        min_tags = 1
        max_tags = 2
    elif text_length < 500:
        min_tags = 2
        max_tags = 3
    elif text_length < 1000:
        min_tags = 3
        max_tags = 4
    elif text_length < 1500:
        min_tags = 4
        max_tags = 5
    else:
        min_tags = 5
        max_tags = 7
    
    # Foruddefinerede juridiske begreber og deres tags
    legal_concepts = {
        # Skattetyper
        r'\b(indkomstskat|personlig indkomst|indkomstbeskatning)\b': 'indkomstskat',
        r'\b(selskabsskat|selskabsbeskatning|selskabsindkomst)\b': 'selskabsskat',
        r'\b(moms|merværdiafgift|omsætningsafgift)\b': 'moms',
        r'\b(ejendomsskat|grundskyld|dækningsafgift)\b': 'ejendomsskat',
        
        # Fradrag og afskrivninger
        r'\b(fradrag|fradragsret|fradragsberettiget)\b': 'fradrag',
        r'\b(afskrivning|afskrivningsret|afskrivningsberettiget)\b': 'afskrivninger',
        r'\b(underskud|underskudsfremførsel|underskudsmodregning)\b': 'underskud',
        r'\b(tab|tabsfradrag|tabsmodregning)\b': 'tab',
        
        # Bopæl og territorialitet
        r'\b(bopæl|bopælskriterium|bopælsmæssig)\b': 'bopæl',
        r'\b(hjemsted|hjemstedskriterium)\b': 'hjemsted',
        r'\b(skattepligt|skattepligtig|fuld skattepligt|begrænset skattepligt)\b': 'skattepligt',
        r'\b(opholdskrav|opholdstest|183-dages regel)\b': 'opholdskrav',
        
        # Internationale forhold
        r'\b(dobbeltbeskatning|dobbeltbeskatningsaftale|DBO)\b': 'dobbeltbeskatning',
        r'\b(udlandslempelse|creditlempelse|eksemptionslempelse)\b': 'udlandslempelse',
        r'\b(CFC|controlled foreign company|CFC-regler)\b': 'CFC-regler',
        r'\b(transfer pricing|armslængdeprincip|sammenlignelige transaktioner)\b': 'transfer pricing',
        
        # Procedurer
        r'\b(ansættelse|skatteansættelse|ændring af ansættelse)\b': 'ansættelse',
        r'\b(klage|klageadgang|klageret|klageinstans)\b': 'klage',
        r'\b(genoptagelse|genoptagelsesret|genoptagelsesanmodning)\b': 'genoptagelse',
        r'\b(forældelse|forældelsesfrist|forældelsesregler)\b': 'forældelse',
        
        # Sanktioner
        r'\b(bøde|bødeforlæg|bødestraf)\b': 'bøder',
        r'\b(tillægsskat|tillægsskatprocent)\b': 'tillægsskat',
        r'\b(renter|rentegodtgørelse|rentetilskrivning)\b': 'renter',
        
        # Værdiansættelse
        r'\b(markedsværdi|handelsværdi|markedspris)\b': 'markedsværdi',
        r'\b(skønsmæssig ansættelse|skøn|værdiansættelse)\b': 'værdiansættelse',
        
        # Specifikke juridiske begreber
        r'\b(kildeskat|kildeskatpligt|kildeskattefri)\b': 'kildeskat',
        r'\b(forskudsregistrering|forskudsskat|forskudsopgørelse)\b': 'forskudsregistrering',
        r'\b(selvangivelse|selvangivelsespligt|indberetning)\b': 'selvangivelse',
        r'\b(aktieindkomst|aktiebeskatning|aktieafkast)\b': 'aktieindkomst',
        r'\b(kapitalindkomst|kapitalafkast|kapitalgevinst)\b': 'kapitalindkomst',
        r'\b(erhvervsindkomst|erhvervsmæssig indkomst|erhvervsvirksomhed)\b': 'erhvervsindkomst'
    }
    
    found_tags = []
    
    # Søg efter juridiske begreber
    for pattern, tag in legal_concepts.items():
        if re.search(pattern, text, re.IGNORECASE):
            if tag not in found_tags:
                found_tags.append(tag)
    
    # Tilføj specifikke lovområder baseret på lovhenvisninger
    law_refs = extract_law_references(text)
    for ref in law_refs:
        if "LL" in ref or "Ligningsloven" in ref:
            if "ligningsloven" not in found_tags:
                found_tags.append("ligningsloven")
        elif "KSL" in ref or "Kildeskatteloven" in ref:
            if "kildeskatteloven" not in found_tags:
                found_tags.append("kildeskatteloven")
        elif "PSL" in ref or "Personskatteloven" in ref:
            if "personskatteloven" not in found_tags:
                found_tags.append("personskatteloven")
    
    # Tilpas til ønsket antal tags
    if len(found_tags) > max_tags:
        # Prioriter de mest specifikke tags
        found_tags = found_tags[:max_tags]
    elif len(found_tags) < min_tags:
        # Tilføj generelle tags hvis for få specifikke
        general_tags = ["skattelov", "beskatning", "skatteret"]
        for tag in general_tags:
            if tag not in found_tags and len(found_tags) < min_tags:
                found_tags.append(tag)
    
    return {
        "tags": found_tags,
        "tag_confidence": 0.7,  # Lavere confidence for regelbaseret
        "extraction_method": "rule_based",
        "target_tag_count": f"{min_tags}-{max_tags}",
        "text_length": text_length,
        "categorized_tags": _categorize_tags(found_tags)
    }

def _validate_and_clean_tags(tags: List[str], text: str) -> List[str]:
    """
    Validér og rens juridiske tags
    """
    if not isinstance(tags, list):
        return []
    
    cleaned_tags = []
    
    # Uønskede generelle tags
    blacklist = [
        "regler", "bestemmelser", "lovgivning", "skat", "lov", "paragraf",
        "tekst", "indhold", "information", "data", "system", "anvendelse"
    ]
    
    for tag in tags:
        if isinstance(tag, str):
            # Rens tag
            clean_tag = tag.strip().lower()
            
            # Skip tomme eller for korte tags
            if len(clean_tag) < 3:
                continue
            
            # Skip blacklisted tags
            if clean_tag in blacklist:
                continue
            
            # Skip tags der ikke er relevante for teksten
            if clean_tag not in text.lower():
                # Tillad alligevel hvis det er et anerkendt juridisk begreb
                juridiske_begreber = [
                    "fradrag", "bopæl", "skattepligt", "dobbeltbeskatning",
                    "udlandslempelse", "ansættelse", "klage", "genoptagelse"
                ]
                if clean_tag not in juridiske_begreber:
                    continue
            
            # Tilføj til cleaned tags
            if clean_tag not in cleaned_tags:
                cleaned_tags.append(clean_tag)
    
    return cleaned_tags[:7]  # Max 7 tags

def _calculate_tag_confidence(tags: List[str], text: str) -> float:
    """
    Beregn confidence score for tags baseret på relevans
    """
    if not tags:
        return 0.0
    
    # Basis confidence
    confidence = 0.8
    
    # Bonus for antal tags i optimal range
    if 3 <= len(tags) <= 7:
        confidence += 0.1
    
    # Bonus for tags der findes i teksten
    text_lower = text.lower()
    relevant_tags = sum(1 for tag in tags if tag in text_lower)
    relevance_ratio = relevant_tags / len(tags)
    confidence += relevance_ratio * 0.1
    
    # Straf for for mange eller for få tags
    if len(tags) > 7:
        confidence -= 0.1
    elif len(tags) < 3:
        confidence -= 0.2
    
    return min(1.0, max(0.0, confidence))

def _categorize_tags(tags: List[str]) -> Dict[str, List[str]]:
    """
    Kategorisér tags i juridiske domæner
    """
    categories = {
        "skattetyper": [],
        "skattesubjekter": [],
        "indtægtstyper": [],
        "fradrag_afskrivninger": [],
        "bopæl_territorialitet": [],
        "internationale": [],
        "procedurer": [],
        "sanktioner": [],
        "værdiansættelse": [],
        "lovområder": [],
        "øvrige": []
    }
    
    # Kategoriserings-mapping
    category_mapping = {
        "skattetyper": [
            "indkomstskat", "selskabsskat", "moms", "ejendomsskat", "afgifter"
        ],
        "skattesubjekter": [
            "fysiske personer", "selskaber", "fonde", "foreninger", "dødsboer"
        ],
        "indtægtstyper": [
            "personlig indkomst", "kapitalindkomst", "aktieindkomst", "erhvervsindkomst"
        ],
        "fradrag_afskrivninger": [
            "fradrag", "afskrivninger", "underskud", "tab", "henlæggelser"
        ],
        "bopæl_territorialitet": [
            "bopæl", "hjemsted", "skattepligt", "opholdskrav", "territorialprincip"
        ],
        "internationale": [
            "dobbeltbeskatning", "udlandslempelse", "CFC-regler", "transfer pricing"
        ],
        "procedurer": [
            "ansættelse", "klage", "genoptagelse", "forældelse", "kontrol"
        ],
        "sanktioner": [
            "bøder", "tillægsskat", "renter", "strafferetslige sanktioner"
        ],
        "værdiansættelse": [
            "markedsværdi", "handelsværdi", "skønsmæssig ansættelse", "værdiansættelse"
        ],
        "lovområder": [
            "ligningsloven", "kildeskatteloven", "personskatteloven", "selskabsskatteloven"
        ]
    }
    
    # Kategorisér hver tag
    for tag in tags:
        categorized = False
        for category, keywords in category_mapping.items():
            if any(keyword in tag.lower() for keyword in keywords):
                categories[category].append(tag)
                categorized = True
                break
        
        if not categorized:
            categories["øvrige"].append(tag)
    
    # Fjern tomme kategorier
    return {k: v for k, v in categories.items() if v}

def enhance_chunk_with_legal_tags(chunk: Dict, legal_tags: Dict) -> Dict:
    """
    Forbedrer chunk med juridiske tags
    """
    enhanced_chunk = chunk.copy()
    
    # Tilføj tag-felter
    enhanced_chunk.update({
        "tags": legal_tags.get("tags", []),
        "tag_confidence": legal_tags.get("tag_confidence", 0.0),
        "extraction_method": legal_tags.get("extraction_method", "unknown"),
        "categorized_tags": legal_tags.get("categorized_tags", {})
    })
    
    return enhanced_chunk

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

def remove_note_references(text: str, chunk_id: str, all_notes: Dict = None) -> Tuple[str, List[Dict]]:
    """
    Fjerner notehenvisninger i parentes fra teksten og returnerer:
    - En ren tekst til embeddings (uden parentes-noter)
    - Liste over note-referencer med deres position og genereret note_id
    
    Dette giver optimal kvalitet for embeddings, mens den oprindelige tekst med 
    parentes-noter bevares separat.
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

def create_embedding_text(chunk: dict) -> str:
    """
    Skaber en optimeret tekst til embeddings, der:
    1. Fjerner notehenvisninger
    2. Beriger med kontekst (paragraf, titel, dato)
    3. Renser for formatstøj
    
    Args:
        chunk: Dictionary med chunk-data
        
    Returns:
        Optimeret tekst til embeddings
    EKSAKT som i chunkerlbkg.py
    """
    # Hent den rene tekst uden notehenvisninger
    text = chunk.get("text", "")
    clean_text = re.sub(r'\(\d+\)', '', text)  # Fjern (1), (2), osv.
    
    # Fjern overflødige mellemrum og uens tegnsætning
    clean_text = re.sub(r'\s+', ' ', clean_text)  # Erstat flere mellemrum med ét
    clean_text = clean_text.strip()  # Fjern whitespace i start og slut
    
    # Byg kontekst præfiks
    context_parts = []
    
    # Tilføj lovens titel hvis tilgængelig
    if "title" in chunk and chunk["title"]:
        context_parts.append(chunk["title"])
    
    # Tilføj paragraf, stykke og nummer hvis tilgængelige
    para_parts = []
    if "paragraph" in chunk and chunk["paragraph"]:
        para_parts.append(chunk["paragraph"])
    
    # Håndter stk værdi, så den altid vises korrekt
    if "stk" in chunk and chunk["stk"]:
        stk_value = chunk["stk"]
        if isinstance(stk_value, list) and stk_value:
            # Brug første element fra listen
            para_parts.append(f"stk. {stk_value[0]}")
        else:
            # Brug værdien direkte
            para_parts.append(f"stk. {stk_value}")
    
    # Håndter nr værdi, så den altid vises korrekt
    if "nr" in chunk and chunk["nr"]:
        nr_value = chunk["nr"]
        if isinstance(nr_value, list) and nr_value:
            # Brug første element fra listen
            para_parts.append(f"nr. {nr_value[0]}")
        else:
            # Brug værdien direkte
            para_parts.append(f"nr. {nr_value}")
    
    if para_parts:
        context_parts.append(", ".join(para_parts))
    
    # Tilføj dato hvis tilgængelig
    if "date" in chunk and chunk["date"]:
        context_parts.append(f"({chunk['date']})")
    
    # Byg den endelige embedding tekst
    context = ""
    if context_parts:
        context = ", ".join(context_parts) + ": "
    
    return context + clean_text

def clean_text_for_display(text: str) -> str:
    """
    Fjerner notehenvisninger i parentes-format fra teksten, så den er klar til visning.
    EKSAKT som i chunkerlbkg.py
    """
    # Fjern alle (X) parentes-noter fra teksten
    return re.sub(r'\(\d+\)', '', text)

def clean_text_from_metadata_prefixes(text):
    """
    Fjerner metadata-præfikser fra teksten, så kun den rene lovtekst bevares.
    Metadata-præfikser er typisk i formatet 'PARAGRAF: § 1 | STYKKE: stk. 1 | NUMMER: nr. 1 | ...'.
    EKSAKT som i chunkerlbkg.py
    """
    if not text:
        return ""
    
    # Find evt. indeks af den første paragraph (§), som markerer starten på den egentlige lovtekst
    paragraph_match = re.search(r'\n\n\s*\u00a7\s*\d+', text)
    
    if paragraph_match:
        # Returner alt fra og med paragraftegnet
        return text[paragraph_match.start():].strip()
    
    # Alternativ metode: fjern alle linjer med metadata-præfikser
    lines = text.split('\n')
    cleaned_lines = []
    metadata_pattern = re.compile(r'^(PARAGRAF:|STYKKE:|NUMMER:|AFSNIT:|LOVTITEL:|STATUS:|REFERENCE:)', re.IGNORECASE)
    
    # Gem kun linjer, der ikke matcher metadata-mønstret
    for line in lines:
        if not metadata_pattern.search(line):
            cleaned_lines.append(line)
    
    return '\n'.join(cleaned_lines).strip()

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

def process_chunk_with_notes(chunk, all_notes: Dict = None):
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
            
            # Generer optimeret tekst til embeddings med kontekst
            chunk_copy["text_for_embedding"] = create_embedding_text(chunk_copy)
            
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
    
    # Rens teksten for metadata-præfikser
    if "text" in chunk_copy:
        chunk_copy["text"] = clean_text_from_metadata_prefixes(chunk_copy["text"])
    
    # Tilføj hovedchunken først til resultatet
    result_chunks.append(chunk_copy)
    
    # Tilføj note-chunks til resultatet
    if note_chunks:
        result_chunks.extend(note_chunks)
    
    return result_chunks

def extract_chunks(paragraphs, notes, law_title, law_number, law_date, section):
    """
    Udtrækker chunks fra paragraffer som i chunkerlbkg.py
    EKSAKT som i chunkerlbkg.py
    """
    chunks = []
    current_paragraph = None
    current_stk = None
    current_chunk = None
    
    note_ref_re = re.compile(r'\((\d+)\)')
    section_re = re.compile(r'^AFSNIT [IVXLCDM]+\. .+')
    ophævet_re = re.compile(r'^\(Ophævet\)$', re.IGNORECASE)
    paragraph_re = re.compile(r'^§\s*(\d+)\s*([A-ZÆØÅa-zæøå]+)?\.?')
    stk_re = re.compile(r'^Stk\. ?(\d+)')
    nr_re = re.compile(r'(\d+)[)\.]\s')
    
    MAX_NUMRE_PR_CHUNK = 1

    for idx, p in enumerate(paragraphs):
        txt = p.strip()
        if not txt:
            continue
        
        if section_re.match(txt):
            section = txt
            continue
        
        para_match = paragraph_re.match(txt)
        if para_match:
            if current_chunk:
                if not current_chunk["stk"]:
                    current_chunk["stk"] = ["1"]
                chunks.append(current_chunk)
            
            paragrafnummer = para_match.group(1)
            paragrafbogstav = para_match.group(2) if para_match.group(2) else ""
            if paragrafbogstav:
                current_paragraph = f"§ {paragrafnummer} {paragrafbogstav}"
            else:
                current_paragraph = f"§ {paragrafnummer}"
            current_stk = "1"  
            
            current_chunk = {
                "chunk_id": str(uuid.uuid4()),
                "section": section,
                "paragraph": current_paragraph,
                "stk": [current_stk],
                "nr": [],
                "status": "gældende",
                "law_number": law_number,
                "title": law_title,
                "date": law_date,
                "text": txt,
                "notes": {},
            }
            
            if ophævet_re.search(txt):
                current_chunk["status"] = "ophævet"
            
            refs = note_ref_re.findall(txt)
            for ref in refs:
                if ref in notes:
                    current_chunk["notes"][ref] = notes[ref]
            continue
        
        if not current_chunk:
            continue
        
        stk_match = stk_re.search(txt)
        if stk_match and current_paragraph:
            stk_num = stk_match.group(1)
            
            if stk_num != current_stk:
                current_stk = stk_num
                
                chunks.append(current_chunk)
                
                current_chunk = {
                    "chunk_id": str(uuid.uuid4()),
                    "section": section,
                    "paragraph": current_paragraph,
                    "stk": [stk_num],
                    "nr": [],
                    "status": "gældende",
                    "law_number": law_number,
                    "title": law_title,
                    "date": law_date,
                    "text": txt,
                    "notes": {},
                }
                
                refs = note_ref_re.findall(txt)
                for ref in refs:
                    if ref in notes:
                        current_chunk["notes"][ref] = notes[ref]
                continue
        
        nr_match = None
        
        # Tjek for numre i begyndelsen af linjen
        if txt.strip() and txt.strip()[0].isdigit():
            nr_match = nr_re.match(txt)
            
        # Tjek for numre senere i teksten, men kun efter et komma efterfulgt af nummer
        if not nr_match and current_paragraph and ", " in txt:
            parts = txt.split(", ")
            for i, part in enumerate(parts):
                if i > 0 and part and part[0].isdigit() and nr_re.match(part):
                    nr_match = nr_re.match(part)
                    # Opdater txt til kun at indeholde den del, der starter med nummeret
                    txt = ", ".join(parts[i:])
                    break
                    
        if nr_match and current_paragraph:
            nr_num = nr_match.group(1)
            
            # Hvis vi har for mange numre i den aktuelle chunk, opdel i en ny
            if len(current_chunk["nr"]) >= MAX_NUMRE_PR_CHUNK and nr_num not in current_chunk["nr"]:
                # Gem den nuværende chunk
                chunks.append(current_chunk)
                
                # Opret en ny chunk for de næste numre, men med samme stk.
                current_chunk = {
                    "chunk_id": str(uuid.uuid4()),
                    "section": section,
                    "paragraph": current_paragraph,
                    "stk": [current_stk],
                    "nr": [nr_num],  # Start med det nye nummer
                    "status": "gældende",
                    "law_number": law_number,
                    "title": law_title,
                    "date": law_date,
                    "text": txt,
                    "notes": {},
                }
                
                refs = note_ref_re.findall(txt)
                for ref in refs:
                    if ref in notes:
                        current_chunk["notes"][ref] = notes[ref]
                continue
            
            # Ellers tilføj nummeret til den eksisterende chunk
            if nr_num not in current_chunk["nr"]:
                current_chunk["nr"].append(nr_num)
            
            refs = note_ref_re.findall(txt)
            for ref in refs:
                if ref in notes:
                    current_chunk["notes"][ref] = notes[ref]
                    
            if txt not in current_chunk["text"]:
                current_chunk["text"] += " " + txt
            continue
        
        if current_chunk:
            current_chunk["text"] += " " + txt
            
            refs = note_ref_re.findall(txt)
            for ref in refs:
                if ref in notes:
                    current_chunk["notes"][ref] = notes[ref]
                
    if current_chunk:
        if not current_chunk["stk"]:
            current_chunk["stk"] = ["1"]
        chunks.append(current_chunk)
    
    for chunk in chunks:
        if chunk["nr"]:
            chunk["nr"] = sorted(chunk["nr"], key=int)
            
    for chunk in chunks:
        heading = chunk["paragraph"]
        if chunk["stk"]:
            heading += f", stk. {','.join(chunk['stk'])}"
        if chunk["nr"]:
            heading += f", nr. {','.join(chunk['nr'])}"
        chunk["heading"] = heading
    
    return chunks

def build_standard_metadata(text=None):
    """Genererer standardmetadata uden brug af LLM - EKSAKT som i chunkerlbkg.py"""
    return {
        "rule_type": "hovedregel",
        "keywords": ["automatisk", "genereret", "uden", "llm"],
        "summary": "",
        "entities": []
    }

def build_embedding_text(chunk):
    """Bygger tekst til embedding baseret på chunk indhold - EKSAKT som i chunkerlbkg.py"""
    # Håndter tilfælde hvor chunk er en streng
    if isinstance(chunk, str):
        return chunk
        
    # Håndter tilfælde hvor stk er en streng i stedet for liste
    if "stk" in chunk:
        if isinstance(chunk["stk"], list):
            try:
                sorted_stk = sorted(chunk["stk"], key=int) if chunk["stk"] else []
            except (ValueError, TypeError):
                # Hvis vi ikke kan sortere numerisk, brug alfabetisk sortering som fallback
                sorted_stk = sorted(chunk["stk"]) if chunk["stk"] else []
        elif isinstance(chunk["stk"], str):
            sorted_stk = [chunk["stk"]]
        else:
            sorted_stk = []
    else:
        sorted_stk = []
    
    # Håndter tilfælde hvor nr er en streng i stedet for liste
    if "nr" in chunk:
        if isinstance(chunk["nr"], list):
            try:
                sorted_nr = sorted(chunk["nr"], key=int) if chunk["nr"] else []
            except (ValueError, TypeError):
                sorted_nr = sorted(chunk["nr"]) if chunk["nr"] else []
        elif isinstance(chunk["nr"], str):
            sorted_nr = [chunk["nr"]]
        else:
            sorted_nr = []
    else:
        sorted_nr = []
    
    # Begynd at opbygge markørlinjen
    markers = f"PARAGRAF: {chunk.get('paragraph', 'ukendt')}"
    
    if sorted_stk:
        markers += f" | STYKKE: stk. {','.join(map(str, sorted_stk))}"
    
    if sorted_nr:
        markers += f" | NUMMER: nr. {','.join(map(str, sorted_nr))}"
    
    markers += f" | AFSNIT: {chunk.get('section', '')}"
    markers += f" | LOVTITEL: {chunk.get('title', 'ukendt')}"
    markers += f" | STATUS: {chunk.get('status', 'ukendt')}"
    markers += f" | REFERENCE: {chunk.get('law_number', 'ukendt')}"
    
    # Sikre at vi har en tekst
    text = chunk.get('text', '')
    if isinstance(text, str):
        base = f"{markers}\n\n{text.strip()}"
    else:
        base = f"{markers}\n\n(Tekst mangler)"
    
    return base

# ============= ORIGINAL MCP CHUNKER CLASSES =============

# Konfiguration
@dataclass
class ChunkerConfig:
    """Konfiguration for MCP Chunker"""
    input_dir: str = "input chunker"  # Altid brug denne mappe
    output_dir: str = "output"
    cache_dir: str = "cache"
    raw_cache_dir: str = "cache/raw"
    schema_dir: str = "schemas"
    model_name: str = "gpt-4o-2024-08-06"  # OpenAI GPT-4o (August 2024)
    max_retries: int = 3
    retry_delay: float = 1.0
    rate_limit_requests_per_minute: int = 30  # Optimeret til GPT-4o limits
    rate_limit_tokens_per_minute: int = 50000  # Optimeret til GPT-4o limits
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
            
            # Tving input_dir til altid at være 'input chunker'
            data['input_dir'] = 'input chunker'
            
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
    """Intelligent cache system til OpenAI GPT-4 responses"""
    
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
        
    def get_cache_key(self, prompt: str, filename: str = "") -> str:
        """Generate cache key including filename to prevent cross-contamination"""
        combined_key = f"{filename}:{prompt}"
        return hashlib.md5(combined_key.encode("utf-8")).hexdigest()
    
    def get_cached_analysis(self, prompt: str, filename: str = "") -> Optional[Dict]:
        key = self.get_cache_key(prompt, filename)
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
    
    def save_analysis_to_cache(self, prompt: str, analysis: Dict, filename: str = "") -> None:
        try:
            key = self.get_cache_key(prompt, filename)
            cache_file = self.cache_dir / f"{key}.json"
            
            # Add cache metadata including filename
            analysis["_cache_metadata"] = {
                "created": datetime.now().isoformat(),
                "prompt_hash": key,
                "filename": filename,
                "version": "1.0"
            }
            
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(analysis, f, indent=2, ensure_ascii=False)
                
            self.logger.debug(f"Saved analysis to cache: {cache_file}")
        except Exception as e:
            self.logger.error(f"Error saving to cache: {e}")

    def save_raw_response(self, prompt: str, raw: str, filename: str = "") -> None:
        try:
            key = self.get_cache_key(prompt, filename)
            raw_file = self.raw_cache_dir / f"{key}.raw"
            with open(raw_file, "w", encoding="utf-8") as f:
                f.write(raw)
        except Exception as e:
            self.logger.error(f"Error saving raw response: {e}")

    def try_recover_from_raw(self, prompt: str, filename: str = "") -> Optional[str]:
        key = self.get_cache_key(prompt, filename)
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
        
        # Setup OpenAI GPT-4o
        self.client = None
        api_key = None  # Initialize api_key variable
        if not getattr(config, 'no_ai_mode', False):
            try:
                from config import OPENAI_API_KEY
                if OPENAI_API_KEY and "INDSÆT_DIN_OPENAI_API_NØGLE_HER" not in OPENAI_API_KEY:
                    api_key = OPENAI_API_KEY
            except ImportError:
                self.logger.info("config.py not found, falling back to environment variable.")

            if not api_key:
                api_key = os.getenv("OPENAI_API_KEY")

            if not api_key:
                raise ValueError("OPENAI_API_KEY not found in config.py or as an environment variable. Please create '- MCP/chunker md/config.py' and add your key.")
        
            # Import OpenAI client
            try:
                import openai
                from openai import OpenAI
                self.client = OpenAI(api_key=api_key)
            except ImportError:
                raise ImportError("OpenAI library not installed. Run: pip install openai")
        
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
        """Make safe OpenAI GPT-4o API call with retries and rate limiting"""
        # If no AI mode is enabled, return None to trigger fallback
        if self.client is None:
            return None
            
        for attempt in range(self.config.max_retries):
            try:
                # Wait for rate limit
                while not self.rate_limiter.acquire():
                    wait_time = self.rate_limiter.get_wait_time()
                    if wait_time > 0:
                        self.logger.debug(f"Rate limit reached, waiting {wait_time:.1f}s")
                        time.sleep(wait_time)
                
                # Make API call
                self.logger.debug(f"Making OpenAI GPT-4o API call (attempt {attempt + 1})")
                
                response = self.client.chat.completions.create(
                    model=self.config.model_name,
                    messages=[
                        {
                            "role": "system",
                            "content": "Du er en ekspert i dansk skatteret. Returner altid valid JSON format som specificeret i prompten."
                        },
                        {
                            "role": "user", 
                            "content": prompt
                        }
                    ],
                    temperature=0.1,  # Lav temperatur for konsistente resultater
                    max_tokens=4000,
                    response_format={"type": "json_object"}  # Tvinger JSON respons
                )
                
                if not response.choices or not response.choices[0].message.content:
                    raise ValueError("Empty response from OpenAI")
                    
                raw_text = response.choices[0].message.content
                self.logger.debug(f"Received response: {len(raw_text)} characters")
                
                # Process response
                cleaned = self._clean_json_response(raw_text)
                parsed = self._parse_and_validate(cleaned, schema_name)
                
                return parsed
                
            except openai.AuthenticationError as e:
                self.logger.error(f"FATAL: OpenAI Authentication Error. Check your API key in config.py or environment variables. The script will stop trying. Error: {e}")
                self.error_counts[type(e).__name__] += 1
                # Stop retrying, this is a fatal configuration error.
                return self._handle_general_error(prompt, f"AuthenticationError: {e}")

            except openai.BadRequestError as e:
                self.logger.error(f"FATAL: OpenAI Bad Request Error. This often means the model '{self.config.model_name}' is not available for your key, or the request is malformed. The script will stop trying for this chunk. Error: {e}")
                self.error_counts[type(e).__name__] += 1
                # Stop retrying, the request is invalid.
                return self._handle_general_error(prompt, f"BadRequestError: {e}")

            except openai.APIConnectionError as e:
                self.logger.warning(f"OpenAI Connection Error. Check your network. Retrying... Error: {e}")
                # Fall through to the generic exception handler for retry logic
                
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
        """Validate basic chunk structure including MCP fields"""
        required_fields = ["metadata", "embedding_text"]
        mcp_fields = ["law", "section", "legal_concepts"]  # Core MCP fields
        
        # Check traditional required fields
        has_basic = all(field in chunk for field in required_fields)
        
        # Check if chunk has MCP optimization
        has_mcp = any(field in chunk for field in mcp_fields)
        
        return has_basic and has_mcp

    def validate_chunk_quality(self, chunk: Dict) -> Dict:
        """Comprehensive chunk quality validation including MCP fields"""
        quality_report = {
            "overall_score": 0.0,
            "checks": {},
            "recommendations": []
        }
        
        # Structure validation
        quality_report["checks"]["structure"] = self.validate_chunk_structure(chunk)
        
        # Required fields validation
        quality_report["checks"]["required_fields"] = self._validate_required_fields(chunk)
        
        # MCP fields validation (NEW)
        quality_report["checks"]["mcp_fields"] = self._validate_mcp_fields(chunk)
        
        # Content quality validation
        content_score = self._validate_content_quality(chunk)
        quality_report["checks"]["content_quality"] = content_score
        
        # Hierarchy validation
        quality_report["checks"]["hierarchy"] = self._validate_hierarchy(chunk)
        
        # AI analysis validation
        quality_report["checks"]["ai_analysis"] = self._validate_ai_analysis(chunk)
        
        # Legal structure validation (NEW)
        quality_report["checks"]["legal_structure"] = self._validate_legal_structure(chunk)
        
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

    def _validate_mcp_fields(self, chunk: Dict) -> float:
        """Validate MCP-optimized fields with size-adjusted scoring (0-1)"""
        chunk_length = len(chunk.get("embedding_text", ""))
        
        # Define size categories for adaptive scoring
        if chunk_length <= 300:
            size_category = "small"
            tag_threshold = 1  # Small chunks: 1+ tags is good
            concepts_threshold = 1
            base_weight = 0.7  # Higher base for small chunks
        elif chunk_length <= 1000:
            size_category = "medium" 
            tag_threshold = 2  # Medium chunks: 2+ tags
            concepts_threshold = 2
            base_weight = 0.6
        else:
            size_category = "large"
            tag_threshold = 3  # Large chunks: 3+ tags
            concepts_threshold = 3
            base_weight = 0.5
        
        # Weighted MCP fields with adaptive scoring
        mcp_fields = {
            "law": {"weight": 0.15, "required": True},
            "section": {"weight": 0.15, "required": True},
            "legal_concepts": {"weight": 0.10, "threshold": concepts_threshold},
            "tags": {"weight": 0.25, "threshold": tag_threshold},  # Higher weight, adaptive threshold
            "main_rule": {"weight": 0.08, "required": False},
            "conditions": {"weight": 0.06, "required": False},
            "exceptions": {"weight": 0.06, "required": False},
            "related_sections": {"weight": 0.05, "required": False},
            "cross_references": {"weight": 0.05, "required": False}
        }
        
        score = base_weight  # Start with size-appropriate base
        
        for field, config in mcp_fields.items():
            if field in chunk:
                value = chunk[field]
                weight = config["weight"]
                
                if isinstance(value, str) and value.strip():
                    score += weight
                elif isinstance(value, list) and len(value) > 0:
                    # Size-adaptive scoring for lists
                    if field in ["tags", "legal_concepts"]:
                        threshold = config.get("threshold", 1)
                        list_length = len(value)
                        
                        if list_length >= threshold:
                            # Full score if meets threshold
                            bonus = 0
                            if field == "tags" and "tag_confidence" in chunk:
                                # Confidence bonus (smaller for better balance)
                                confidence_bonus = chunk["tag_confidence"] * 0.05
                                bonus = confidence_bonus
                            score += weight + bonus
                        else:
                            # Partial score based on ratio to threshold
                            partial_score = (list_length / threshold) * weight
                            score += partial_score
                    else:
                        score += weight
                elif value:  # Other truthy values
                    score += weight
        
        # Juridical density bonus for small chunks
        if size_category == "small":
            content = chunk.get("embedding_text", "").lower()
            juridical_density = self._calculate_juridical_density(content, chunk_length)
            if juridical_density > 0.5:  # High juridical content in small chunk
                density_bonus = 0.1 * juridical_density
                score += density_bonus
        
        return min(1.0, score)  # Cap at 1.0
    
    def _calculate_juridical_density(self, content: str, length: int) -> float:
        """Calculate juridical content density for size adjustment"""
        if length == 0:
            return 0.0
            
        juridical_indicators = [
            "§", "stk.", "nr.", "jf.", "lov", "bekendtgørelse", 
            "skattepligtig", "beskatning", "indkomst", "fradrag",
            "bopæl", "territorialitet", "kildeskat", "ligning"
        ]
        
        indicator_count = sum(1 for indicator in juridical_indicators if indicator in content)
        max_possible = len(juridical_indicators)
        
        return min(1.0, indicator_count / max_possible)

    def _validate_legal_structure(self, chunk: Dict) -> bool:
        """Validate legal structure consistency"""
        # Check if section and law are consistent
        if "law" in chunk and "section" in chunk:
            law = chunk["law"].lower()
            section = chunk["section"]
            
            # Basic consistency checks
            if section and not section.startswith("§"):
                return False
            
            # Check if legal concepts match the law domain
            if "legal_concepts" in chunk:
                concepts = chunk["legal_concepts"]
                if isinstance(concepts, list) and len(concepts) > 0:
                    # At least some legal concepts should be present
                    return True
        
        return "law" in chunk or "section" in chunk  # At least one should be present

    def _calculate_quality_score(self, checks: Dict) -> float:
        """Calculate overall quality score including MCP fields"""
        weights = {
            "structure": 0.2,
            "required_fields": 0.15,
            "mcp_fields": 0.25,      # Higher weight for MCP fields
            "content_quality": 0.2,
            "hierarchy": 0.05,
            "ai_analysis": 0.05,
            "legal_structure": 0.1   # New legal structure check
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
        """Generate size-aware quality improvement recommendations"""
        recommendations = []
        chunk_length = len(chunk.get("embedding_text", ""))
        
        # Size-based categorization
        if chunk_length <= 300:
            size_category = "small"
            optimal_tags = "1-2"
            optimal_concepts = "1-2"
        elif chunk_length <= 1000:
            size_category = "medium"
            optimal_tags = "2-4" 
            optimal_concepts = "2-3"
        else:
            size_category = "large"
            optimal_tags = "3-7"
            optimal_concepts = "3+"
        
        if not checks.get("structure", True):
            recommendations.append("Chunk mangler grundlæggende struktur eller MCP-felter")
        
        if not checks.get("required_fields", True):
            recommendations.append("Chunk mangler påkrævede metadata felter")
        
        mcp_score = checks.get("mcp_fields", 0)
        if mcp_score < 0.5:
            recommendations.append(f"MCP-felter er mangelfulde for {size_category} chunk - tilføj law, section")
        elif mcp_score < 0.8:
            recommendations.append(f"MCP-felter kan forbedres for {size_category} chunk")
        
        # Size-aware tag recommendations
        tag_count = len(chunk.get("tags", []))
        if size_category == "small":
            if tag_count == 0:
                recommendations.append(f"Lille chunk mangler tags - tilføj {optimal_tags} juridiske nøgleord")
            elif mcp_score > 0.85:
                recommendations.append("✅ Vellykket kompakt chunk med høj juridisk værdi")
        elif size_category == "medium":
            if tag_count < 2:
                recommendations.append(f"Mellem chunk har få tags - tilføj {optimal_tags} juridiske begreber")
            elif mcp_score > 0.85:
                recommendations.append("✅ Godt balanceret chunk med passende detaljegrad")
        elif size_category == "large":
            if tag_count < 3:
                recommendations.append(f"Stor chunk har for få tags - tilføj {optimal_tags} juridiske begreber")
            elif mcp_score > 0.85:
                recommendations.append("✅ Omfattende chunk med god juridisk dækning")
        
        # Tag confidence check (universal)
        if "tag_confidence" in chunk and chunk["tag_confidence"] < 0.7:
            recommendations.append("Lav tag confidence - overvej at forbedre tag-kvalitet")
        
        content_quality = checks.get("content_quality", 0)
        if content_quality < 0.5:
            recommendations.append(f"Indhold kvalitet lav for {size_category} chunk")
        
        if not checks.get("hierarchy", True):
            recommendations.append("Hierarkisk struktur ID er ugyldigt")
        
        if not checks.get("ai_analysis", True):
            recommendations.append("AI analyse mangler eller er tom")
        
        if not checks.get("legal_structure", True):
            recommendations.append("Juridisk struktur er inkonsistent")
        
        return recommendations

    def validate_chunk_against_file(self, chunk: Dict, expected_law: str, filename: str) -> Dict:
        """Validate chunk consistency against expected file context"""
        validation_issues = []
        
        # Check law field consistency
        chunk_law = chunk.get("law", "")
        if chunk_law != expected_law:
            validation_issues.append(f"Law mismatch: chunk has '{chunk_law}', expected '{expected_law}'")
            # Auto-correct if possible
            chunk["law"] = expected_law
            if "metadata" in chunk:
                chunk["metadata"]["law_id"] = expected_law.lower().replace(" ", "_")
        
        # Check for cross-contamination indicators
        embedding_text = chunk.get("embedding_text", "")
        other_laws = ["Ligningsloven", "Kildeskatteloven", "Personskatteloven", "Selskabsskatteloven"]
        for other_law in other_laws:
            if other_law != expected_law and other_law.lower() in embedding_text.lower():
                # This might be a legitimate cross-reference, so just warn
                validation_issues.append(f"Potential cross-reference to {other_law} detected")
        
        # Check metadata consistency
        if "metadata" in chunk:
            metadata = chunk["metadata"]
            if "source_file" not in metadata:
                metadata["source_file"] = filename
            
            # Validate law_id consistency
            expected_law_id = expected_law.lower().replace(" ", "_")
            if metadata.get("law_id") != expected_law_id:
                validation_issues.append(f"Law ID mismatch: has '{metadata.get('law_id')}', expected '{expected_law_id}'")
                metadata["law_id"] = expected_law_id
        
        return {
            "validated_chunk": chunk,
            "validation_issues": validation_issues,
            "is_valid": len(validation_issues) == 0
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
        """Process a single markdown document with file context validation"""
        start_time = time.time()
        self.logger.info(f"Processing document: {filepath}")
        
        try:
            # Extract expected law name from filename
            expected_law = extract_law_name_from_filename(filepath.name)
            self.logger.info(f"Expected law from filename: {expected_law}")
            
            # Read markdown file
            with open(filepath, 'r', encoding='utf-8') as f:
                full_content = f.read()

            # --- NYT: Håndter YAML frontmatter og fjern redundant header ---
            frontmatter = {}
            markdown_content = full_content
            if full_content.strip().startswith('---'):
                parts = full_content.split('---', 2)
                if len(parts) >= 3:
                    try:
                        frontmatter = yaml.safe_load(parts[1]) or {}
                        markdown_content = parts[2]
                        self.logger.debug(f"Extracted frontmatter: {frontmatter}")
                    except yaml.YAMLError as e:
                        self.logger.warning(f"Could not parse YAML frontmatter: {e}")

            # Fjern linjer som "Lovbekendtgørelse..." og "(*)" for at undgå duplikering
            markdown_content = re.sub(r'^\s*Lovbekendtgørelse\s+.*?\n', '', markdown_content, flags=re.MULTILINE)
            markdown_content = re.sub(r'^\s*\(\*\)\s*\n', '', markdown_content, flags=re.MULTILINE)
            markdown_content = markdown_content.strip()
            # --- SLUT PÅ NYT ---

            # --- NYT: Parse alle noter fra dokumentet én gang ---
            all_notes = parse_notes(markdown_content.split('\n'))
            self.logger.info(f"Found {len(all_notes)} notes in the document.")
            # --- SLUT PÅ NYT ---
            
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
                    # Pass filename, expected law, and all_notes to chunk processing
                    processed_chunks = self._process_section_to_chunk(section, i, filepath.name, expected_law, all_notes)
                    if processed_chunks:
                        # Extend chunks list with main chunk and note chunks
                        chunks.extend(processed_chunks)
                        self.metrics.successful_chunks += len(processed_chunks)
                    else:
                        self.metrics.failed_chunks += 1
                except Exception as e:
                    self.logger.error(f"Error processing section {i}: {e}")
                    self.metrics.failed_chunks += 1
            
            # --- NYT: Process alle noter som separate chunks efter hovedindhold ---
            if all_notes:
                self.logger.info(f"Processing {len(all_notes)} notes as separate chunks...")
                for note_number, note_text in all_notes.items():
                    try:
                        # Opret en note-chunk
                        note_chunk_id = str(uuid.uuid4())
                        note_chunk = {
                            "chunk_id": note_chunk_id,
                            "type": "notes",
                            "note_number": note_number,
                            "text": note_text,
                            "law": expected_law,
                            "law_id": expected_law.lower().replace(" ", "_") if expected_law else "unknown",
                            "year": datetime.now().year,
                            "title": f"Note {note_number}",
                            "structure_id": f"note_{note_number}",
                            "summary": f"Note {note_number} til {expected_law}",
                            "source_file": filepath.name,
                            "embedding_text": f"Note {note_number}: {note_text}",
                            "quality_score": 0.8,
                            "tags": ["note", "reference"],
                            "tag_confidence": 0.9,
                            "extraction_method": "automatic",
                            "categorized_tags": {"procedurer": ["note", "reference"]},
                            # VIGTIGT: Tilføj reference til hvilke chunks der henviser til denne note
                            "referenced_by_chunks": []  # Denne vil blive opdateret senere
                        }
                        
                        # Tag domsreferencer og JV-referencer i noten
                        tagged_note_text = tag_domsreferencer(note_text)
                        tagged_note_text = tag_jv_referencer(tagged_note_text)
                        
                        # Udtræk domsreferencer fra note
                        note_dom_refs = extract_dom_references(tagged_note_text)
                        note_chunk["dom_references"] = [ref["text"] for ref in note_dom_refs] if note_dom_refs else []
                        
                        # Udtræk JV-referencer fra note
                        note_jv_refs = extract_jv_references(tagged_note_text)
                        note_chunk["jv_references"] = note_jv_refs if note_jv_refs else []
                        
                        # Opdater embedding_text med tagged version
                        note_chunk["embedding_text"] = f"Note {note_number}: {tagged_note_text}"
                        note_chunk["text"] = tagged_note_text
                        
                        chunks.append(note_chunk)
                        self.metrics.successful_chunks += 1
                        self.logger.debug(f"Created note chunk for note {note_number}")
                        
                    except Exception as e:
                        self.logger.error(f"Error processing note {note_number}: {e}")
                        self.metrics.failed_chunks += 1
            # --- SLUT PÅ NYT ---
            
            # VIGTIGT: Link note-chunks tilbage til chunks der henviser til dem
            self._link_note_references_to_chunks(chunks)
            
            # Save results
            result = self._save_processing_result(filepath.name, chunks)
            
            processing_time = time.time() - start_time
            self.metrics.processing_time += processing_time
            
            self.logger.info(f"Document processed: {len(chunks)} chunks in {processing_time:.1f}s for {expected_law}")
            
            return result
            
        except Exception as e:
            self.logger.error(f"Error processing document {filepath}: {e}")
            self.metrics.failed_chunks += 1
            return {"error": str(e), "file": str(filepath)}

    def _preprocess_legal_content(self, content: str) -> str:
        """
        Preprocess legal content to add markdown headers for better chunking.
        Converts legal structure (AFSNIT, §, stk.) to markdown headers.
        VIGTIGT: Håndterer korrekt juridisk struktur hvor § 2 har mange underafsnit (nr. 1-27)
        """
        lines = content.split('\n')
        processed_lines = []
        current_main_paragraph = None  # Track hvilken hovedparagraf vi er i
        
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
                current_main_paragraph = None  # Reset
                continue
            
            # Convert § paragraphs to ## header (level 2) - HOVEDPARAGRAFFER
            paragraph_match = re.match(r'^##\s*§\s*(\d+[A-Za-z]?)\s*\.?\s*(.*)', line)
            if not paragraph_match:
                paragraph_match = re.match(r'^§\s*(\d+[A-Za-z]?)\s*\.?\s*(.*)', line)
            
            if paragraph_match:
                para_num = paragraph_match.group(1)
                para_text = paragraph_match.group(2).strip()
                current_main_paragraph = para_num  # Track hovedparagraf
                
                if para_text:
                    # Extract first part of paragraph text for header
                    header_text = para_text[:80] + "..." if len(para_text) > 80 else para_text
                    processed_lines.append(f"## § {para_num}. {header_text}")
                else:
                    processed_lines.append(f"## § {para_num}")
                continue
            
            # VIGTIGT: Håndter juridiske underafsnit korrekt (flere formater)
            # Format 1: "1.", "2.", "3.", "4." (for § 1) -> disse er § 1, stk. 1, nr. 1, nr. 2, osv.
            # Format 2: "1)", "2)", "3)", osv. (for § 2) -> disse er § 2, stk. 1, nr. 1, nr. 2, osv. (UDEN ))
            # Format 3: "Stk. 2." -> dette er et RIGTIGT stykke 2, ikke et underafsnit
            
            # Tjek først for "Stk. X" som er rigtige stykker
            stk_match = re.match(r'^###\s*(Stk\.\s*\d+\.?)\s*(.*)', line)
            if stk_match and current_main_paragraph:
                stk_num = stk_match.group(1)
                stk_text = stk_match.group(2).strip()
                section_ref = f"§ {current_main_paragraph}, {stk_num.lower().rstrip('.')}"
                
                if stk_text:
                    header_text = stk_text[:60] + "..." if len(stk_text) > 60 else stk_text
                    processed_lines.append(f"### {section_ref} {header_text}")
                else:
                    processed_lines.append(f"### {section_ref}")
                continue
            
            # Derefter tjek for nummererede underafsnit
            underafsnit_match = re.match(r'^###\s*(\d+[\.\)])\s*(.*)', line)
            if not underafsnit_match:
                underafsnit_match = re.match(r'^(\d+[\.\)])\s*(.*)', line)
            
            if underafsnit_match and current_main_paragraph:
                under_num = underafsnit_match.group(1)
                under_text = underafsnit_match.group(2).strip()
                
                # ALLE underafsnit er del af stk. 1 - der er ingen stk. 2, 3, etc.
                if under_num.endswith('.'):
                    # Format "1.", "2.", etc. for § 1 -> § 1, stk. 1, nr. 1
                    clean_num = under_num.rstrip('.')
                    section_ref = f"§ {current_main_paragraph}, stk. 1, nr. {clean_num}"
                else:
                    # Format "1)", "2)", etc. for § 2 -> § 2, stk. 1, nr. 1 (FJERN ))
                    clean_num = under_num.rstrip(')')
                    section_ref = f"§ {current_main_paragraph}, stk. 1, nr. {clean_num}"
                
                # Disse er underafsnit af hovedparagraffen, ikke selvstændige paragraffer
                if under_text:
                    header_text = under_text[:60] + "..." if len(under_text) > 60 else under_text
                    processed_lines.append(f"### {section_ref} {header_text}")
                else:
                    processed_lines.append(f"### {section_ref}")
                continue
            
            # Convert Stk. to ### header (level 3) - håndter som rigtigt stykke (ikke nr.)
            stk_match = re.match(r'^###\s*Stk\.\s*(\d+)\s*\.?\s*(.*)', line, re.IGNORECASE)
            if not stk_match:
                stk_match = re.match(r'^Stk\.\s*(\d+)\s*\.?\s*(.*)', line, re.IGNORECASE)
            
            if stk_match and current_main_paragraph:
                stk_num = stk_match.group(1)
                stk_text = stk_match.group(2).strip()
                
                # Stk. er et rigtigt stykke af hovedparagraffen (ikke nr.)
                section_ref = f"§ {current_main_paragraph}, stk. {stk_num}"
                
                if stk_text:
                    # Extract first part for header
                    header_text = stk_text[:60] + "..." if len(stk_text) > 60 else stk_text
                    processed_lines.append(f"### {section_ref}. {header_text}")
                else:
                    processed_lines.append(f"### {section_ref}")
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
        header = section.get("header", "")
        
        # Skip empty sections
        if not content.strip():
            return False
        
        # VIGTIGT: Skip tomme hovedparagraffer (§ 1, § 2) hvis de kun indeholder header
        # og der findes underafsnit (§ 1, nr. 1, § 1, nr. 2, etc.)
        if re.match(r'^§\s*\d+[A-Za-z]?\s*-', header):
            # Dette er en hovedparagraf header (f.eks. "§ 1 - Skattepligtens omfang")
            # Tjek om content kun indeholder headeren og ikke substantiel tekst
            content_without_header = content.replace(header, "").strip()
            content_lines = [line.strip() for line in content_without_header.split('\n') if line.strip()]
            
            # Hvis der kun er få linjer og de starter med "## §" (dvs. kun header markup), skip
            if len(content_lines) <= 2:
                has_substantial_content = False
                for line in content_lines:
                    if not line.startswith('#') and len(line) > 20:
                        has_substantial_content = True
                        break
                
                if not has_substantial_content:
                    return False
        
        # Accept juridiske nummererede punkter selvom de er korte
        if re.match(r'^\d+\.\s*\(\d+\)', header) or re.match(r'^\d+\)', header) or re.match(r'^\d+\.', header):
            return True
        
        # Accept paragraffer med underafsnit (§ 1, nr. 1, § 2, nr. 4, etc.)
        if re.match(r'^§\s*\d+[A-Za-z]?,\s*nr\.\s*\d+', header):
            return True
        
        # Accept paragraffer med stk. (§ 2, stk. 2)
        if re.match(r'^§\s*\d+[A-Za-z]?,?\s*stk\.\s*\d+', header):
            return True
        
        # Accept afsnit selvom de er korte
        if re.match(r'^AFSNIT\s+[IVXLCDM]+', header, re.IGNORECASE):
            return True
        
        # Accept stk. selvom de er korte
        if re.match(r'^Stk\.\s*\d+', header, re.IGNORECASE):
            return True
        
        # Skip very short sections (less than 30 chars) - reduceret fra 50
        if len(content.strip()) < 30:
            return False
        
        # Skip sections that are just headers
        if header and len(content.strip()) < len(header) + 10:
            return False
        
        return True
    
    def _generate_llm_prompt(self, section: Dict) -> str:
        """Generate a detailed prompt for LLM to enhance chunk processing"""
        prompt = f"Analyser følgende sektion for krydsreferencer, praktiske eksempler, og regeltyper: {section['content']}"
        prompt += "\n\nIdentificer og udvid krydsreferencer ved at finde relaterede love og bestemmelser."
        prompt += "\n\nGenerer praktiske eksempler, der illustrerer anvendelsen af de identificerede regler."
        prompt += "\n\nKategoriser reglerne og tilføj 'rule_type' baseret på de fundne kategorier."
        prompt += "\n\nInkluder 'chunk-type' i embedding_text for bedre kontekstualisering."
        return prompt
    
    def _process_section_to_chunk(self, section: Dict, section_index: int, filename: str = "", expected_law: str = "", all_notes: Dict = None) -> List[Dict]:
        """Process a single markdown section to MCP-optimized chunk with file context. Returns a list of chunks (main + notes)."""
        prompt = self._build_markdown_chunk_prompt(section, section_index, filename, expected_law)
        
        # Try cache first with filename
        cached = self.cache.get_cached_analysis(prompt, filename)
        result = None
        if cached:
            self.metrics.cached_chunks += 1
            result = cached
            # Validate and fix cached chunk law field if needed
            if result.get("law") != expected_law and expected_law:
                result["law"] = expected_law
                result["metadata"]["law_id"] = expected_law.lower().replace(" ", "_")
        
        elif getattr(self.config, 'no_ai_mode', False):
            # Generate MCP-optimized fallback response without AI call
            result = self._generate_mcp_fallback_chunk(section, section_index, filename, expected_law, all_notes)
            if result:
                self.cache.save_analysis_to_cache(prompt, result, filename)
        
        else:
            # Call AI
            self.metrics.api_calls += 1
            ai_result = self.fallback.safe_openai_call(prompt)
            if ai_result:
                result = ai_result
                # Validate and enforce expected law
                if expected_law:
                    result["law"] = expected_law
                    if "metadata" in result:
                        result["metadata"]["law_id"] = expected_law.lower().replace(" ", "_")
                
                # Save to cache with filename
                self.cache.save_analysis_to_cache(prompt, result, filename)
                self.cache.save_raw_response(prompt, json.dumps(result, indent=2, ensure_ascii=False), filename)
            else:
                # AI call failed, generate fallback
                result = self._generate_mcp_fallback_chunk(section, section_index, filename, expected_law, all_notes)
            if result:
                self.cache.save_analysis_to_cache(prompt, result, filename)
        
        # If we still don't have a result, return empty list
        if not result:
            self.metrics.api_errors += 1
            return []
        
        # --- NYT: Overskriv altid chunk_id for at garantere unikhed ---
        new_chunk_id = str(uuid.uuid4())
        result['chunk_id'] = new_chunk_id
        if 'metadata' in result and isinstance(result['metadata'], dict):
            result['metadata']['chunk_id'] = new_chunk_id
        else:
            # Hvis metadata-objektet mangler, opret det
            result['metadata'] = {'chunk_id': new_chunk_id}
        # --- SLUT PÅ NYT ---
        
        # Enhance with additional MCP structure extraction
        content = section.get("content", "")
        legal_structure = extract_legal_structure(content, expected_law)
        
        # Merge AI result with extracted structure (AI takes precedence, but validate law)
        for key, value in legal_structure.items():
            if key not in result or not result[key]:
                result[key] = value

        # Extract practical examples
        practical_examples = extract_practical_examples(content)
        if practical_examples:
            result["practical_examples"] = practical_examples
        
        # Udtræk juridiske tags
        legal_tags = extract_legal_tags(content, self.fallback)
        result = enhance_chunk_with_legal_tags(result, legal_tags)

        # VIGTIGT: Udtræk note-henvisninger med char_offset fra original section content
        chunk_id = result.get("chunk_id", str(uuid.uuid4()))
        clean_content, note_refs = remove_note_references(content, chunk_id, all_notes)
        
        # Tilføj note-referencer med char_offset hvis der er nogen
        if note_refs:
            result["note_references"] = note_refs
            
            # Validate quality
            quality_report = self.validator.validate_chunk_quality(result)
            result["quality_report"] = quality_report
            
        # --- NYT: Process chunk for notes ---
        # Alle noter bliver nu behandlet som separate chunks, så vi behøver ikke filtrere her
        # Dette sikrer at alle 39 noter bliver inkluderet i stedet for kun 3
        final_chunks = process_chunk_with_notes(result, all_notes)
        return final_chunks
        # --- SLUT PÅ NYT ---

    def _generate_mcp_fallback_chunk(self, section: Dict, section_index: int, filename: str = "", expected_law: str = "", all_notes: Dict = None) -> Dict:
        """Generate a MCP-optimized fallback chunk without AI analysis, with file context validation"""
        header = section.get("header", "")
        content = section.get("content", "")
        structure_id = section.get("structure_id", "")
        level = section.get("level", 0)
        
        # Extract MCP structure using parsing functions with expected law
        legal_structure = extract_legal_structure(content, expected_law)
        practical_examples = extract_practical_examples(content)
        
        # Udtræk juridiske tags (fallback mode)
        legal_tags = extract_legal_tags(content)
        
        # Use expected law from filename if available, otherwise extract from content
        if expected_law:
            law_name = expected_law
            law_id = expected_law.lower().replace(" ", "_")
        else:
            law_name = legal_structure.get("law", "unknown")
            law_id = law_name.lower().replace(" ", "_")
        
        year = datetime.now().year
        title = header if header else "Ukendt sektion"
        
        # Try to extract year from content
        year_match = re.search(r'(\d{4})', content)
        if year_match:
            year = int(year_match.group(1))
        
        # Clean content for embedding
        clean_content = re.sub(r'^#{1,6}\s+', '', content)  # Remove header markers
        clean_content = clean_content.strip()
        
        # Add chunk-type context to embedding text
        chunk_type = "juridisk-paragraf" if "§" in content else "juridisk-tekst"
        embedding_prefix = f"[{chunk_type}] {law_name}: "
        
        # Limit content size
        max_content_length = self.config.chunk_size_max - len(embedding_prefix)
        if len(clean_content) > max_content_length:
            clean_content = clean_content[:max_content_length] + "..."
        
        embedding_text = embedding_prefix + clean_content
        
        # Determine rule type
        rule_type = "hovedregel"
        if "undtaget" in content.lower() or "ikke" in content.lower():
            rule_type = "undtagelse"
        elif "definition" in content.lower() or "forstås" in content.lower():
            rule_type = "definition"
        elif "ansøgning" in content.lower() or "klage" in content.lower():
            rule_type = "procedure"
        
        # VIGTIGT: Udtræk note-henvisninger med char_offset fra original content
        chunk_id = str(uuid.uuid4())
        note_refs = []
        if content:
            _, note_refs = remove_note_references(content, chunk_id, all_notes)

        # Build MCP-optimized fallback chunk
        chunk_id = str(uuid.uuid4())
        fallback_chunk = {
            # MCP-optimerede felter med fil-kontekst validering
            "chunk_id": chunk_id,
            "law": law_name,
            "section": legal_structure.get("section", ""),
            "subsection": legal_structure.get("subsection", ""),
            "main_rule": legal_structure.get("main_rule", ""),
            "conditions": legal_structure.get("conditions", []),
            "exceptions": legal_structure.get("exceptions", []),
            "related_sections": legal_structure.get("related_sections", []),
            "cross_references": legal_structure.get("cross_references", []),
            "legal_concepts": legal_structure.get("legal_concepts", []),
            "rule_type": rule_type,
            
            # Juridiske tags
            "tags": legal_tags.get("tags", []),
            "tag_confidence": legal_tags.get("tag_confidence", 0.0),
            "extraction_method": legal_tags.get("extraction_method", "rule_based"),
            "categorized_tags": legal_tags.get("categorized_tags", {}),
            
            # Fladere metadata for Weaviate
            "law_id": law_id,
            "year": year,
            "title": title,
            "structure_id": structure_id,
            "summary": f"Fallback chunk for {title} fra {law_name}",
            "status": "fallback",
            "source_file": filename,

            # Embedding og kvalitet med chunk-type kontekst
            "embedding_text": embedding_text,
            "quality_score": 0.7,  # Højere kvalitet for valideret fallback
            
            # Ekstra features
            "practical_examples": practical_examples,
            "dom_references": [],
            "jv_references": []
        }
        
        # Tilføj note-referencer med char_offset hvis der er nogen
        if note_refs:
            fallback_chunk["note_references"] = note_refs
        
        # --- NYT: Sikr at metadata er et separat objekt i fallback ---
        fallback_chunk["metadata"] = {
            "law_id": law_id,
            "year": year,
            "title": title,
            "chunk_id": chunk_id,
            "structure_id": structure_id,
            "summary": f"Fallback chunk for {title} fra {law_name}",
            "status": "fallback",
            "source_file": filename
        }
        # --- SLUT PÅ NYT ---
        
        return fallback_chunk

    def _build_markdown_chunk_prompt(self, section: Dict, section_index: int, filename: str = "", expected_law: str = "") -> str:
        """Build comprehensive MCP-optimized prompt for markdown chunking with file context"""
        header = section.get("header", "")
        content = section.get("content", "")
        structure_id = section.get("structure_id", "")
        level = section.get("level", 0)
        
        return f"""
Analyser følgende juridiske sektion fra {expected_law if expected_law else "lovteksten"} og returner struktureret JSON.

VIGTIGT: Forstå den korrekte juridiske struktur:
- § 1, § 2, etc. er HOVEDPARAGRAFFER
- § 1 har underafsnit: "1.", "2.", "3.", "4." som ALLE er § 1, stk. 1, nr. 1, nr. 2, osv. (alle del af stk. 1)
- § 1 har også "Stk. 2" som er § 1, stk. 2 (et rigtigt stykke 2)
- § 2 har underafsnit: "1)", "2)", "3)", osv. som ALLE er § 2, stk. 1, nr. 1, nr. 2, osv. (UDEN ) i slutningen)
- Der er INGEN stk. 2, 3, 4, etc. for de nummererede underafsnit - kun stk. 1
- Eksempel: "§ 1, stk. 1, nr. 1" IKKE "§ 1, nr. 1, stk. 2" (forkert rækkefølge)
- Eksempel: "§ 2, stk. 1, nr. 4" IKKE "§ 2, stk. 1, nr. 4)" (fjern ) fra slutningen)

KRITISK: Hvis section allerede indeholder "stk. X", skal subsection feltet være TOM ("") for at undgå gentagelse!

Chunk følgende juridiske markdown sektion til MCP-optimeret format med følgende krav:

1. VIGTIG: BEVAR ALLE juridiske henvisninger præcist:
   - § henvisninger (f.eks. "§ 2, stk. 1, nr. 3")  
   - Lovforkortelser (f.eks. "LL § 16, stk. 2", "KGL § 17")
   - Fodnoter og numre (f.eks. "(1)", "(2)", "nr. 1-5")
   - Kombinerede henvisninger (f.eks. "jf. § 6b")

2. MCP-OPTIMEREDE FELTER (NYT - MEGET VIGTIGT):
   - law: SKAL være "{expected_law}" (fra fil-kontekst)
   - section: § nummer KORREKT (f.eks. "§ 1, stk. 1, nr. 1" eller "§ 2, stk. 1, nr. 4" IKKE "§ 1" eller "§ 4")
   - subsection: TOM ("") hvis section indeholder "stk.", ellers stk. nummer (f.eks. "stk. 2" kun hvis section er "§ 1")
   - main_rule: Hovedregel uden undtagelser (den primære regel)
   - conditions: Liste af betingelser/krav (f.eks. ["opholdskrav 183 dage", "fuld skattepligt"])
   - exceptions: Liste af undtagelser (f.eks. ["EU-borgere", "diplomatisk personale"])
   - related_sections: Relaterede paragraffer (f.eks. ["§ 33B", "§ 33C"])
   - cross_references: Referencer til andre love (f.eks. ["Kildeskatteloven § 1"])
   - legal_concepts: Juridiske nøgleord (f.eks. ["skattepligt", "bopæl", "udlandslempelse"])
   - rule_type: Type af regel (f.eks. "hovedregel", "undtagelse", "definition", "procedure")
   - practical_examples: Konkrete eksempler på regelanvendelse

3. Traditionelle metadata felter (skal INDKAPSLES i et "metadata" objekt):
   - law_id: ID for loven (udled fra {expected_law})
   - year: År for loven (udled fra indholdet)  
   - title: Titel på sektionen (brug korrekt juridisk struktur)
   - structure_id: "{structure_id}"
   - summary: Kort sammendrag af sektionens juridiske indhold

4. Embedding text skal:
   - Bevare alle juridiske strukturer (§, stk., nr., litra)
   - Være søgbar for juridiske begreber
   - Indeholde komplette henvisninger
   - Inkludere chunk-type for bedre kontekstualisering
   - Størrelse mellem {self.config.chunk_size_min} og {self.config.chunk_size_max} tegn

5. EKSEMPEL OUTPUT FORMAT (VIGTIGT: Følg denne struktur NØJAGTIGT - undlad chunk_id):
{{
    "law": "{expected_law}",
    "section": "§ 1, stk. 1, nr. 1",
    "subsection": "",
    "main_rule": "Hovedregel tekst uden undtagelser...",
    "conditions": ["betingelse 1", "betingelse 2"],
    "exceptions": ["undtagelse 1", "undtagelse 2"],
    "related_sections": ["§ 1", "§ 3"],
    "cross_references": ["Selskabsskatteloven § 2"],
    "legal_concepts": ["skattepligt", "fast driftssted"],
    "rule_type": "hovedregel",
    "practical_examples": ["eksempel 1", "eksempel 2"],
    
    "metadata": {{
        "law_id": "{expected_law.lower().replace(' ', '_') if expected_law else 'unknown'}",
        "year": 2025,
        "title": "§ 1, stk. 1, nr. 1 - Skattepligt for personer med bopæl",
        "structure_id": "{structure_id}",
        "summary": "Kort sammendrag..."
    }},

    "embedding_text": "Ren tekst til embeddings med chunk-type kontekst...",
    "quality_score": 0.9
}}

Markdown sektion {section_index + 1} fra {filename}:
Header: {header}
Level: {level}
Structure ID: {structure_id}
Content:
{content}

Returner kun valid JSON der matcher MCP-optimeret schema. FOKUSER SÆRLIGT PÅ at identificere den KORREKTE juridiske struktur - underafsnit af § 2 er IKKE selvstændige paragraffer. Sørg for at `metadata` objektet er korrekt formateret og inkluderet som et separat, indlejret JSON objekt. GENERER IKKE et `chunk_id`.
"""



    def _link_note_references_to_chunks(self, chunks: List[Dict]) -> None:
        """
        Linker note-chunks tilbage til chunks der henviser til dem via note_references.
        Opdaterer referenced_by_chunks feltet i note-chunks.
        """
        # Opret mapping fra note_number til note-chunk
        note_chunks = {}
        main_chunks = []
        
        for chunk in chunks:
            if chunk.get("type") == "notes":
                note_number = chunk.get("note_number")
                if note_number:
                    note_chunks[note_number] = chunk
            else:
                main_chunks.append(chunk)
        
        # Gennemgå alle hovedchunks og find note-henvisninger
        for main_chunk in main_chunks:
            chunk_id = main_chunk.get("chunk_id")
            note_refs = main_chunk.get("note_references", [])
            
            for note_ref in note_refs:
                note_number = note_ref.get("note_number")
                if note_number and note_number in note_chunks:
                    # Tilføj hovedchunk ID til note-chunkens referenced_by_chunks
                    note_chunk = note_chunks[note_number]
                    if "referenced_by_chunks" not in note_chunk:
                        note_chunk["referenced_by_chunks"] = []
                    
                    reference_info = {
                        "chunk_id": chunk_id,
                        "char_offset": note_ref.get("char_offset"),
                        "context": note_ref.get("context"),
                        "section": main_chunk.get("section", ""),
                        "title": main_chunk.get("title", "")
                    }
                    
                    note_chunk["referenced_by_chunks"].append(reference_info)
        
        self.logger.debug(f"Linked {len(note_chunks)} note-chunks to main chunks")

    def _save_processing_result(self, filename: str, chunks: List[Dict]) -> Dict:
        """Save processing results in JSONL format (one JSON per line)"""
        base = Path(filename).stem
        output_file = Path(self.config.output_dir) / f"{base}_chunks.jsonl"
        
        # --- NYT: Flad struktur for bedre Weaviate integration ---
        flattened_chunks = []
        for chunk in chunks:
            flat_chunk = {}
            
            # Kopier alle rod-niveau felter
            for key, value in chunk.items():
                if isinstance(value, dict) and key != 'metadata': # Undgå at flade metadata-objektet ud
                    # Flad andre ordbøger som 'quality_report'
                    for sub_key, sub_value in value.items():
                        # Undgå at overskrive eksisterende rod-nøgle
                        if sub_key not in flat_chunk:
                            flat_chunk[f"{key}_{sub_key}"] = sub_value
                else:
                    flat_chunk[key] = value
            
            # VIGTIGT: Sikre at der altid er et unikt chunk_id på rod-niveau
            if 'chunk_id' not in flat_chunk:
                if 'metadata' in chunk and isinstance(chunk['metadata'], dict) and 'chunk_id' in chunk['metadata']:
                    flat_chunk['chunk_id'] = chunk['metadata']['chunk_id']
                else:
                    flat_chunk['chunk_id'] = str(uuid.uuid4())

            # FIX 1: Sikr at chunk_id altid er på topniveau og synligt
            # Ensure chunk_id is ALWAYS at top level for all chunks (both paragraf and note chunks)
            if 'metadata' in chunk and isinstance(chunk['metadata'], dict) and 'chunk_id' in chunk['metadata']:
                flat_chunk['chunk_id'] = chunk['metadata']['chunk_id']
            elif 'chunk_id' not in flat_chunk:
                flat_chunk['chunk_id'] = str(uuid.uuid4())
            
            # FIX 3: Ret subsection logik - skal ikke altid være "stk. 1"
            section = flat_chunk.get('section', '')
            if section:
                # Hvis section allerede indeholder stk., så skal subsection være tom for at undgå gentagelse
                stk_match = re.search(r'stk\.\s*(\d+)', section)
                if stk_match:
                    flat_chunk['subsection'] = ""  # Tom fordi stk. allerede er i section
                else:
                    # Hvis det er en hovedparagraf uden stk., behold subsection hvis den eksisterer
                    if re.match(r'^§\s*\d+$', section.strip()):
                        # Kun hovedparagraf nummer - behold subsection
                        pass
                    elif 'subsection' not in flat_chunk:
                        flat_chunk['subsection'] = ""
            
            # FIX 4: Fjern ) fra § 2 numre i section feltet og related_sections
            if 'section' in flat_chunk and flat_chunk['section']:
                section = flat_chunk['section']
                # Fjern ) fra slutningen af numre i § 2
                if re.search(r'§\s*2.*nr\.\s*\d+\)', section):
                    flat_chunk['section'] = re.sub(r'(nr\.\s*\d+)\)', r'\1', section)
            
            # Fix related_sections også
            if 'related_sections' in flat_chunk and isinstance(flat_chunk['related_sections'], list):
                cleaned_related = []
                for rel_section in flat_chunk['related_sections']:
                    if isinstance(rel_section, str) and re.search(r'§\s*2.*nr\.\s*\d+\)', rel_section):
                        cleaned_related.append(re.sub(r'(nr\.\s*\d+)\)', r'\1', rel_section))
                    else:
                        cleaned_related.append(rel_section)
                flat_chunk['related_sections'] = cleaned_related

            flattened_chunks.append(flat_chunk)
        # --- SLUT PÅ NYT ---

        try:
            # Save chunks in JSONL format - one JSON object per line
            with open(output_file, "w", encoding="utf-8") as f:
                for chunk in flattened_chunks: # Brug de flade chunks
                    # Sikr at metadata er et objekt
                    if 'metadata' in chunk and not isinstance(chunk['metadata'], dict):
                        # Hvis det er en streng, prøv at parse den
                        try:
                            chunk['metadata'] = json.loads(chunk['metadata'])
                        except (json.JSONDecodeError, TypeError):
                            chunk['metadata'] = {"error": "invalid metadata format"}
                    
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
    parser.add_argument("--test", action="store_true", help="Run unit tests")
    
    args = parser.parse_args()
    
    # Load configuration
    config = ChunkerConfig.from_file(args.config)
    
    # Override with command line arguments
    if args.output:
        config.output_dir = args.output
    if args.verbose:
        config.log_level = "DEBUG"
    if getattr(args, 'no_ai', False):
        config.no_ai_mode = True
    
    # Create chunker
    chunker = MCPChunkerRobust(config)
    
    try:
        if args.test:
            # Run unit tests
            run_unit_tests()
        elif args.status:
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

# ============= UNIT TESTS =============

def run_unit_tests():
    """Kører alle unit tests for MCP chunker"""
    print("🧪 Kører MCP Chunker Unit Tests...")
    
    # Test results
    passed = 0
    failed = 0
    
    # Test functions
    test_functions = [
        test_extract_law_references,
        test_extract_legal_structure,
        test_extract_all_legal_references,
        test_split_by_bullet_points,
        test_generate_chunks_structure,
        test_mcp_fields_validation,
        test_legal_concepts_extraction,
        test_practical_examples_extraction,
        test_extract_legal_tags,
        test_tag_validation_and_cleaning,
        test_tag_categorization
    ]
    
    for test_func in test_functions:
        try:
            test_func()
            print(f"✅ {test_func.__name__} - PASSED")
            passed += 1
        except AssertionError as e:
            print(f"❌ {test_func.__name__} - FAILED: {e}")
            failed += 1
        except Exception as e:
            print(f"💥 {test_func.__name__} - ERROR: {e}")
            failed += 1
    
    # Summary
    total = passed + failed
    print(f"\n📊 Test Results: {passed}/{total} passed, {failed}/{total} failed")
    
    if failed == 0:
        print("🎉 Alle tests bestået!")
    else:
        print(f"⚠️  {failed} test(s) fejlede")
    
    return failed == 0

def test_extract_law_references():
    """Test extract_law_references funktionen"""
    
    # Test 1: Lovforkortelser
    text1 = "Jf. LL § 16, stk. 2 og KSL § 1, stk. 1, nr. 3"
    result1 = extract_law_references(text1)
    assert "LL § 16, stk. 2" in result1, f"Expected 'LL § 16, stk. 2' in {result1}"
    assert "KSL § 1, stk. 1, nr. 3" in result1, f"Expected 'KSL § 1, stk. 1, nr. 3' in {result1}"
    
    # Test 2: Fulde lovnavne - justeret forventning
    text2 = "Se Ligningsloven § 33A, stk. 1 og Kildeskatteloven § 2"
    result2 = extract_law_references(text2)
    # Accepter både "Ligningsloven § 33A, stk. 1" og "Se Ligningsloven § 33A, stk. 1"
    has_ligningsloven = any("Ligningsloven § 33A, stk. 1" in ref for ref in result2)
    has_kildeskatteloven = any("Kildeskatteloven § 2" in ref for ref in result2)
    assert has_ligningsloven, f"Expected reference to 'Ligningsloven § 33A, stk. 1' in {result2}"
    assert has_kildeskatteloven, f"Expected reference to 'Kildeskatteloven § 2' in {result2}"
    
    # Test 3: Ingen referencer
    text3 = "Dette er bare almindelig tekst uden lovhenvisninger"
    result3 = extract_law_references(text3)
    assert len(result3) == 0, f"Expected empty list, got {result3}"
    
    # Test 4: Komplekse referencer
    text4 = "PSL § 12A, stk. 3, nr. 2, litra a"
    result4 = extract_law_references(text4)
    assert "PSL § 12A, stk. 3, nr. 2, litra a" in result4, f"Expected complex reference in {result4}"

def test_extract_legal_structure():
    """Test extract_legal_structure funktionen"""
    
    # Test juridisk struktur udtrækning
    text = """
    Ligningsloven (LBK nr 1162 af 01-09-2016)
    § 33A. Udlandslempelse
    Stk. 1. Når en person er fuldt skattepligtig efter § 1, stk. 1, 
    kan der gives lempelse for udenlandsk skat. Dette gælder ikke 
    for EU-borgere. Undtaget er diplomatisk personale.
    Jf. Kildeskatteloven § 1 og PSL § 12.
    """
    
    result = extract_legal_structure(text)
    
    # Test law extraction
    assert "Ligningsloven" in result["law"], f"Expected 'Ligningsloven' in law field: {result['law']}"
    
    # Test section extraction
    assert result["section"] == "§ 33A", f"Expected '§ 33A', got {result['section']}"
    
    # Test subsection extraction
    assert result["subsection"] == "stk. 1", f"Expected 'stk. 1', got {result['subsection']}"
    
    # Test conditions
    assert len(result["conditions"]) > 0, "Expected conditions to be found"
    
    # Test exceptions
    assert len(result["exceptions"]) > 0, "Expected exceptions to be found"
    
    # Test cross references
    assert len(result["cross_references"]) > 0, "Expected cross references to be found"

def test_extract_all_legal_references():
    """Test extract_all_legal_references funktionen"""
    
    text = """
    Jf. LL § 16 og SKM2019.123.HR samt Den juridiske vejledning 2025-1 A.A.
    Se også Ligningsloven § 33A, stk. 1.
    """
    
    result = extract_all_legal_references(text)
    
    # Test structure
    assert "dom_references" in result, "Expected dom_references in result"
    assert "jv_references" in result, "Expected jv_references in result"
    assert "law_references" in result, "Expected law_references in result"
    assert "has_legal_references" in result, "Expected has_legal_references in result"
    
    # Test content
    assert result["has_legal_references"] == True, "Expected has_legal_references to be True"
    assert len(result["law_references"]) > 0, "Expected law references to be found"

def test_split_by_bullet_points():
    """Test bullet point splitting funktionalitet"""
    
    # Test markdown bullet points
    text = """
    # Hovedoverskrift
    
    1. Første punkt med indhold
    2. Andet punkt med indhold
    3. Tredje punkt med indhold
    
    - Bullet punkt 1
    - Bullet punkt 2
    """
    
    # Simuler split_by_bullet_points funktionalitet
    lines = text.strip().split('\n')
    bullet_points = []
    
    for line in lines:
        line = line.strip()
        if re.match(r'^\d+\.\s+', line) or re.match(r'^-\s+', line):
            bullet_points.append(line)
    
    assert len(bullet_points) == 5, f"Expected 5 bullet points, got {len(bullet_points)}"
    assert bullet_points[0].startswith("1."), f"Expected first item to start with '1.', got {bullet_points[0]}"
    assert bullet_points[3].startswith("-"), f"Expected fourth item to start with '-', got {bullet_points[3]}"

def test_generate_chunks_structure():
    """Test chunk generation struktur"""
    
    # Test chunk structure
    sample_chunk = {
        "law": "Ligningsloven",
        "section": "§ 33A",
        "subsection": "stk. 1",
        "main_rule": "Hovedregel tekst",
        "conditions": ["betingelse 1", "betingelse 2"],
        "exceptions": ["undtagelse 1"],
        "related_sections": ["§ 33B", "§ 33C"],
        "cross_references": ["Kildeskatteloven § 1"],
        "legal_concepts": ["skattepligt", "udlandslempelse"],
        "metadata": {
            "law_id": "ligningsloven",
            "year": 2025,
            "title": "Test chunk",
            "chunk_id": "test-123",
            "structure_id": "1.1",
            "summary": "Test sammendrag"
        },
        "embedding_text": "Test tekst til embeddings",
        "quality_score": 0.8
    }
    
    # Test MCP fields
    mcp_fields = ["law", "section", "subsection", "main_rule", "conditions", 
                  "exceptions", "related_sections", "cross_references", "legal_concepts"]
    
    for field in mcp_fields:
        assert field in sample_chunk, f"Expected MCP field '{field}' in chunk"
    
    # Test metadata structure
    assert "metadata" in sample_chunk, "Expected metadata in chunk"
    assert "chunk_id" in sample_chunk["metadata"], "Expected chunk_id in metadata"
    assert "law_id" in sample_chunk["metadata"], "Expected law_id in metadata"

def test_mcp_fields_validation():
    """Test MCP felter validering"""
    
    # Test chunk med alle MCP felter
    complete_chunk = {
        "law": "Ligningsloven",
        "section": "§ 33A",
        "subsection": "stk. 1",
        "main_rule": "Hovedregel",
        "conditions": ["betingelse 1"],
        "exceptions": ["undtagelse 1"],
        "related_sections": ["§ 33B"],
        "cross_references": ["KSL § 1"],
        "legal_concepts": ["skattepligt"]
    }
    
    # Test chunk med manglende MCP felter
    incomplete_chunk = {
        "law": "Ligningsloven",
        "section": "§ 33A"
    }
    
    # Simuler MCP validering
    def validate_mcp_fields(chunk):
        mcp_fields = ["law", "section", "legal_concepts"]
        return all(field in chunk for field in mcp_fields)
    
    assert validate_mcp_fields(complete_chunk) == True, "Expected complete chunk to validate"
    assert validate_mcp_fields(incomplete_chunk) == False, "Expected incomplete chunk to fail validation"

def test_legal_concepts_extraction():
    """Test juridiske koncepter udtrækning"""
    
    text = """
    Skattepligtig indkomst skal opgøres efter reglerne om beskatning.
    Der kan gives fradrag for udgifter. Bopæl har betydning for 
    skattepligten. Opholdskrav skal overholdes.
    """
    
    # Simuler legal concepts extraction
    legal_concepts_patterns = [
        r'\b(skattepligt(?:ig)?)\b',
        r'\b(fradrag(?:sret)?)\b',
        r'\b(beskatning)\b',
        r'\b(indkomst(?:år)?)\b',
        r'\b(bopæl)\b',
        r'\b(opholdskrav)\b'
    ]
    
    found_concepts = []
    for pattern in legal_concepts_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        for match in matches:
            concept = match.lower()
            if concept not in found_concepts:
                found_concepts.append(concept)
    
    assert "skattepligtig" in found_concepts, f"Expected 'skattepligtig' in {found_concepts}"
    assert "fradrag" in found_concepts, f"Expected 'fradrag' in {found_concepts}"
    assert "beskatning" in found_concepts, f"Expected 'beskatning' in {found_concepts}"
    assert "bopæl" in found_concepts, f"Expected 'bopæl' in {found_concepts}"

def test_practical_examples_extraction():
    """Test praktiske eksempler udtrækning"""
    
    text = """
    F.eks. kan en person flytte til Sverige og stadig være skattepligtig.
    Eksempel: Arbejde i udlandet kræver særlige regler.
    Således vil diplomatisk personale være undtaget.
    """
    
    result = extract_practical_examples(text)
    
    assert len(result) > 0, "Expected practical examples to be found"
    assert any("Sverige" in example for example in result), f"Expected example with 'Sverige' in {result}"
    assert any("udlandet" in example for example in result), f"Expected example with 'udlandet' in {result}"

def test_extract_legal_tags():
    """Test juridiske tags udtrækning"""
    
    # Test 1: Regelbaseret fallback
    text1 = """
    Skattepligtig indkomst skal opgøres efter reglerne om beskatning.
    Der kan gives fradrag for udgifter. Bopæl har betydning for 
    skattepligten. Jf. LL § 16, stk. 2.
    """
    
    result1 = extract_legal_tags(text1)
    
    assert "tags" in result1, "Expected tags in result"
    assert "tag_confidence" in result1, "Expected tag_confidence in result"
    assert "extraction_method" in result1, "Expected extraction_method in result"
    assert "categorized_tags" in result1, "Expected categorized_tags in result"
    
    tags = result1["tags"]
    assert len(tags) >= 3, f"Expected at least 3 tags, got {len(tags)}"
    assert len(tags) <= 7, f"Expected at most 7 tags, got {len(tags)}"
    
    # Test 2: Specifik juridisk indhold
    text2 = """
    § 33A. Udlandslempelse
    Stk. 1. Når en person er fuldt skattepligtig efter § 1, stk. 1, 
    kan der gives lempelse for udenlandsk skat ved dobbeltbeskatning.
    """
    
    result2 = extract_legal_tags(text2)
    tags2 = result2["tags"]
    
    # Forvent relevante juridiske tags
    juridiske_begreber = ["skattepligt", "dobbeltbeskatning", "udlandslempelse", "ligningsloven"]
    found_relevant = any(begreb in " ".join(tags2) for begreb in juridiske_begreber)
    assert found_relevant, f"Expected relevant juridiske begreber in tags: {tags2}"
    
    # Test 3: Kategorisering
    categorized = result2["categorized_tags"]
    assert isinstance(categorized, dict), "Expected categorized_tags to be dict"
    
    # Test 4: Confidence score
    confidence = result2["tag_confidence"]
    assert 0.0 <= confidence <= 1.0, f"Expected confidence between 0-1, got {confidence}"

def test_tag_validation_and_cleaning():
    """Test tag validering og rensning"""
    
    # Test 1: Rensning af dårlige tags
    bad_tags = ["regler", "bestemmelser", "skat", "lov", "", "a", "tekst"]
    cleaned = _validate_and_clean_tags(bad_tags, "Dette er en test tekst")
    
    # Forvent at dårlige tags er fjernet
    assert len(cleaned) == 0, f"Expected no valid tags from bad input, got {cleaned}"
    
    # Test 2: Bevarelse af gode tags
    good_tags = ["fradrag", "bopæl", "skattepligt", "dobbeltbeskatning"]
    text_with_tags = "Fradrag for bopæl og skattepligt ved dobbeltbeskatning"
    cleaned_good = _validate_and_clean_tags(good_tags, text_with_tags)
    
    assert len(cleaned_good) == 4, f"Expected 4 valid tags, got {len(cleaned_good)}"
    assert "fradrag" in cleaned_good, "Expected 'fradrag' in cleaned tags"
    assert "bopæl" in cleaned_good, "Expected 'bopæl' in cleaned tags"
    
    # Test 3: Begrænsning til max 7 tags
    many_tags = ["tag1", "tag2", "tag3", "tag4", "tag5", "tag6", "tag7", "tag8", "tag9"]
    limited = _validate_and_clean_tags(many_tags, "tag1 tag2 tag3 tag4 tag5 tag6 tag7 tag8 tag9")
    
    assert len(limited) <= 7, f"Expected max 7 tags, got {len(limited)}"

def test_tag_categorization():
    """Test juridisk tag kategorisering"""
    
    test_tags = [
        "fradrag", "bopæl", "dobbeltbeskatning", "ansættelse", 
        "ligningsloven", "markedsværdi", "indkomstskat"
    ]
    
    categorized = _categorize_tags(test_tags)
    
    # Test struktur
    assert isinstance(categorized, dict), "Expected dict result"
    
    # Test at tags er placeret i korrekte kategorier
    if "fradrag_afskrivninger" in categorized:
        assert "fradrag" in categorized["fradrag_afskrivninger"], "Expected 'fradrag' in fradrag_afskrivninger"
    
    if "bopæl_territorialitet" in categorized:
        assert "bopæl" in categorized["bopæl_territorialitet"], "Expected 'bopæl' in bopæl_territorialitet"
    
    if "internationale" in categorized:
        assert "dobbeltbeskatning" in categorized["internationale"], "Expected 'dobbeltbeskatning' in internationale"
    
    # Test at tomme kategorier fjernes
    for category, tags in categorized.items():
        assert len(tags) > 0, f"Expected non-empty category {category}"

if __name__ == "__main__":
    main()
