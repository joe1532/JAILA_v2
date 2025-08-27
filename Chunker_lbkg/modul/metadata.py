#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import re
from typing import List, Dict, Any, Optional

from .config import (
    RE_INLINE_NOTE,
    RE_CROSSREF_BASIC,
    RE_CROSSREF_RANGE,
    RE_CROSSREF_LIST,
)
from .id_utils import make_crossref_id


def extract_dom_references(text: str) -> List[Dict[str, Any]]:
    patterns = [
        r'\bSKM\.? ?(?:\d{4}[\.-])? ?\d+(?:[ \.]?\d+)? ?[A-ZÆØÅ]+\b',
        r'\bTfS\.? ?(?:\d{4}[\.-])? ?\d+(?:[ \.]?[A-ZÆØÅ]+)?(?:[ \.]?\d+)?(?:[ \.]?[A-ZÆØÅ]+)?',
        r'\bU\.? ?(?:\d{4}[\.-])? ?\d+(?:[\./]\d+)?(?:[ \.]?[A-ZÆØÅ]+)?(?:[ \.]?\d+)?',
        r'\bLSR\.? ?(?:\d{4}[\.-])? ?\d+(?:[ \.]?[A-ZÆØÅ]+)?(?:[ \.]?\d+)?(?:[ \.]?[A-ZÆØÅ]+)?',
        r'\b(?:Vestre|Østre|Højesterets)\.? ?[Ll]andsrets? ?[Dd]om af \d{1,2}\.?.? ?[a-zæøå]+ \d{4}\b',
        r'\b(?:Højesterets|HR)\.? ?[Dd]om af \d{1,2}\.?.? ?[a-zæøå]+ \d{4}\b'
    ]
    combined_pattern = re.compile('|'.join(patterns), re.IGNORECASE)
    dom_refs = []
    for match in combined_pattern.finditer(text):
        raw = match.group(0)
        norm_id = re.sub(r'\s+', '', raw).replace("/", ".").replace(" ", "").lower()
        dom_refs.append({"raw": raw, "start": match.start(), "len": len(raw), "norm_id": norm_id})
    return dom_refs


def extract_jv_references(text: str) -> List[Dict[str, Any]]:
    patterns = [
        r'\bDen juridiske vejledning \d{4}-\d+ - [A-Z]\.[A-Z](?:\.[A-Z])* [^\n\r]+' ,
        r'\bVejledning om Den juridiske vejledning \d{4}-\d+',
        r'\bJV\.? ?\d{4}-\d+ [A-Z]\.[A-Z](?:\.[A-Z])*(?:\s+[^\n\r,\.;]+)?',
        r'\bDen juridiske vejledning,? ?\d{4}-\d+,? ?[A-Z]\.[A-Z](?:\.[A-Z])*(?:\s+[^\n\r,\.;]+)?',
        r'\bJV\.? ?\d{4}-\d+(?:\s+[A-Z]\.[A-Z](?:\.[A-Z])*)?(?:\s+[^\n\r,\.;]+)?',
        r'\bJV\s+afsnit\s+[A-Z]\.[A-Z](?:\.\d+)*\.?'
    ]
    combined_pattern = re.compile('|'.join(patterns), re.IGNORECASE)
    jv_refs = []
    for match in combined_pattern.finditer(text):
        raw = match.group(0).strip()
        jv_id = re.sub(r'\s+', '_', raw).lower()
        jv_id = re.sub(r'[^\w\-_\.]', '', jv_id)
        section = None
        link_url = ""
        year_match = re.search(r'(\d{4})-(\d+)', raw)
        section_match = re.search(r'([A-Z]\.[A-Z](?:\.[A-Z])*)', raw, re.IGNORECASE)
        if year_match and section_match:
            section = section_match.group(1).upper()
        else:
            afsnit_match = re.search(r'afsnit\s+([A-Z]\.[A-Z](?:\.\d+)*)', raw, re.IGNORECASE)
            if afsnit_match:
                section = afsnit_match.group(1).upper()
        jv_refs.append({
            "raw": raw,
            "start": match.start(),
            "len": len(raw),
            "jv_id": jv_id,
            "section": section,
            "link": ""
        })
    return jv_refs


def extract_note_anchors(original_text: str, clean_text: str) -> List[Dict[str, Any]]:
    note_anchors = []
    matches = list(RE_INLINE_NOTE.finditer(original_text))
    for match in matches:
        note_id = match.group(1)
        original_pos = match.start()
        text_before = original_text[:original_pos]
        removed_chars = len(text_before) - len(re.sub(r'\(\u200B?\d+\u200B?\)', '', text_before))
        adjusted_pos = original_pos - removed_chars
        adjusted_pos = max(0, min(adjusted_pos, len(clean_text)))
        note_anchors.append({"note_id": note_id, "start": adjusted_pos, "len": 0})
    return note_anchors


def _parse_coordinate_list(coord_list: str) -> list:
    cleaned = re.sub(r'\s*og\s*', ',', coord_list.strip())
    items = [item.strip() for item in cleaned.split(',')]
    return [i for i in items if i]


def _expand_range(start: str, end: str) -> list:
    m1 = re.match(r'^(\d+)([A-Za-z]*)$', start.strip())
    m2 = re.match(r'^(\d+)([A-Za-z]*)$', end.strip())
    if not m1 or not m2 or m1.group(2) or m2.group(2):
        return [start, end]
    a, b = int(m1.group(1)), int(m2.group(1))
    if a > b:
        return [start, end]
    return [str(i) for i in range(a, b+1)]


def _get_law_code_from_law_id(law_id: str) -> str:
    return (law_id.split('_', 1)[0] if '_' in law_id else law_id).upper()


_LAW_NAME_TO_CODE = {
    'kildeskatteloven': 'KSL', 'kildeskattelovens': 'KSL',
    'ligningsloven': 'LL', 'ligningslovens': 'LL',
    'selskabsskatteloven': 'SSL', 'selskabsskattelovens': 'SSL',
    'momsloven': 'ML', 'momslovens': 'ML', 'merværdiafgiftsloven': 'ML',
    'skatteforvaltningsloven': 'SFL', 'skatteforvaltningslovens': 'SFL',
    'personskatteloven': 'PSL', 'personskattelovens': 'PSL',
    'afskrivningsloven': 'AL', 'afskrivningslovens': 'AL',
    'ejendomsavancebeskatningsloven': 'EBL', 'ejendomsavancebeskatningslovens': 'EBL',
    'pensionsbeskatningsloven': 'PBL', 'pensionsbeskatningslovens': 'PBL',
}


def _resolve_target_law(law_prefix: Optional[str], context_before: str, current_law_id: str) -> str:
    if law_prefix:
        code = law_prefix.upper()
        return current_law_id if _get_law_code_from_law_id(current_law_id) == code else code
    ctx = context_before.strip().lower()
    for name, code in _LAW_NAME_TO_CODE.items():
        if ctx.endswith(name):
            return current_law_id if _get_law_code_from_law_id(current_law_id) == code else code
    return current_law_id


def extract_crossrefs(text: str, current_law_id: str, current_paragraf: Optional[str] = None) -> list:
    crossrefs = []
    last_abs = None
    for m in RE_CROSSREF_BASIC.finditer(text):
        law_prefix, par, stk, nr, lit = m.groups()
        target_law = _resolve_target_law(law_prefix, text[max(0, m.start()-40):m.start()], current_law_id)
        last_abs = (par, stk, nr, lit)
        crossrefs.append({
            "raw": m.group(0),
            "start": m.start(),
            "len": len(m.group(0)),
            "type": "basic",
            "target_law": target_law,
            "paragraf": par,
            "stk": stk,
            "nr": nr,
            "lit": lit,
            "crossref_id": make_crossref_id(target_law, par, stk, nr, lit)
        })
    for m in RE_CROSSREF_RANGE.finditer(text):
        law_prefix, par, typ, a, b = m.groups()
        target_law = _resolve_target_law(law_prefix, text[max(0, m.start()-40):m.start()], current_law_id)
        for val in _expand_range(a, b):
            if typ.lower() == 'stk.':
                cr_id = make_crossref_id(target_law, par, val)
                cr = {"paragraf": par, "stk": val, "nr": None}
            else:
                cr_id = make_crossref_id(target_law, par, '1', val)
                cr = {"paragraf": par, "stk": '1', "nr": val}
            crossrefs.append({
                "raw": m.group(0),
                "start": m.start(),
                "len": len(m.group(0)),
                "type": "range",
                "target_law": target_law,
                **cr,
                "lit": None,
                "crossref_id": cr_id
            })
    for m in RE_CROSSREF_LIST.finditer(text):
        law_prefix, par, typ, lst = m.groups()
        target_law = _resolve_target_law(law_prefix, text[max(0, m.start()-40):m.start()], current_law_id)
        items = _parse_coordinate_list(lst)
        expanded = []
        for it in items:
            if re.search(r'[–-]', it):
                a, b = [p.strip() for p in re.split(r'[–-]', it, maxsplit=1)]
                expanded.extend(_expand_range(a, b))
            else:
                expanded.append(it)
        for val in expanded:
            if typ.lower() == 'stk.':
                cr_id = make_crossref_id(target_law, par, val)
                cr = {"paragraf": par, "stk": val, "nr": None}
            else:
                cr_id = make_crossref_id(target_law, par, '1', val)
                cr = {"paragraf": par, "stk": '1', "nr": val}
            crossrefs.append({
                "raw": m.group(0),
                "start": m.start(),
                "len": len(m.group(0)),
                "type": "list",
                "target_law": target_law,
                **cr,
                "lit": None,
                "crossref_id": cr_id
            })
    rel_pat = re.compile(r'(?:jf\.\s*|se\s*)?stk\.\s*(\d+[A-Za-z]?)', re.IGNORECASE)
    for m in rel_pat.finditer(text):
        ref_stk = m.group(1)
        if last_abs and last_abs[0]:
            par = last_abs[0]
            target_law = current_law_id
        elif current_paragraf:
            par = current_paragraf
            target_law = current_law_id
        else:
            continue
        cr_id = make_crossref_id(target_law, par, ref_stk)
        crossrefs.append({
            "raw": m.group(0),
            "start": m.start(),
            "len": len(m.group(0)),
            "type": "relative",
            "target_law": target_law,
            "paragraf": par,
            "stk": ref_stk,
            "nr": None,
            "lit": None,
            "crossref_id": cr_id
        })
    seen = set()
    dedup = []
    for cr in crossrefs:
        cid = cr.get("crossref_id")
        if cid in seen:
            continue
        seen.add(cid)
        dedup.append(cr)
    return dedup


