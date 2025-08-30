#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from typing import List, Dict, Any, Optional, Tuple
import re

from .text_utils import safe_print
from .id_utils import make_atom_base_id, make_atom_id
from .splitting import estimate_tokens
from .metadata import extract_dom_references, extract_jv_references


def first_sentence(text: str, max_words: int = 28, fallback_words: int = 24) -> str:
    t = text.strip()
    dot = t.find('.')
    if 0 < dot < len(t)-1:
        candidate = t[:dot+1]
    else:
        candidate = t
    words = candidate.split()
    if len(words) > max_words:
        candidate = ' '.join(words[:fallback_words]).rstrip(',;') + ' …'
    return candidate.strip()


def summarize_bullet_no_ellipses(text: str, max_words: int = 25) -> str:
    t = text.strip()
    dot = t.find('.')
    if 0 < dot < len(t)-1:
        first_sent = t[:dot+1].strip()
        words = first_sent.split()
        if len(words) >= 5 and len(words) <= max_words:
            return first_sent
        elif len(words) > max_words:
            return ' '.join(words[:max_words])
    words = t.split()
    if len(words) <= max_words:
        return t
    trimmed = ' '.join(words[:max_words])
    if trimmed.endswith('.'):
        return trimmed
    last_dot = trimmed.rfind('.')
    if last_dot > len(trimmed) * 0.7:
        return trimmed[:last_dot+1]
    return trimmed


def intro_no_ellipses(text: str) -> str:
    if not text:
        return ""
    t = text.strip()
    dot = t.find('.')
    if 0 < dot < len(t)-1:
        first_sent = t[:dot+1].strip()
        if len(first_sent.split()) >= 3:
            return first_sent
    if len(t) <= 150:
        return t
    truncated = t[:150]
    last_space = truncated.rfind(' ')
    if last_space > 50:
        return truncated[:last_space]
    return t


def clean_ellipses_from_text(text: str) -> str:
    if not text:
        return text
    cleaned = text
    cleaned = cleaned.replace(' …', '')
    cleaned = cleaned.replace('…', '')
    cleaned = cleaned.replace(' ...', '')
    cleaned = cleaned.replace('...', '')
    cleaned = cleaned.rstrip(' ,;')
    return cleaned.strip()


def collect_children(chunks: List[Dict[str, Any]], p: str, s: Optional[str] = None) -> List[Dict[str, Any]]:
    out = []
    for c in chunks:
        if c.get("paragraf") != p:
            continue
        if s is None:
            if c.get("level") in ("stk", "stk_parent") and c.get("nr") is None:
                out.append(c)
        else:
            if c.get("stk") == s and c.get("level") == 'nr':
                out.append(c)
    def natural_sort_key(chunk):
        nr = chunk.get("nr")
        stk = chunk.get("stk")
        nr_num = 999999
        nr_letter = ""
        if nr is not None:
            nr_str = str(nr).strip()
            match = re.match(r'^(\d+)(?:\s*([a-zA-Z]+))?', nr_str)
            if match:
                nr_num = int(match.group(1))
                nr_letter = match.group(2) or ""
        stk_num = 999999
        stk_letter = ""
        if stk is not None:
            stk_str = str(stk).strip()
            match = re.match(r'^(\d+)(?:\s*([a-zA-Z]+))?', stk_str)
            if match:
                stk_num = int(match.group(1))
                stk_letter = match.group(2) or ""
        return (nr_num, nr_letter, stk_num, stk_letter)
    out.sort(key=natural_sort_key)
    return out


def build_anchor_map_from_children(children: List[Dict[str, Any]]) -> Dict[str, str]:
    m: Dict[str, str] = {}
    for ch in children:
        for nid in ch.get("note_refs", []) or []:
            m.setdefault(nid, ch.get("chunk_id"))
    return m


def make_stk_parent(chunks: List[Dict[str, Any]], p: str, s: str,
                    paragraf_intro_c: Optional[Dict[str, Any]], 
                    law_id: str) -> Optional[Dict[str, Any]]:
    nr_children = collect_children(chunks, p, s)
    if not nr_children:
        return None
    intro = intro_no_ellipses((paragraf_intro_c or {}).get("text_plain", "").strip()) if paragraf_intro_c else ""
    intro = intro or f"Stk. {s} indeholder underpunkter (nr.)."
    bullets = []
    for ch in nr_children:
        nr = ch.get("nr")
        ess = summarize_bullet_no_ellipses(ch.get("text_plain", ""))
        bullets.append(f"nr. {nr} — {ess}")
    text_plain = intro + "\n" + "\n".join(f"• {b}" for b in bullets)
    children_ids = [c.get("chunk_id") for c in nr_children]
    anchor_map = build_anchor_map_from_children(nr_children)
    text_plain = clean_ellipses_from_text(text_plain)
    text_plain_clean = text_plain.strip()
    note_anchors = []
    dom_refs = extract_dom_references(text_plain_clean)
    jv_refs = extract_jv_references(text_plain_clean)
    atom_base_id = make_atom_base_id(law_id=law_id, par=p, stk=s, kind="parent")
    atom_id = make_atom_id(law_id=law_id, par=p, stk=s, kind="parent")
    return {
        "chunk_id": f"§ {p}, stk. {s} (parent)",
        "law_id": law_id,
        "atom_id": atom_id,
        "atom_base_id": atom_base_id,
        "kind": "parent",
        "embeddable": False,
        "level": "stk_parent",
        "section_label": nr_children[0].get("section_label"),
        "paragraf": p, "par": p, "stk": s, "nr": None, "litra": None, "pkt": None,
        "text_plain": text_plain_clean,
        "note_anchors": note_anchors,
        "dom_refs": dom_refs,
        "jv_refs": jv_refs,
        "note_refs": [],
        "note_uuids": [],
        "children": children_ids,
        "nr_index": [{"nr": c.get("nr"), "child_id": c.get("chunk_id"), "has_notes": bool(c.get("note_refs"))} for c in nr_children],
        "anchor_map": anchor_map,
        "created_from": {"paragraf_intro_id": (paragraf_intro_c or {}).get("chunk_id"), "child_ids": children_ids},
        "part_index": 1,
        "part_total": 1,
        "split_reason": None,
    }


def make_paragraf_parent(chunks: List[Dict[str, Any]], p: str,
                         paragraf_intro_c: Optional[Dict[str, Any]],
                         law_id: str) -> Optional[Dict[str, Any]]:
    all_stk_candidates = [c for c in chunks if c.get("paragraf") == p and c.get("level") in ("stk_parent", "stk") and c.get("nr") is None]
    if not all_stk_candidates:
        return None
    stk_children = []
    stk_seen = set()
    for c in all_stk_candidates:
        if c.get("level") == "stk_parent":
            stk_num = c.get("stk")
            if stk_num not in stk_seen:
                stk_children.append(c)
                stk_seen.add(stk_num)
    for c in all_stk_candidates:
        if c.get("level") == "stk":
            stk_num = c.get("stk")
            if stk_num not in stk_seen:
                stk_children.append(c)
                stk_seen.add(stk_num)
    def natural_sort_key_for_stk(chunk):
        stk = chunk.get("stk")
        stk_num = 999999
        stk_letter = ""
        if stk is not None:
            stk_str = str(stk).strip()
            match = re.match(r'^(\d+)(?:\s*([a-zA-Z]+))?', stk_str)
            if match:
                stk_num = int(match.group(1))
                stk_letter = match.group(2) or ""
        return (stk_num, stk_letter)
    stk_children.sort(key=natural_sort_key_for_stk)
    intro = intro_no_ellipses((paragraf_intro_c or {}).get("text_plain", "").strip()) or f"§ {p} indeholder følgende stykker:"
    bullets = []
    for ch in stk_children:
        s = ch.get("stk")
        basis = ch.get("text_plain", "")
        ess = summarize_bullet_no_ellipses(basis)
        bullets.append(f"stk. {s} — {ess}")
    text_plain = intro + "\n" + "\n".join(f"• {b}" for b in bullets)
    anchor_map: Dict[str, str] = {}
    for ch in stk_children:
        nr_children = [c for c in chunks if c.get("paragraf") == p and c.get("stk") == ch.get("stk") and c.get("level") == 'nr']
        if nr_children:
            for nid, cid in build_anchor_map_from_children(nr_children).items():
                anchor_map.setdefault(nid, cid)
        for nid in ch.get("note_refs", []) or []:
            anchor_map.setdefault(nid, ch.get("chunk_id"))
    children_ids = [c.get("chunk_id") for c in stk_children]
    section_label = stk_children[0].get("section_label")
    text_plain = clean_ellipses_from_text(text_plain)
    text_plain_clean = text_plain.strip()
    note_anchors = []
    dom_refs = extract_dom_references(text_plain_clean)
    jv_refs = extract_jv_references(text_plain_clean)
    atom_base_id = make_atom_base_id(law_id=law_id, par=p, kind="parent")
    atom_id = make_atom_id(law_id=law_id, par=p, kind="parent")
    return {
        "chunk_id": f"§ {p} (parent)",
        "law_id": law_id,
        "atom_id": atom_id,
        "atom_base_id": atom_base_id,
        "kind": "parent",
        "embeddable": False,
        "level": "paragraf_parent",
        "section_label": section_label,
        "paragraf": p, "par": p, "stk": None, "nr": None, "litra": None, "pkt": None,
        "text_plain": text_plain_clean,
        "note_anchors": note_anchors,
        "dom_refs": dom_refs,
        "jv_refs": jv_refs,
        "note_refs": [],
        "note_uuids": [],
        "children": children_ids,
        "anchor_map": anchor_map,
        "created_from": {"paragraf_intro_id": (paragraf_intro_c or {}).get("chunk_id"), "child_ids": children_ids},
        "part_index": 1,
        "part_total": 1,
        "split_reason": None,
    }


def make_section_parent(section_label: str,
                        chunks: List[Dict[str, Any]],
                        paragrafs_in_section: List[str],
                        paragraf_intro: Dict[str, Dict[str, Any]],
                        law_id: str) -> Optional[Dict[str, Any]]:
    if not paragrafs_in_section:
        return None
    bullets = []
    children_ids = []
    for p in paragrafs_in_section:
        pi = paragraf_intro.get(p)
        if not pi:
            # fallback: find first chunk for paragraf p in this section
            pi = next((c for c in chunks if c.get("paragraf") == p and c.get("section_label") == section_label and c.get("level") in ("stk", "nr")), None)
        if not pi:
            continue
        ess = summarize_bullet_no_ellipses(pi.get("text_plain", ""))
        bullets.append(f"§ {p} — {ess}")
        pp = next((c for c in chunks if c.get("paragraf") == p and c.get("level") == 'paragraf_parent'), None)
        children_ids.append(pp.get("chunk_id") if pp else pi.get("chunk_id"))

    if not bullets:
        return None

    intro = intro_no_ellipses(section_label)
    text_plain = intro + "\n" + "\n".join(f"• {b}" for b in bullets)

    # anchor_map aggregation (best-effort)
    anchor_map: Dict[str, str] = {}
    for p in paragrafs_in_section:
        pp = next((c for c in chunks if c.get("paragraf") == p and c.get("level") == 'paragraf_parent'), None)
        if pp and pp.get("anchor_map"):
            for nid, cid in pp.get("anchor_map").items():
                anchor_map.setdefault(nid, cid)

    text_plain = clean_ellipses_from_text(text_plain)
    text_plain_clean = text_plain.strip()
    note_anchors = []
    dom_refs = extract_dom_references(text_plain_clean)
    jv_refs = extract_jv_references(text_plain_clean)

    atom_base_id = make_atom_base_id(law_id=law_id, section=section_label, kind="parent")
    atom_id = make_atom_id(law_id=law_id, section=section_label, kind="parent")

    return {
        "chunk_id": f"{section_label} (parent)",
        "law_id": law_id,
        "atom_id": atom_id,
        "atom_base_id": atom_base_id,
        "kind": "parent",
        "embeddable": False,
        "level": "section_parent",
        "section_label": section_label,
        "paragraf": None, "par": None, "stk": None, "nr": None, "litra": None, "pkt": None,
        "text_plain": text_plain_clean,
        "note_anchors": note_anchors,
        "dom_refs": dom_refs,
        "jv_refs": jv_refs,
        "note_refs": [],
        "note_uuids": [],
        "children": children_ids,
        "anchor_map": anchor_map,
        "created_from": {"child_ids": children_ids},
        "part_index": 1,
        "part_total": 1,
        "split_reason": None,
    }


