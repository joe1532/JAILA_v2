#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
from typing import List, Dict, Any, Optional, Tuple
import re, os

from .text_utils import safe_print
from .config import (
    RE_SECTION,
    RE_PARAGRAF,
    RE_STK,
    RE_NR,
    RE_LITRA,
    RE_PUNKT,
    RE_NOTE_BODY,
    RE_MD_PREFIX,
)
from .metadata import (
    extract_note_anchors,
    extract_dom_references,
    extract_jv_references,
    extract_crossrefs,
)
from .id_utils import (
    generate_chunk_uuid,
    make_atom_id,
    make_atom_base_id,
    make_chunk_id,
)
from .splitting import (
    estimate_tokens,
    compute_sentence_offsets,
)
from .config import SCHEMA_VERSION


def strip_md(line: str) -> str:
    return RE_MD_PREFIX.sub('', line).strip()


def strip_structural_markers(line: str, line_type: str = "body") -> str:
    if line_type == "stk":
        return re.sub(r'^###\s*stk\.\s*[0-9A-Za-z]+\.\s*', '', line, flags=re.IGNORECASE).strip()
    elif line_type == "nr":
        return re.sub(r'^###\s*\d+(?:\s*[a-zA-Z]+)?[\)\.]?\s*', '', line).strip()
    elif line_type == "litra":
        return re.sub(r'^####\s*[a-z][\)\.]?\s*', '', line, flags=re.IGNORECASE).strip()
    elif line_type == "punkt":
        return re.sub(r'^#####\s*\d+[\)\.]?\s*', '', line).strip()
    else:
        return strip_md(line)


def auto_derive_law_id(filename: str) -> str:
    filename = filename.strip()
    date_nr_match = re.search(r'\((\d{4}-\d{2}-\d{2})\s+nr\.\s*(\d+)\)', filename)
    if date_nr_match:
        date_part = date_nr_match.group(1)
        nr_part = date_nr_match.group(2)
        suffix = f"{date_part}_nr{nr_part}"
    else:
        suffix = "unknown"

    filename_lower = filename.lower()
    if "kildeskat" in filename_lower:
        prefix = "KSL"
    elif "personskat" in filename_lower:
        prefix = "PSL"
    elif "selskabsskat" in filename_lower:
        prefix = "SSL"
    elif "momsloven" in filename_lower or "moms" in filename_lower:
        prefix = "ML"
    elif "afskrivningsloven" in filename_lower:
        prefix = "AL"
    elif "ligningsloven" in filename_lower:
        prefix = "LL"
    elif "skatteforvaltningsloven" in filename_lower:
        prefix = "SFL"
    else:
        first_word = filename.split()[0] if filename.split() else "UNK"
        prefix = re.sub(r'[^A-Za-z]', '', first_word)[:3].upper() or "UNK"
    return f"{prefix}_{suffix}"


def parse_document(lines: List[str], law_id: str) -> Tuple[List[Dict[str, Any]], Dict[str, str], Dict[str, str]]:
    note_bodies: Dict[str, str] = {}
    cur_id: Optional[str] = None
    cur_buf: List[str] = []

    def flush_note() -> None:
        nonlocal cur_id, cur_buf
        if cur_id is None:
            return
        note_bodies[cur_id] = ' '.join(cur_buf).strip()
        cur_id, cur_buf = None, []

    for ln in lines:
        m = RE_NOTE_BODY.match(ln)
        if m:
            flush_note()
            cur_id = m.group(1)
            cur_buf = [ln[m.end():]]
        else:
            if cur_id is not None:
                cur_buf.append(ln)
    flush_note()

    chunks: List[Dict[str, Any]] = []
    ctx = {"section": None, "paragraf": None, "stk": None, "nr": None, "litra": None, "pkt": None, "buf": []}

    def flush_chunk() -> None:
        body = ' '.join(ctx["buf"]).strip()
        if not body:
            ctx["buf"] = []
            return
        if not ctx["paragraf"] and not ctx["section"]:
            if body.startswith('---') or 'source_file:' in body or 'converted_at:' in body:
                safe_print(f"Skipping YAML/metadata chunk: {body[:50]}...")
                ctx["buf"] = []
                return
            ctx["buf"] = []
            return

        if ctx["paragraf"] and ctx["stk"] is None and ctx["nr"] is None:
            eff_stk = "1"
            level = "stk"
        else:
            eff_stk = ctx["stk"]
            if ctx.get("pkt"):
                level = "pkt"
            elif ctx.get("litra"):
                level = "litra"
            else:
                level = "nr" if ctx["nr"] is not None else ("stk" if ctx["stk"] is not None else "paragraf")
        kind = "rule"

        text_plain = re.sub(r'\(\u200B?\d+\u200B?\)', '', body).strip()
        note_anchors = extract_note_anchors(body, text_plain)
        dom_refs = extract_dom_references(text_plain)
        jv_refs = extract_jv_references(text_plain)
        crossrefs = extract_crossrefs(text_plain, law_id, ctx["paragraf"])
        crossref_ids = [c["crossref_id"] for c in crossrefs]
        note_ids = [anchor["note_id"] for anchor in note_anchors]

        atom_base_id = make_atom_base_id(
            law_id=law_id,
            par=ctx["paragraf"],
            stk=eff_stk,
            nr=ctx["nr"],
            lit=ctx.get("litra"),
            pkt=ctx.get("pkt"),
            kind=kind
        )
        atom_id = make_atom_id(
            law_id=law_id,
            par=ctx["paragraf"],
            stk=eff_stk,
            nr=ctx["nr"],
            lit=ctx.get("litra"),
            pkt=ctx.get("pkt"),
            kind=kind
        )

        coord_aliases = []
        if ctx["paragraf"]:
            from .id_utils import normalize_coordinate
            par_norm = normalize_coordinate(ctx["paragraf"]) or ""
            coord_aliases.append(f"par{par_norm}")
            if eff_stk:
                coord_aliases.append(f"stk{normalize_coordinate(eff_stk)}")
            if ctx["nr"]:
                coord_aliases.append(f"nr{normalize_coordinate(ctx['nr'])}")
            if ctx.get("litra"):
                coord_aliases.append(f"lit{normalize_coordinate(ctx.get('litra'))}")
            if ctx.get("pkt"):
                coord_aliases.append(f"pkt{normalize_coordinate(ctx.get('pkt'))}")

        chunks.append({
            "uuid": generate_chunk_uuid(),
            "chunk_id": make_chunk_id(ctx["paragraf"], eff_stk, ctx["nr"], section=None),
            "law_id": law_id,
            "atom_id": atom_id,
            "atom_base_id": atom_base_id,
            "kind": kind,
            "embeddable": True,
            "level": level,
            "section_label": ctx["section"],
            "paragraf": ctx["paragraf"],
            "par": ctx["paragraf"],
            "stk": eff_stk,
            "nr": ctx["nr"],
            "litra": ctx.get("litra"),
            "pkt": ctx.get("pkt"),
            "text_plain": text_plain,
            "token_count": estimate_tokens(text_plain),
            "sentence_offsets": compute_sentence_offsets(text_plain),
            "schema_version": SCHEMA_VERSION,
            "search_terms": "|".join([a for a in coord_aliases if a]),
            "note_anchors": note_anchors,
            "dom_refs": dom_refs,
            "jv_refs": jv_refs,
            "crossrefs": crossrefs,
            "crossref_ids": crossref_ids,
            "rel": {},
            "note_refs": note_ids,
            "note_uuids": [],
            "part_index": 1,
            "part_total": 1,
            "split_reason": None,
        })
        ctx["buf"] = []

    current_section_label: Optional[str] = None

    for raw in lines:
        m_sec = RE_SECTION.match(raw)
        if m_sec and not raw.startswith('##') and not raw.startswith('###'):
            flush_chunk()
            section_type, section_title = m_sec.groups()
            current_section_label = f"{section_type} {section_title}"
            ctx.update({"section": current_section_label, "paragraf": None, "stk": None, "nr": None, "litra": None, "pkt": None, "buf": []})

            text_plain = re.sub(r'\(\u200B?\d+\u200B?\)', '', current_section_label).strip()
            note_anchors = extract_note_anchors(current_section_label, text_plain)
            dom_refs = extract_dom_references(text_plain)
            jv_refs = extract_jv_references(text_plain)
            crossrefs = extract_crossrefs(text_plain, law_id)
            crossref_ids = [c["crossref_id"] for c in crossrefs]
            note_ids = [anchor["note_id"] for anchor in note_anchors]

            sec_atom_base_id = make_atom_base_id(law_id=law_id, section=current_section_label, kind="parent")
            sec_atom_id = make_atom_id(law_id=law_id, section=current_section_label, kind="parent")
            chunks.append({
                "uuid": generate_chunk_uuid(),
                "chunk_id": make_chunk_id(None, section=current_section_label),
                "law_id": law_id,
                "atom_id": sec_atom_id,
                "atom_base_id": sec_atom_base_id,
                "kind": "parent",
                "embeddable": False,
                "level": "afsnit",
                "section_label": current_section_label,
                "paragraf": None, "par": None, "stk": None, "nr": None, "litra": None, "pkt": None,
                "text_plain": text_plain,
                "token_count": estimate_tokens(text_plain),
                "sentence_offsets": compute_sentence_offsets(text_plain),
                "schema_version": SCHEMA_VERSION,
                "search_terms": "",
                "note_anchors": note_anchors,
                "dom_refs": dom_refs,
                "jv_refs": jv_refs,
                "crossrefs": crossrefs,
                "crossref_ids": crossref_ids,
                "rel": {},
                "note_refs": note_ids,
                "note_uuids": [],
                "part_index": 1,
                "part_total": 1,
                "split_reason": None,
            })
            continue

        m_p = RE_PARAGRAF.match(raw)
        if m_p:
            flush_chunk()
            pnum, tail = m_p.groups()
            ctx.update({"paragraf": pnum, "stk": None, "nr": None, "litra": None, "pkt": None, "buf": []})
            tail = tail.strip()
            if tail:
                clean_tail = strip_structural_markers(tail, "body")
                ctx["stk"] = "1"
                ctx["buf"] = [clean_tail] if clean_tail else []
            continue

        m_s = RE_STK.match(raw)
        if m_s:
            flush_chunk()
            s = m_s.group(1)
            clean_text = strip_structural_markers(raw, "stk")
            ctx.update({"stk": s, "nr": None, "litra": None, "pkt": None, "buf": [clean_text] if clean_text else []})
            continue

        m_n = RE_NR.match(raw)
        if m_n:
            flush_chunk()
            if ctx["stk"] is None:
                ctx["stk"] = "1"
            n = m_n.group(1)
            clean_text = strip_structural_markers(raw, "nr")
            ctx.update({"nr": n, "litra": None, "pkt": None, "buf": [clean_text] if clean_text else []})
            continue

        m_l = RE_LITRA.match(raw)
        if m_l:
            flush_chunk()
            if ctx["stk"] is None: ctx["stk"] = "1"
            if ctx["nr"] is None: ctx["nr"] = "1"
            l = m_l.group(1).lower()
            clean_text = strip_structural_markers(raw, "litra")
            ctx.update({"litra": l, "pkt": None, "buf": [clean_text] if clean_text else []})
            continue

        m_pu = RE_PUNKT.match(raw)
        if m_pu:
            flush_chunk()
            if ctx["stk"] is None: ctx["stk"] = "1"
            if ctx["nr"] is None: ctx["nr"] = "1"
            if ctx["litra"] is None: ctx["litra"] = "a"
            pval = m_pu.group(1)
            clean_text = strip_structural_markers(raw, "punkt")
            ctx.update({"pkt": pval, "buf": [clean_text] if clean_text else []})
            continue

        ctx["buf"].append(strip_structural_markers(raw, "body"))

    flush_chunk()

    note_uuid_map: Dict[str, str] = {}
    for nid, ntext in note_bodies.items():
        note_uuid = generate_chunk_uuid()
        note_uuid_map[nid] = note_uuid
        text_plain = re.sub(r'\(\u200B?\d+\u200B?\)', '', ntext).strip()
        note_anchors = extract_note_anchors(ntext, text_plain)
        dom_refs = extract_dom_references(text_plain)
        jv_refs = extract_jv_references(text_plain)
        crossrefs = extract_crossrefs(text_plain, law_id)
        crossref_ids = [c["crossref_id"] for c in crossrefs]
        note_atom_base_id = make_atom_base_id(law_id=law_id, kind="note", note_id=nid)
        note_atom_id = make_atom_id(law_id=law_id, kind="note", note_id=nid)
        chunks.append({
            "uuid": note_uuid,
            "chunk_id": f"note({nid})",
            "law_id": law_id,
            "atom_id": note_atom_id,
            "atom_base_id": note_atom_base_id,
            "kind": "note",
            "embeddable": True,
            "level": "note",
            "section_label": None,
            "paragraf": None, "par": None, "stk": None, "nr": None, "litra": None, "pkt": None,
            "text_plain": text_plain,
            "token_count": estimate_tokens(text_plain),
            "sentence_offsets": compute_sentence_offsets(text_plain),
            "schema_version": SCHEMA_VERSION,
            "search_terms": "",
            "note_anchors": note_anchors,
            "dom_refs": dom_refs,
            "jv_refs": jv_refs,
            "crossrefs": crossrefs,
            "crossref_ids": crossref_ids,
            "rel": {},
            "referenced_by": [],
            "note_id": int(nid),
            "part_index": 1,
            "part_total": 1,
            "split_reason": None,
        })

    return chunks, note_bodies, note_uuid_map


