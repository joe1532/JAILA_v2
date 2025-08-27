#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import re, uuid
from typing import Optional, Tuple


def normalize_coordinate(value: Optional[str]) -> str:
    if not value:
        return ""
    return re.sub(r'[^0-9A-Za-z]', '', str(value)).lower()


def make_atom_id(law_id: str,
                 par: Optional[str] = None,
                 stk: Optional[str] = None,
                 nr: Optional[str] = None,
                 lit: Optional[str] = None,
                 pkt: Optional[str] = None,
                 part_info: Optional[Tuple[int, int]] = None,
                 kind: str = "rule",
                 note_id: Optional[str] = None,
                 section: Optional[str] = None) -> str:
    parts = [law_id]

    if section and not par:
        section_norm = normalize_coordinate(section.replace(" ", "_"))
        parts.append(f"section{section_norm}")
        parts.append(f"kindparent")
        return "--".join(parts)

    if par:
        parts.append(f"par{normalize_coordinate(par)}")
        if stk:
            parts.append(f"stk{normalize_coordinate(stk)}")
        elif nr or kind in ("rule", "note"):
            parts.append("stk1")
        if nr:
            parts.append(f"nr{normalize_coordinate(nr)}")
        if lit:
            parts.append(f"lit{normalize_coordinate(lit)}")
        if pkt:
            parts.append(f"pkt{normalize_coordinate(pkt)}")

    if part_info and len(part_info) == 2:
        i, total = part_info
        parts.append(f"part{i}-of-{total}")

    parts.append(f"kind{kind}")

    if note_id:
        parts.append(f"note{note_id}")

    return "--".join(parts)


def make_atom_base_id(law_id: str,
                      par: Optional[str] = None,
                      stk: Optional[str] = None,
                      nr: Optional[str] = None,
                      lit: Optional[str] = None,
                      pkt: Optional[str] = None,
                      kind: str = "rule",
                      note_id: Optional[str] = None,
                      section: Optional[str] = None) -> str:
    return make_atom_id(law_id, par, stk, nr, lit, pkt, None, kind, note_id, section)


def make_chunk_id(paragraf: Optional[str], stk: Optional[str] = None, nr: Optional[str] = None,
                  *, section: Optional[str] = None, parent_label: Optional[str] = None, is_intro: bool = False) -> str:
    if section is not None:
        base = f"{section}"
        if parent_label:
            return f"{base} (parent)"
        return base
    parts = []
    if paragraf:
        parts.append(f"§ {paragraf}")

    if is_intro:
        return (', '.join(parts) + " (intro)") if parts else 'root'
    if parent_label == 'paragraf_parent':
        return (', '.join(parts) + " (parent)") if parts else 'root'

    if stk is not None:
        parts.append(f"stk. {stk}")
    if parent_label == 'stk_parent':
        return (', '.join(parts) + " (parent)") if parts else 'root'
    if nr is not None:
        parts.append(f"nr. {nr}")
    return ', '.join(parts) if parts else 'root'


def generate_chunk_uuid() -> str:
    """Generate full random UUID for chunks to avoid collisions."""
    return str(uuid.uuid4())


def make_crossref_id(law_id: str, par: str, stk: Optional[str] = None,
                     nr: Optional[str] = None, lit: Optional[str] = None) -> str:
    parts = [law_id]
    if par:
        parts.append(f"par{normalize_coordinate(par)}")
        if stk:
            parts.append(f"stk{normalize_coordinate(stk)}")
        elif nr:
            parts.append("stk1")
        if nr:
            parts.append(f"nr{normalize_coordinate(nr)}")
        if lit:
            parts.append(f"lit{normalize_coordinate(lit)}")
    return "--".join(parts)


