#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from typing import List, Dict, Any


def cleanup_before_qa(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    cleaned = []
    seen_ids = set()
    for c in chunks:
        if c.get('kind') == 'rule' and not c.get('paragraf'):
            continue
        aid = c.get('atom_id')
        if aid and aid in seen_ids:
            continue
        if aid:
            seen_ids.add(aid)
        cleaned.append(c)
    return cleaned


def validate_atom_id_uniqueness(chunks: List[Dict[str, Any]]) -> None:
    counts = {}
    dups = {}
    for c in chunks:
        aid = c.get('atom_id')
        if not aid:
            continue
        counts[aid] = counts.get(aid, 0) + 1
    for aid, cnt in counts.items():
        if cnt > 1:
            dups[aid] = cnt
    if dups:
        raise ValueError(f"Atom_ID unikhedskrav overtrådt! {len(dups)} dublerede ID'er.")


def validate_chunk_consistency(chunks: List[Dict[str, Any]]) -> None:
    errors = []
    warnings = []
    for c in chunks:
        atom_id = c.get('atom_id') or ''
        atom_base_id = c.get('atom_base_id') or ''
        kind = c.get('kind')
        level = c.get('level')
        if '§' in atom_id:
            errors.append(f"Non-ASCII '§' i atom_id: {atom_id}")
        if kind == 'parent' and c.get('embeddable') is not False:
            errors.append(f"Parent skal have embeddable=false: {c.get('chunk_id')}")
        if c.get('paragraf') and c.get('nr') and not c.get('stk'):
            if 'stk1' not in atom_id:
                errors.append(f"Manglende implicit stk1 i atom_id: {atom_id}")
        pi, pt = c.get('part_index'), c.get('part_total')
        if pi and pt:
            expected = f"part{pi}-of-{pt}"
            if expected not in atom_id:
                warnings.append(f"Part-suffix mangler i atom_id: {atom_id}")
            if 'part' in atom_base_id:
                errors.append(f"atom_base_id må ikke indeholde part: {atom_base_id}")
        if level == 'note' and c.get('note_id') is not None:
            if f"note{c.get('note_id')}" not in atom_id:
                errors.append(f"Note-ID mismatch i atom_id: {atom_id}")
    if errors:
        raise ValueError(f"Chunk konsistens-fejl: {len(errors)} problemer")


def clean_note_chunk_fields(chunks: List[Dict[str, Any]]) -> None:
    """Fjern overflødige felter fra note-chunks for et renere output (paritet med bu3)."""
    fields_to_remove = ["note_refs", "note_uuids"]
    for chunk in chunks:
        if chunk.get("level") == "note":
            for field in fields_to_remove:
                if field in chunk:
                    del chunk[field]


