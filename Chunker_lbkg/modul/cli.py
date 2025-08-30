#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
import argparse, os, re
from typing import List, Dict, Any

from .text_utils import safe_print
from .parser import parse_document, auto_derive_law_id
from .relations import build_cross_references, apply_note_context, update_note_atom_ids_with_context, clean_orphaned_note_references
from .parents import make_stk_parent, make_paragraf_parent, make_section_parent
from .io import write_jsonl, write_json
from .splitting import should_split_chunk, split_chunk_by_tokens
from .qa import cleanup_before_qa, validate_atom_id_uniqueness, validate_chunk_consistency, clean_note_chunk_fields


def generate_parents(chunks: List[Dict[str, Any]], law_id: str) -> None:
    by_ps = {}
    by_p = {}
    p_intro = {}
    sec_to_p = {}
    for c in chunks:
        level = c.get("level")
        p, s, n = c.get("paragraf"), c.get("stk"), c.get("nr")
        sec = c.get("section_label")
        if level == 'paragraf_intro' and p:
            p_intro[p] = c
            if sec:
                sec_to_p.setdefault(sec, []).append(p)
        if p:
            by_p.setdefault(p, []).append(c)
        if p and s is not None:
            by_ps.setdefault((p, s), []).append(c)

    stk_parents = []
    for (p, s), arr in by_ps.items():
        nr_children = [c for c in chunks if c.get('paragraf') == p and c.get('stk') == s and c.get('level') == 'nr']
        if nr_children:
            parent = make_stk_parent(chunks, p, s, p_intro.get(p), law_id)
            if parent:
                stk_parents.append(parent)
    chunks.extend(stk_parents)

    paragraf_parents = []
    for p, arr in by_p.items():
        has_stk = any(c.get('paragraf') == p and c.get('level') in ('stk', 'stk_parent') and c.get('nr') is None for c in chunks)
        if has_stk:
            parent = make_paragraf_parent(chunks, p, p_intro.get(p), law_id)
            if parent:
                paragraf_parents.append(parent)
    chunks.extend(paragraf_parents)

    section_parents = []
    for sec_label, paragrafs in sec_to_p.items():
        parent = make_section_parent(sec_label, chunks, paragrafs, p_intro, law_id)
        if parent:
            section_parents.append(parent)
    chunks.extend(section_parents)


def main():
    ap = argparse.ArgumentParser(description='Markdown → juridiske chunks + parent‑noder (modulær CLI)')
    ap.add_argument('--input', required=True, help='Sti til markdown‑filen')
    ap.add_argument('--out-prefix', default=None, help='Filprefix for output (uden endelse)')
    ap.add_argument('--law-id', default=None, help='Angiv law_id (overstyrer auto-afledning fra filnavn)')
    ap.add_argument('--max-tokens', type=int, default=None, help='Maksimalt antal tokens per chunk (aktiverer auto-split)')
    ap.add_argument('--split-last-par', action='store_true', help='Tillad split af sidste paragraf (default: nej)')
    ap.add_argument('--no-csv', action='store_true', help='Undlad at generere en CSV-fil (CSV er deaktiveret)')
    args = ap.parse_args()

    in_path = args.input
    assert os.path.exists(in_path), f'Inputfil ikke fundet: {in_path}'
    out_prefix = args.out_prefix or os.path.splitext(os.path.basename(in_path))[0].replace(' ', '_')

    law_id = args.law_id or auto_derive_law_id(os.path.splitext(os.path.basename(in_path))[0])

    with open(in_path, 'r', encoding='utf-8') as f:
        lines = f.read().splitlines()

    chunks, note_bodies, note_uuid_map = parse_document(lines, law_id)
    build_cross_references(chunks, note_uuid_map)
    clean_orphaned_note_references(chunks, note_uuid_map)
    apply_note_context(chunks)
    update_note_atom_ids_with_context(chunks, law_id)

    num_parents = sum(1 for c in chunks if c.get('kind') == 'parent')
    num_notes = sum(1 for c in chunks if c.get('kind') == 'note')
    num_rules = sum(1 for c in chunks if c.get('kind') == 'rule')
    num_crossrefs = sum(len(c.get('crossrefs', []) or []) for c in chunks)
    safe_print(f"Generated {len(chunks)} chunks (rules={num_rules}, parents={num_parents}, notes={num_notes}, crossrefs={num_crossrefs})")

    generate_parents(chunks, law_id)

    # Split-logik (samme regime som bu3)
    if args.max_tokens:
        safe_print(f"Token-begrænsning aktiveret: {args.max_tokens} tokens per chunk")
        original_count = len(chunks)
        split_chunks: List[Dict[str, Any]] = []
        # Find sidste paragraf i dokumentet (brug sidste chunk med paragraf)
        last_par = None
        for c in reversed(chunks):
            if c.get('paragraf'):
                last_par = c.get('paragraf')
                break
        for chunk in chunks:
            text = chunk.get("text_plain", "")
            # Skip split for sidste paragraf hvis ikke eksplicit tilladt
            if (not args.split_last_par) and last_par and chunk.get('paragraf') == last_par:
                split_chunks.append(chunk)
            elif should_split_chunk(text, args.max_tokens):
                parts = split_chunk_by_tokens(chunk, args.max_tokens)
                split_chunks.extend(parts)
            else:
                split_chunks.append(chunk)
        chunks = split_chunks
        safe_print(f"Split-resultat: {original_count} -> {len(chunks)} chunks")

    clean_note_chunk_fields(chunks)
    chunks = cleanup_before_qa(chunks)
    jsonl_path = f"{out_prefix}_chunks.jsonl"
    json_path = f"{out_prefix}_chunks.json"
    write_jsonl(jsonl_path, chunks)
    write_json(json_path, chunks)
    if not args.no_csv:
        safe_print(f"Wrote {len(chunks)} chunks -> {jsonl_path} + {json_path} (CSV output er deaktiveret)")
    else:
        safe_print(f"Wrote {len(chunks)} chunks -> {jsonl_path} + {json_path}")

    validate_atom_id_uniqueness(chunks)
    validate_chunk_consistency(chunks)


if __name__ == '__main__':
    main()


