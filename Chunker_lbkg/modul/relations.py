#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from typing import List, Dict, Any


def build_cross_references(chunks: List[Dict[str, Any]], note_uuid_map: Dict[str, str]) -> None:
    note_references = {}
    for chunk in chunks:
        chunk_uuid = chunk.get("uuid")
        note_refs = chunk.get("note_refs", [])
        note_uuids = []
        for note_id in note_refs:
            if note_id in note_uuid_map:
                note_uuid = note_uuid_map[note_id]
                note_uuids.append(note_uuid)
                if note_id not in note_references:
                    note_references[note_id] = []
                note_references[note_id].append(chunk_uuid)
        chunk["note_uuids"] = note_uuids
    for chunk in chunks:
        if chunk.get("level") == "note":
            chunk_id = chunk.get("chunk_id", "")
            if chunk_id.startswith("note(") and chunk_id.endswith(")"):
                note_id = chunk_id[5:-1]
                chunk["referenced_by"] = note_references.get(note_id, [])


def apply_note_context(chunks: List[Dict[str, Any]]) -> None:
    chunk_by_uuid = {chunk["uuid"]: chunk for chunk in chunks}
    for chunk in chunks:
        if chunk.get("level") == "note":
            referenced_by = chunk.get("referenced_by", [])
            if referenced_by:
                first_ref_uuid = referenced_by[0]
                if first_ref_uuid in chunk_by_uuid:
                    parent_chunk = chunk_by_uuid[first_ref_uuid]
                    chunk["section_label"] = parent_chunk.get("section_label")
                    chunk["paragraf"] = parent_chunk.get("paragraf")
                    chunk["stk"] = parent_chunk.get("stk")
                    chunk["nr"] = parent_chunk.get("nr")


def update_note_atom_ids_with_context(chunks: List[Dict[str, Any]], law_id: str) -> None:
    from .id_utils import make_atom_base_id, make_atom_id
    for ch in chunks:
        if ch.get("level") != "note":
            continue
        par = ch.get("paragraf")
        stk = ch.get("stk")
        nr = ch.get("nr")
        nid = str(ch.get("note_id")) if ch.get("note_id") is not None else None
        if not par or not nid:
            continue
        ch["par"] = par
        new_base = make_atom_base_id(law_id=law_id, par=par, stk=stk, nr=nr, kind="note", note_id=nid)
        new_id = make_atom_id(law_id=law_id, par=par, stk=stk, nr=nr, kind="note", note_id=nid)
        ch["atom_base_id"] = new_base
        ch["atom_id"] = new_id


def clean_orphaned_note_references(chunks: List[Dict[str, Any]], note_uuid_map: Dict[str, str]) -> None:
    valid_note_ids = set(note_uuid_map.keys())
    for chunk in chunks:
        if chunk.get("level") == "note":
            continue
        original_note_refs = chunk.get("note_refs", [])
        cleaned_note_refs = [nid for nid in original_note_refs if nid in valid_note_ids]
        chunk["note_refs"] = cleaned_note_refs
        cleaned_note_uuids = [note_uuid_map[nid] for nid in cleaned_note_refs]
        chunk["note_uuids"] = cleaned_note_uuids
        original_note_anchors = chunk.get("note_anchors", [])
        cleaned_note_anchors = [anchor for anchor in original_note_anchors if anchor.get("note_id") in valid_note_ids]
        chunk["note_anchors"] = cleaned_note_anchors

