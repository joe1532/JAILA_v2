#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from typing import List, Dict, Any, Optional, Tuple

from .text_utils import safe_print
from .id_utils import generate_chunk_uuid


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    char_based = max(1, len(text) // 4)
    word_based = max(1, int(len(text.split()) * 1.3))
    return max(char_based, word_based)


def compute_sentence_offsets(text: str) -> List[int]:
    offsets: List[int] = []
    if not text:
        return offsets
    offsets.append(0)
    i = 0
    while True:
        dot = text.find('. ', i)
        if dot == -1:
            break
        nxt = dot + 2
        if nxt < len(text):
            offsets.append(nxt)
        i = nxt
    return sorted(set(o for o in offsets if 0 <= o < len(text)))


def should_split_chunk(text: str, max_tokens: Optional[int]) -> bool:
    if max_tokens is None:
        return False
    return estimate_tokens(text) > max_tokens


def find_split_points(text: str, max_tokens: int) -> List[int]:
    if estimate_tokens(text) <= max_tokens:
        return []
    split_points = []
    paragraphs = text.split('\n\n')
    current_pos = 0
    current_tokens = 0
    for i, para in enumerate(paragraphs):
        para_tokens = estimate_tokens(para)
        if current_tokens + para_tokens > max_tokens and current_tokens > 0:
            split_points.append(current_pos)
            current_tokens = para_tokens
        else:
            current_tokens += para_tokens
        current_pos += len(para) + (2 if i < len(paragraphs) - 1 else 0)
    if not split_points and estimate_tokens(text) > max_tokens:
        sentences = text.split('. ')
        current_pos = 0
        current_tokens = 0
        for i, sent in enumerate(sentences):
            sent_tokens = estimate_tokens(sent)
            if current_tokens + sent_tokens > max_tokens and current_tokens > 0:
                split_points.append(current_pos)
                current_tokens = sent_tokens
            else:
                current_tokens += sent_tokens
            current_pos += len(sent) + (2 if i < len(sentences) - 1 else 0)
    return split_points


def redistribute_metadata(original_chunk: Dict[str, Any], text_parts: List[str]) -> List[Dict[str, Any]]:
    parts = []
    current_pos = 0
    for i, text_part in enumerate(text_parts):
        part_start = current_pos
        part_end = current_pos + len(text_part)
        part_chunk = original_chunk.copy()
        part_chunk["uuid"] = generate_chunk_uuid()
        part_chunk["text_plain"] = text_part
        part_chunk["part_index"] = i + 1
        part_chunk["part_total"] = len(text_parts)
        part_chunk["split_reason"] = "token_limit"
        original_id = part_chunk.get("chunk_id", "")
        part_chunk["chunk_id"] = f"{original_id} (part {i+1})"
        original_atom_id = part_chunk.get("atom_id", "")
        if original_atom_id:
            if "--kind" in original_atom_id:
                base_id, kind_part = original_atom_id.rsplit("--kind", 1)
                part_chunk["atom_id"] = f"{base_id}--part{i+1}-of-{len(text_parts)}--kind{kind_part}"
            else:
                part_chunk["atom_id"] = f"{original_atom_id}--part{i+1}-of-{len(text_parts)}"

        def filter_metadata_by_position(metadata_list: List[Dict], start: int, end: int) -> List[Dict]:
            filtered = []
            for item in metadata_list:
                item_start = item.get("start", 0)
                if start <= item_start < end:
                    new_item = item.copy()
                    new_item["start"] = item_start - start
                    filtered.append(new_item)
            return filtered

        part_chunk["note_anchors"] = filter_metadata_by_position(original_chunk.get("note_anchors", []), part_start, part_end)
        part_chunk["dom_refs"] = filter_metadata_by_position(original_chunk.get("dom_refs", []), part_start, part_end)
        part_chunk["jv_refs"] = filter_metadata_by_position(original_chunk.get("jv_refs", []), part_start, part_end)
        part_chunk["crossrefs"] = filter_metadata_by_position(original_chunk.get("crossrefs", []), part_start, part_end)
        part_chunk["crossref_ids"] = [cr.get("crossref_id") for cr in part_chunk.get("crossrefs", [])]
        parts.append(part_chunk)
        current_pos = part_end
    return parts


def split_chunk_by_tokens(chunk: Dict[str, Any], max_tokens: int) -> List[Dict[str, Any]]:
    text = chunk.get("text_plain", "")
    if not should_split_chunk(text, max_tokens):
        return [chunk]
    split_points = find_split_points(text, max_tokens)
    if not split_points:
        return [chunk]
    text_parts = []
    last_pos = 0
    for split_pos in split_points:
        text_parts.append(text[last_pos:split_pos].strip())
        last_pos = split_pos
    text_parts.append(text[last_pos:].strip())
    text_parts = [part for part in text_parts if part.strip()]
    if len(text_parts) <= 1:
        return [chunk]
    return redistribute_metadata(chunk, text_parts)


