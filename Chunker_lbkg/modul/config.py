#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import re

SCHEMA_VERSION = "1.0"

# Regex‑konfiguration (1:1 med scriptet)
RE_SECTION      = re.compile(r'^#\s*(AFSNIT|KAPITEL|DEL|BILAG)\s+(.+)$', re.IGNORECASE)
RE_PARAGRAF     = re.compile(r'^##\s*§\s*([0-9]+(?:\s*[A-Za-z]+)?)\.\?\s*(.*)$'.replace('\\.\\?', '.?'), re.IGNORECASE)
RE_STK          = re.compile(r'^###\s*stk\.\s*([0-9A-Za-z]+)\.?', re.IGNORECASE)
RE_NR           = re.compile(r'^###\s*(\d+(?:\s*[a-zA-Z]+)?)\[\)\.]'.replace('\\[\\)\\.]', '[\)\.]'), re.IGNORECASE)
RE_LITRA        = re.compile(r'^####\s*([a-z])[\)\.]', re.IGNORECASE)
RE_PUNKT        = re.compile(r'^#####\s*(\d+)[\)\.]', re.IGNORECASE)
RE_NOTE_BODY    = re.compile(r'^\(\u200B?(\d+)\u200B?\)\s')
RE_MD_PREFIX    = re.compile(r'^(#+)\s*')
RE_INLINE_NOTE  = re.compile(r'\(\u200B?(\d+)\u200B?\)')

_LAW_CODES = r'(?:KSL|SEL|EBL|AL|LL|ML|SFL|PSL|SSL|PBL)'
RE_CROSSREF_BASIC = re.compile(
    r'(?:jf\.\s*|se\s*også\s*|jfr\.\s*|efter\s*|i\s*henhold\s*til\s*)?'
    rf'(?:\b({_LAW_CODES})\s*)?'
    r'§\s*(\d+\s*[A-Za-z]?)'
    r'(?:\s*,\s*stk\.\s*(\d+[A-Za-z]?))?'
    r'(?:\s*,\s*nr\.\s*(\d+[A-Za-z]?))?'
    r'(?:\s*,\s*litra\s*([a-z]))?',
    re.IGNORECASE,
)
RE_CROSSREF_RANGE = re.compile(
    rf'(?:\b({_LAW_CODES})\s*)?§\s*(\d+\s*[A-Za-z]?)\s*,\s*(stk\.|nr\.)\s*(\d+[A-Za-z]?)\s*[–-]\s*(\d+[A-Za-z]?)',
    re.IGNORECASE,
)
RE_CROSSREF_LIST = re.compile(
    rf'(?:\b({_LAW_CODES})\s*)?§\s*(\d+\s*[A-Za-z]?)\s*,\s*(stk\.|nr\.)\s*'
    r'(?!litra\b)(?!pkt\b)'
    r'((?:\d+[A-Za-z]?(?:\s*[–-]\s*\d+[A-Za-z]?)?)(?:\s*,\s*\d+[A-Za-z]?(?:\s*[–-]\s*\d+[A-Za-z]?)?)*(?:\s*og\s*\d+[A-Za-z]?(?:\s*[–-]\s*\d+[A-Za-z]?)?)?)',
    re.IGNORECASE,
)

ANCHOR_FMT = "⟦{id}⟧"


