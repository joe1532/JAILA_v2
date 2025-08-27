#!/usr/bin/env python3
# -*- coding: utf-8 -*-

def safe_print(text: str):
    try:
        print(text)
    except Exception:
        try:
            import sys
            enc = getattr(sys.stdout, 'encoding', 'utf-8') or 'utf-8'
            sys.stdout.write((str(text) + "\n").encode(enc, errors='replace').decode(enc))
        except Exception:
            pass


