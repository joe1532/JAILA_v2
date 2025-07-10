#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Kør MCP Chunker med GPT-4o direkte
"""

import os
import sys
from pathlib import Path
from mcp_chunker import ChunkerConfig, MCPChunkerRobust

def main():
    """Kør MCP chunker med GPT-4o konfiguration"""
    
    # Opret konfiguration direkte i koden
    config = ChunkerConfig()
    config.model_name = "gpt-4o"
    config.input_dir = "input"
    config.output_dir = "output"
    config.cache_dir = "cache"
    config.rate_limit_requests_per_minute = 60
    config.rate_limit_tokens_per_minute = 100000
    config.max_retries = 3
    config.retry_delay = 1.0
    config.no_ai_mode = False
    config.log_level = "INFO"
    
    print(f"🚀 Starter MCP Chunker med {config.model_name}")
    print(f"📁 Input: {config.input_dir}")
    print(f"📁 Output: {config.output_dir}")
    print(f"⚡ Rate limit: {config.rate_limit_requests_per_minute} req/min")
    
    # Opret chunker
    chunker = MCPChunkerRobust(config)
    
    # Kør chunker på alle filer
    print("\n📋 Starter chunking process...")
    result = chunker.process_all_documents()
    
    print(f"\n✅ Chunking fuldført!")
    print(f"📊 Status: {result.get('status', 'unknown')}")
    print(f"📄 Dokumenter: {result.get('total_documents', 0)}")
    print(f"🧩 Chunks: {result.get('total_chunks', 0)}")
    print(f"⏱️ Tid: {result.get('total_time', 0):.2f} sekunder")
    
    if result.get('status') == 'success':
        print(f"🎉 Alle dokumenter blev chunket succesfuldt!")
    else:
        print(f"⚠️ Der var problemer med chunking processen")
        if 'errors' in result:
            for error in result['errors']:
                print(f"❌ Fejl: {error}")

if __name__ == "__main__":
    main() 