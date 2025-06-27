#!/usr/bin/env python3
"""
Multi-hop RAG Log Viewer - Single File Version
Tool for analyzing and displaying comprehensive single-file multi-hop RAG logs
"""

import sys
import os
import json
from pathlib import Path
from typing import List, Dict, Any, Optional
import argparse
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core.multihop_logger import MultihopLogger

class LogViewer:
    """Viewer for comprehensive single-file multi-hop RAG logs"""
    
    def __init__(self, log_dir: str = "logs"):
        self.logger = MultihopLogger(log_dir)
        self.log_dir = Path(log_dir)
    
    def list_sessions(self, limit: int = 20):
        """List recent sessions"""
        print("📋 RECENT MULTI-HOP RAG SESSIONS")
        print("=" * 80)
        
        sessions = self.logger.list_recent_sessions(limit)
        
        if not sessions:
            print("No sessions found.")
            return
        
        for i, session in enumerate(sessions, 1):
            timestamp = datetime.fromisoformat(session['timestamp']).strftime("%Y-%m-%d %H:%M:%S")
            print(f"{i:2d}. {session['session_id']}")
            print(f"    Time: {timestamp}")
            print(f"    Query: {session['query'][:60]}{'...' if len(session['query']) > 60 else ''}")
            print(f"    Complexity: {session['complexity']} | Duration: {session['execution_time']:.1f}s")
            print(f"    📄 Complete Markdown: {session['markdown_file']}")
            print()
    
    def show_session_summary(self, session_id: str):
        """Show summary of a specific session"""
        data = self.logger.get_session_summary(session_id)
        
        if "error" in data:
            print(f"❌ {data['error']}")
            return
        
        print("📊 SESSION SUMMARY")
        print("=" * 50)
        print(f"Session ID: {session_id}")
        print(f"Query: {data['original_query']}")
        print(f"Complexity: {data['complexity_level']}")
        print(f"Sub-questions: {len(data['decomposition'])}")
        print(f"Hops executed: {len(data['hops'])}")
        print(f"Total chunks: {data['total_chunks_found']}")
        print(f"Execution time: {data['total_execution_time']:.1f}s")
        print(f"Avg confidence: {data['average_confidence']:.2f}")
        print()
        
        # Check for comprehensive Markdown file
        md_file = self.log_dir / "sessions" / f"{session_id}.md"
        if md_file.exists():
            file_size = md_file.stat().st_size
            print(f"📄 Complete Markdown log: {md_file}")
            print(f"   Size: {file_size:,} bytes")
            print(f"   Use: python log_viewer.py markdown {session_id}")
            print(f"   Browser: python log_viewer.py markdown {session_id} --browser")
        
        print()
        
        print("🔍 DECOMPOSITION:")
        for i, q in enumerate(data['decomposition'], 1):
            print(f"  {i}. {q}")
        print()
        
        print("🔗 HOPS SUMMARY:")
        for hop in data['hops']:
            print(f"  Hop {hop['hop_number']}: {hop['question']}")
            print(f"     Chunks: {hop['search_result']['total_chunks']}, "
                  f"Confidence: {hop['search_result']['confidence']:.2f}")
        print()
    
    def show_markdown_log(self, session_id: str):
        """Display the comprehensive Markdown log file content"""
        md_file = self.log_dir / "sessions" / f"{session_id}.md"
        
        if not md_file.exists():
            print(f"❌ Markdown log not found for session {session_id}")
            print(f"   Expected: {md_file}")
            return
        
        print(f"📄 COMPLETE MARKDOWN LOG: {session_id}")
        print("=" * 80)
        
        try:
            with open(md_file, 'r', encoding='utf-8') as f:
                content = f.read()
                print(content)
        except Exception as e:
            print(f"❌ Error reading markdown file: {e}")
    
    def show_hop_section(self, session_id: str, hop_number: int):
        """Show specific hop section from the comprehensive Markdown file"""
        md_file = self.log_dir / "sessions" / f"{session_id}.md"
        
        if not md_file.exists():
            print(f"❌ Markdown log not found for session {session_id}")
            print(f"   Expected: {md_file}")
            return
        
        try:
            with open(md_file, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Find the specific hop section
            lines = content.split('\n')
            hop_start = None
            hop_end = None
            
            for i, line in enumerate(lines):
                if line.startswith(f"### 🔍 Hop {hop_number}:"):
                    hop_start = i
                elif hop_start is not None and line.startswith("### 🔍 Hop ") and not line.startswith(f"### 🔍 Hop {hop_number}:"):
                    hop_end = i
                    break
                elif hop_start is not None and line.startswith("## 🎯 Final Answer Synthesis"):
                    hop_end = i
                    break
            
            if hop_start is None:
                print(f"❌ Hop {hop_number} not found in session {session_id}")
                return
            
            if hop_end is None:
                hop_end = len(lines)
            
            print(f"📚 HOP {hop_number} DETAILS: {session_id}")
            print("=" * 60)
            
            # Display the hop section
            for line in lines[hop_start:hop_end]:
                print(line)
                
        except Exception as e:
            print(f"❌ Error reading hop section: {e}")
    
    def open_markdown_in_browser(self, session_id: str):
        """Try to open the Markdown file in the default browser/viewer"""
        md_file = self.log_dir / "sessions" / f"{session_id}.md"
        
        if not md_file.exists():
            print(f"❌ Markdown file not found: {md_file}")
            return
        
        try:
            import webbrowser
            import tempfile
            
            # Create a temporary HTML version for better browser viewing
            html_content = f"""
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>Multi-hop RAG Session {session_id}</title>
    <style>
        body {{ 
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; 
            max-width: 1200px; margin: 0 auto; padding: 20px; line-height: 1.6; 
            background-color: #fafafa;
        }}
        code {{ 
            background: #f4f4f4; padding: 2px 6px; border-radius: 4px; 
            font-family: 'Monaco', 'Menlo', 'Ubuntu Mono', monospace;
        }}
        pre {{ 
            background: #f8f8f8; padding: 15px; border-radius: 8px; overflow-x: auto; 
            border-left: 4px solid #007acc;
        }}
        blockquote {{ 
            border-left: 4px solid #ddd; margin: 0; padding-left: 20px; 
            font-style: italic; background: #f9f9f9; padding: 15px;
        }}
        table {{ 
            border-collapse: collapse; width: 100%; margin: 15px 0;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        }}
        th, td {{ 
            border: 1px solid #ddd; padding: 12px; text-align: left; 
        }}
        th {{ 
            background-color: #f2f7ff; font-weight: 600;
        }}
        h1, h2, h3, h4 {{ 
            color: #333; margin-top: 25px;
        }}
        h1 {{ border-bottom: 3px solid #007acc; padding-bottom: 10px; }}
        h2 {{ border-bottom: 2px solid #eee; padding-bottom: 8px; }}
        .session-id {{ 
            font-family: monospace; background: #e7f3ff; 
            padding: 4px 8px; border-radius: 4px; 
        }}
        hr {{ 
            border: none; height: 2px; background: linear-gradient(to right, #007acc, #transparent);
            margin: 30px 0;
        }}
    </style>
</head>
<body>
    <div id="content">Loading...</div>
    <script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
    <script>
        fetch('{md_file.as_uri()}')
            .then(response => response.text())
            .then(markdown => {{
                marked.setOptions({{
                    breaks: true,
                    gfm: true
                }});
                document.getElementById('content').innerHTML = marked.parse(markdown);
            }})
            .catch(error => {{
                document.getElementById('content').innerHTML = 
                    '<h1>Error loading markdown</h1><p>Please view the file directly: {md_file}</p>';
            }});
    </script>
</body>
</html>"""
            
            # Create temporary HTML file
            with tempfile.NamedTemporaryFile(mode='w', suffix='.html', delete=False, encoding='utf-8') as f:
                f.write(html_content)
                temp_html = f.name
            
            # Open in browser
            webbrowser.open(f'file://{temp_html}')
            print(f"🌐 Opened comprehensive markdown log in browser")
            print(f"   Original file: {md_file}")
            
        except Exception as e:
            print(f"⚠️ Could not open in browser: {e}")
            print(f"📄 Please open manually: {md_file}")
    
    def analyze_performance(self, days: int = 7):
        """Analyze performance over recent days"""
        print(f"📈 PERFORMANCE ANALYSIS (Last {days} days)")
        print("=" * 60)
        
        daily_logs = []
        log_dir = self.log_dir / "daily"
        
        if not log_dir.exists():
            print("No daily logs found.")
            return
        
        # Read recent daily logs
        for log_file in sorted(log_dir.glob("*.jsonl"))[-days:]:
            date = log_file.stem
            sessions = []
            
            try:
                with open(log_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        sessions.append(json.loads(line.strip()))
                
                if sessions:
                    daily_logs.append((date, sessions))
            except Exception as e:
                print(f"Error reading {log_file}: {e}")
        
        if not daily_logs:
            print("No data found for analysis.")
            return
        
        # Analyze data
        total_sessions = 0
        total_execution_time = 0
        complexity_counts = {"HIGH": 0, "MEDIUM": 0, "LAV": 0}
        avg_confidences = []
        avg_chunks = []
        
        for date, sessions in daily_logs:
            print(f"\n📅 {date}: {len(sessions)} sessions")
            
            day_execution_time = sum(s['execution_time'] for s in sessions)
            day_avg_confidence = sum(s['average_confidence'] for s in sessions) / len(sessions)
            day_avg_chunks = sum(s['total_chunks'] for s in sessions) / len(sessions)
            
            print(f"   Total execution time: {day_execution_time:.1f}s")
            print(f"   Average confidence: {day_avg_confidence:.2f}")
            print(f"   Average chunks per query: {day_avg_chunks:.1f}")
            
            for session in sessions:
                total_sessions += 1
                total_execution_time += session['execution_time']
                complexity_counts[session['complexity']] += 1
                avg_confidences.append(session['average_confidence'])
                avg_chunks.append(session['total_chunks'])
        
        # Overall statistics
        print(f"\n📊 OVERALL STATISTICS:")
        print(f"   Total sessions: {total_sessions}")
        print(f"   Total execution time: {total_execution_time:.1f}s")
        print(f"   Average per query: {total_execution_time/total_sessions:.1f}s")
        print(f"   Average confidence: {sum(avg_confidences)/len(avg_confidences):.2f}")
        print(f"   Average chunks per query: {sum(avg_chunks)/len(avg_chunks):.1f}")
        print()
        print(f"   Complexity distribution:")
        for complexity, count in complexity_counts.items():
            percentage = (count / total_sessions) * 100
            print(f"     {complexity}: {count} ({percentage:.1f}%)")
    
    def search_sessions(self, keyword: str):
        """Search sessions by keyword in query"""
        print(f"🔍 SEARCHING SESSIONS FOR: '{keyword}'")
        print("=" * 60)
        
        sessions = self.logger.list_recent_sessions(100)  # Search last 100
        matches = [s for s in sessions if keyword.lower() in s['query'].lower()]
        
        if not matches:
            print(f"No sessions found containing '{keyword}'")
            return
        
        for i, session in enumerate(matches, 1):
            timestamp = datetime.fromisoformat(session['timestamp']).strftime("%Y-%m-%d %H:%M:%S")
            print(f"{i}. {session['session_id']} ({timestamp})")
            print(f"   Query: {session['query']}")
            print(f"   Complexity: {session['complexity']} | Duration: {session['execution_time']:.1f}s")
            print(f"   📄 Complete Markdown: {session['markdown_file']}")
            print()

def main():
    parser = argparse.ArgumentParser(description="Multi-hop RAG Log Viewer (Single File Version)")
    parser.add_argument("--log-dir", default="logs", help="Log directory path")
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # List sessions
    list_parser = subparsers.add_parser('list', help='List recent sessions')
    list_parser.add_argument('--limit', type=int, default=20, help='Number of sessions to show')
    
    # Show session
    show_parser = subparsers.add_parser('show', help='Show session summary')
    show_parser.add_argument('session_id', help='Session ID to show')
    
    # Show markdown
    md_parser = subparsers.add_parser('markdown', help='Show complete markdown log')
    md_parser.add_argument('session_id', help='Session ID to show')
    md_parser.add_argument('--browser', action='store_true', help='Open in browser')
    
    # Show hop section
    hop_parser = subparsers.add_parser('hop', help='Show specific hop section')
    hop_parser.add_argument('session_id', help='Session ID')
    hop_parser.add_argument('hop_number', type=int, help='Hop number')
    
    # Performance analysis
    perf_parser = subparsers.add_parser('performance', help='Analyze performance')
    perf_parser.add_argument('--days', type=int, default=7, help='Number of days to analyze')
    
    # Search sessions
    search_parser = subparsers.add_parser('search', help='Search sessions by keyword')
    search_parser.add_argument('keyword', help='Keyword to search for')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    viewer = LogViewer(args.log_dir)
    
    if args.command == 'list':
        viewer.list_sessions(args.limit)
    elif args.command == 'show':
        viewer.show_session_summary(args.session_id)
    elif args.command == 'markdown':
        if args.browser:
            viewer.open_markdown_in_browser(args.session_id)
        else:
            viewer.show_markdown_log(args.session_id)
    elif args.command == 'hop':
        viewer.show_hop_section(args.session_id, args.hop_number)
    elif args.command == 'performance':
        viewer.analyze_performance(args.days)
    elif args.command == 'search':
        viewer.search_sessions(args.keyword)

if __name__ == "__main__":
    main() 