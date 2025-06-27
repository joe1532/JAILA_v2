#!/usr/bin/env python3
"""
Test chunk quality med hybrid metode - hvad finder RAG systemet faktisk?
"""

import os
import sys
import json

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.llm.llm_manager import LLMManager, LLMConfig
from core.analysis.query_analyzer import QueryAnalyzer
from core.analysis.hybrid_prompt import build_hybrid_prompt
from core.search import SearchEngine

def test_chunk_quality():
    """Test hvilke chunks hybrid metoden faktisk finder"""
    
    query = "En dansk skatteborger udstationeres af sin arbejdsgiver til Tyskland i 7 måneder og udlejer i samme periode sin danske helårsbolig via en platform. Personen modtager både løn fra den danske arbejdsgiver og lejeindtægt fra boligen. Hvordan skal vedkommendes løn og lejeindtægt beskattes efter Kildeskatteloven og Ligningsloven, og er der mulighed for bundfradrag?"
    
    print("CHUNK QUALITY TEST - HYBRID METODE")
    print("=" * 60)
    print(f"Query: {query}")
    print("\n" + "=" * 60)
    
    try:
        # Initialize components
        llm_config = LLMConfig()
        llm_manager = LLMManager(llm_config)
        analyzer = QueryAnalyzer()
        search_engine = SearchEngine(verbose=True)
        
        # Test connection
        if not search_engine.test_connection():
            print("❌ Weaviate connection failed")
            return
        
        # Step 1: Analyze query og generer subqueries
        print("🔍 STEP 1: QUERY DECOMPOSITION")
        print("-" * 40)
        
        analysis = analyzer.analyze_query(query)
        hybrid_prompt = build_hybrid_prompt(query, analysis, "multi_concept")
        
        response = llm_manager.generate(prompt=hybrid_prompt)
        
        # Parse subqueries
        try:
            json_content = response.content.strip()
            if "```json" in json_content:
                json_content = json_content.split("```json")[1].split("```")[0]
            elif "```" in json_content:
                json_content = json_content.split("```")[1].split("```")[0]
                
            data = json.loads(json_content.strip())
            subqueries = data.get('subqueries', [])
            
            print(f"Generated {len(subqueries)} subqueries:")
            for i, sq in enumerate(subqueries, 1):
                print(f"{i}. {sq.get('emneområde', 'N/A')}: {sq.get('query', 'N/A')}")
            
        except json.JSONDecodeError as e:
            print(f"JSON parsing failed: {e}")
            return
        
        # Step 2: Retrieve chunks for each subquery
        print(f"\n🔍 STEP 2: CHUNK RETRIEVAL FOR EACH SUBQUERY")
        print("=" * 60)
        
        all_chunks = []
        chunk_sources = {}
        
        for i, subquery in enumerate(subqueries, 1):
            sq_text = subquery.get('query', '')
            sq_topic = subquery.get('emneområde', 'N/A')
            
            print(f"\nSubquery {i}: {sq_topic}")
            print(f"Query: {sq_text}")
            print("-" * 50)
            
            # Retrieve chunks using search engine
            chunks = search_engine.search(sq_text, limit=4, search_type="auto")
            
            print(f"Found {len(chunks)} chunks:")
            
            for j, chunk in enumerate(chunks, 1):
                # Extract key info from chunk
                paragraph = chunk.get('paragraph', 'N/A')
                law_number = chunk.get('law_number', 'N/A')
                search_method = chunk.get('search_method', 'N/A')
                source_file = chunk.get('source_file', 'N/A')
                
                # Determine source law
                if 'Kildeskatteloven' in source_file or 'kildeskatteloven' in source_file.lower():
                    source_law = "Kildeskatteloven"
                elif 'Ligningsloven' in source_file or 'ligningsloven' in source_file.lower():
                    source_law = "Ligningsloven"
                elif 'LBK nr. 55' in law_number:
                    source_law = "Kildeskatteloven"
                elif 'LBK nr. 42' in law_number:
                    source_law = "Ligningsloven"
                else:
                    source_law = source_file
                
                content = chunk.get('text', '')[:200] + "..." if len(chunk.get('text', '')) > 200 else chunk.get('text', '')
                distance = chunk.get('distance', 0)
                certainty = chunk.get('certainty', 0)
                
                print(f"  {j}. {source_law} {paragraph} (method: {search_method})")
                print(f"     Content: {content}")
                print(f"     Relevance: distance={distance:.3f}, certainty={certainty:.3f}")
                print()
                
                # Track chunk info
                chunk_info = {
                    'subquery_topic': sq_topic,
                    'source_law': source_law,
                    'paragraph': paragraph,
                    'content': chunk.get('text', ''),
                    'search_method': search_method,
                    'distance': distance,
                    'from_subquery': i
                }
                all_chunks.append(chunk_info)
                
                # Track sources
                if source_law not in chunk_sources:
                    chunk_sources[source_law] = 0
                chunk_sources[source_law] += 1
        
        # Step 3: Analyze chunk quality
        print(f"\n📊 STEP 3: CHUNK QUALITY ANALYSIS")
        print("=" * 60)
        
        print(f"Total chunks retrieved: {len(all_chunks)}")
        print(f"Unique law sources: {list(chunk_sources.keys())}")
        
        print(f"\nSource distribution:")
        for source, count in chunk_sources.items():
            print(f"  {source}: {count} chunks")
        
        # Search method distribution
        method_counts = {}
        for chunk in all_chunks:
            method = chunk['search_method']
            method_counts[method] = method_counts.get(method, 0) + 1
        
        print(f"\nSearch method distribution:")
        for method, count in method_counts.items():
            print(f"  {method}: {count} chunks")
        
        # Key legal concepts we should find
        expected_concepts = {
            'skattepligt_udland': ['183 dage', 'udstationering', 'bopæl', 'ophold', 'udland'],
            'platform_udlejning': ['platform', 'udlejning', 'lejeindtægt', 'ejendom'],
            'international_beskatning': ['dobbeltbeskatning', 'Tyskland', 'udenlandsk'],
            'bundfradrag': ['bundfradrag', 'fradrag', 'udgifter'],
            'arbejdsgiver_løn': ['arbejdsgiver', 'løn', 'lønindkomst']
        }
        
        print(f"\n🎯 KEY CONCEPT COVERAGE:")
        print("-" * 30)
        
        for concept, keywords in expected_concepts.items():
            found_chunks = []
            for chunk in all_chunks:
                content_lower = chunk['content'].lower()
                if any(keyword.lower() in content_lower for keyword in keywords):
                    found_chunks.append(chunk)
            
            print(f"{concept}: {len(found_chunks)} chunks found")
            if found_chunks:
                for chunk in found_chunks[:2]:  # Show top 2
                    print(f"  - {chunk['source_law']} {chunk['paragraph']} (from {chunk['subquery_topic']})")
        
        # Critical missing analysis
        print(f"\n⚠️ CRITICAL MISSING ANALYSIS:")
        print("-" * 35)
        
        # Check for specific important paragraphs
        critical_paragraphs = {
            '§ 1': 'Grundlæggende skattepligt',
            '§ 2': 'Begrænset skattepligt',  
            '§ 15 A': 'Lejeværdi/lejeindtægt',
            '§ 9 E': 'Udlandsfradrag'
        }
        
        found_critical = {}
        for chunk in all_chunks:
            paragraph = chunk['paragraph']
            for critical, description in critical_paragraphs.items():
                if critical in paragraph:
                    found_critical[critical] = chunk
        
        print(f"Critical paragraphs found:")
        for critical, description in critical_paragraphs.items():
            if critical in found_critical:
                chunk = found_critical[critical]
                print(f"✅ {critical} ({description}) - {chunk['source_law']} via {chunk['subquery_topic']}")
            else:
                print(f"❌ {critical} ({description}) - MISSING!")
        
        # Success criteria
        print(f"\n🏆 SUCCESS CRITERIA:")
        print("-" * 25)
        
        success_score = 0
        total_criteria = 5
        
        # 1. Both laws represented
        if 'Kildeskatteloven' in chunk_sources and 'Ligningsloven' in chunk_sources:
            print("✅ Both Kildeskatteloven and Ligningsloven represented")
            success_score += 1
        else:
            print("❌ Missing one of the main laws")
        
        # 2. International taxation concepts
        intl_chunks = [c for c in all_chunks if any(term in c['content'].lower() for term in ['udland', 'tyskland', 'udstationering', '183', 'bopæl'])]
        if intl_chunks:
            print(f"✅ International taxation concepts found ({len(intl_chunks)} chunks)")
            success_score += 1
        else:
            print("❌ No international taxation concepts found")
        
        # 3. Property rental concepts
        property_chunks = [c for c in all_chunks if any(term in c['content'].lower() for term in ['lejeindtægt', 'udlejning', 'ejendom', 'bolig'])]
        if property_chunks:
            print(f"✅ Property rental concepts found ({len(property_chunks)} chunks)")
            success_score += 1
        else:
            print("❌ No property rental concepts found")
        
        # 4. Reasonable total number of chunks
        if 8 <= len(all_chunks) <= 20:
            print(f"✅ Reasonable number of chunks ({len(all_chunks)})")
            success_score += 1
        else:
            print(f"⚠️ Too many/few chunks ({len(all_chunks)})")
        
        # 5. Multiple search methods used
        if len(method_counts) >= 2:
            print(f"✅ Multiple search methods used: {list(method_counts.keys())}")
            success_score += 1
        else:
            print(f"⚠️ Only one search method used: {list(method_counts.keys())}")
        
        final_score = (success_score / total_criteria) * 100
        print(f"\nFINAL CHUNK QUALITY SCORE: {final_score:.0f}%")
        
        if final_score >= 80:
            print("🎉 EXCELLENT chunk quality! RAG retrieval er meget effektiv")
        elif final_score >= 60:
            print("✅ GOOD chunk quality! System finder relevante bestemmelser")
        elif final_score >= 40:
            print("⚠️ MODERATE chunk quality! Nogle forbedringer nødvendige")
        else:
            print("❌ POOR chunk quality! Større forbedringer nødvendige")
            
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_chunk_quality() 