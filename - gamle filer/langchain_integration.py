"""
Integration med LangChain for juridisk RAG-system med multihop.
Dette modul giver adgang til avancerede RAG-funktioner via LangChain med mulighed for at udføre 
multihop-forespørgsler, som giver mere sofistikeret juridisk informationshentning.

BEMÆRK: Dette er en wrapper-fil for at sikre bagudkompatibilitet.
Den faktiske kode er nu modulariseret i JAILA-pakken.
"""
import os
import json
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv

# Import alle funktioner fra JAILA-modulet
from JAILA import juridisk_søgning, multihop_juridisk_søgning, hybrid_søgning, check_weaviate_connection
from JAILA.connections import get_vector_store, get_weaviate_client, DummyVectorStore, DummyRetriever
from JAILA.config import weaviate_url, CLASS_NAME, METADATA_FIELDS, openai_api_key
from JAILA.test import test_integration, run_tests
from JAILA.utils import split_text_into_chunks
from JAILA.prompts import create_multihop_prompt_templates, create_qa_prompt_template

# For at sikre bagudkompatibilitet
load_dotenv()

# Eksporter alle funktioner, så de er tilgængelige fra denne fil
__all__ = [
    'juridisk_søgning',
    'multihop_juridisk_søgning',
    'hybrid_søgning',
    'check_weaviate_connection',
    'get_vector_store',
    'get_weaviate_client',
    'split_text_into_chunks',
    'create_multihop_prompt_templates',
    'create_qa_prompt_template',
    'test_integration',
    'weaviate_url',
    'CLASS_NAME',
    'METADATA_FIELDS'
]

# Kør tests, hvis denne fil køres direkte
if __name__ == "__main__":
    # Vis info om opdateringen
    print("Bemærk: langchain_integration.py er nu en wrapper omkring JAILA-modulet.")
    print("Din kode skulle fortsætte med at fungere som før, men for nye projekter anbefales det at importere direkte fra JAILA.")
    print("Eksempel:")
    print("""
    from JAILA import multihop_juridisk_søgning
    
    # Håndtering af brugerinput
    query = st.text_input("Stil et juridisk spørgsmål:")
    if st.button("Søg med multihop RAG"):
        result = multihop_juridisk_søgning(query)
        st.write(result["answer"])
    """)
    print("\nTester nu JAILA-integration...\n")
    
    # Kør test-funktionen fra JAILA
    run_tests()
