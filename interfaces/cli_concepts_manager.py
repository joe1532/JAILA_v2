#!/usr/bin/env python3
"""
CLI interface for managing legal concepts and synonyms
Quick command-line tool for adding and managing juridical terms
"""

import argparse
import yaml
import json
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime

class CLIConceptsManager:
    """Command-line interface for legal concepts management"""
    
    def __init__(self):
        self.config_dir = Path("config")
        self.config_dir.mkdir(exist_ok=True)
        
        # File paths
        self.manual_concepts_file = self.config_dir / "manual_legal_concepts.yaml"
        self.user_additions_file = self.config_dir / "user_concept_additions.yaml"
        self.keywords_file = self.config_dir / "legal_keywords.yaml"
        
        # Load existing data
        self.manual_concepts = self._load_manual_concepts()
        self.user_additions = self._load_user_additions()
        self.keywords = self._load_keywords()
    
    def _load_manual_concepts(self) -> Dict[str, List[str]]:
        """Load manually defined concepts"""
        if self.manual_concepts_file.exists():
            with open(self.manual_concepts_file, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f) or {}
        return {
            'skattepligt': ['fuldt skattepligtig', 'begrænset skattepligtig', 'skattesubjekt'],
            'bopæl': ['hjemsted', 'bolig', 'ophold', 'tilknytning'],
            'indkomst': ['løn', 'honorar', 'provision', 'bonus', 'naturalydelser'],
            'fradrag': ['ligningsmæssigt fradrag', 'standardfradrag', 'bundfradrag'],
            'koordination': ['dobbeltbeskatning', 'udlandslempelse', 'creditlempelse']
        }
    
    def _load_user_additions(self) -> Dict[str, Dict]:
        """Load user additions with metadata"""
        if self.user_additions_file.exists():
            with open(self.user_additions_file, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f) or {}
        return {}
    
    def _load_keywords(self) -> Dict[str, List[str]]:
        """Load legal keywords by category"""
        if self.keywords_file.exists():
            with open(self.keywords_file, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f) or {}
        return {
            'skattelovgivning': ['skat', 'afgift', 'moms', 'told'],
            'personer': ['fysisk person', 'juridisk person', 'selskab'],
            'geografi': ['Danmark', 'udland', 'EU', 'tredjeland'],
            'tid': ['skatteår', 'indkomstår', 'opgørelsesperiode']
        }
    
    def save_all(self):
        """Save all data to files"""
        with open(self.manual_concepts_file, 'w', encoding='utf-8') as f:
            yaml.dump(self.manual_concepts, f, default_flow_style=False, allow_unicode=True)
        
        with open(self.user_additions_file, 'w', encoding='utf-8') as f:
            yaml.dump(self.user_additions, f, default_flow_style=False, allow_unicode=True)
        
        with open(self.keywords_file, 'w', encoding='utf-8') as f:
            yaml.dump(self.keywords, f, default_flow_style=False, allow_unicode=True)
    
    def list_concepts(self):
        """List all concepts and their synonyms"""
        print("\n🔍 JURIDISKE KONCEPTER:")
        print("=" * 50)
        
        for concept, synonyms in self.manual_concepts.items():
            print(f"\n📂 {concept.upper()} ({len(synonyms)} synonymer):")
            for i, synonym in enumerate(synonyms, 1):
                print(f"   {i:2d}. {synonym}")
        
        print(f"\nTotal: {len(self.manual_concepts)} koncepter")
    
    def add_synonym(self, concept: str, synonym: str):
        """Add synonym to existing concept"""
        if concept not in self.manual_concepts:
            print(f"❌ Koncept '{concept}' findes ikke.")
            print(f"Tilgængelige koncepter: {', '.join(self.manual_concepts.keys())}")
            return False
        
        if synonym in self.manual_concepts[concept]:
            print(f"⚠️  Synonym '{synonym}' findes allerede i '{concept}'")
            return False
        
        self.manual_concepts[concept].append(synonym)
        
        # Track addition
        addition_key = f"{concept}:{synonym}"
        self.user_additions[addition_key] = {
            'concept': concept,
            'term': synonym,
            'source': 'cli',
            'added_date': datetime.now().isoformat(),
            'status': 'active'
        }
        
        self.save_all()
        print(f"✅ Tilføjet '{synonym}' til koncept '{concept}'")
        return True
    
    def create_concept(self, concept: str, synonyms: List[str]):
        """Create new concept with synonyms"""
        if concept in self.manual_concepts:
            print(f"❌ Koncept '{concept}' findes allerede!")
            return False
        
        self.manual_concepts[concept] = synonyms
        
        # Track additions
        for synonym in synonyms:
            addition_key = f"{concept}:{synonym}"
            self.user_additions[addition_key] = {
                'concept': concept,
                'term': synonym,
                'source': 'cli',
                'added_date': datetime.now().isoformat(),
                'status': 'active'
            }
        
        self.save_all()
        print(f"✅ Oprettet nyt koncept '{concept}' med {len(synonyms)} synonymer")
        return True
    
    def remove_synonym(self, concept: str, synonym: str):
        """Remove synonym from concept"""
        if concept not in self.manual_concepts:
            print(f"❌ Koncept '{concept}' findes ikke.")
            return False
        
        if synonym not in self.manual_concepts[concept]:
            print(f"❌ Synonym '{synonym}' findes ikke i '{concept}'")
            return False
        
        self.manual_concepts[concept].remove(synonym)
        
        # Mark as removed in additions
        addition_key = f"{concept}:{synonym}"
        if addition_key in self.user_additions:
            self.user_additions[addition_key]['status'] = 'removed'
            self.user_additions[addition_key]['removed_date'] = datetime.now().isoformat()
        
        self.save_all()
        print(f"✅ Fjernet '{synonym}' fra koncept '{concept}'")
        return True
    
    def search_synonym(self, search_term: str):
        """Search for synonyms across all concepts"""
        search_lower = search_term.lower()
        results = []
        
        for concept, synonyms in self.manual_concepts.items():
            for synonym in synonyms:
                if search_lower in synonym.lower():
                    results.append((concept, synonym))
        
        if results:
            print(f"\n🔍 Søgeresultater for '{search_term}':")
            print("=" * 40)
            for concept, synonym in results:
                print(f"  📂 {concept}: '{synonym}'")
        else:
            print(f"❌ Ingen resultater fundet for '{search_term}'")
    
    def show_stats(self):
        """Show statistics about concepts"""
        total_concepts = len(self.manual_concepts)
        total_synonyms = sum(len(synonyms) for synonyms in self.manual_concepts.values())
        total_keywords = sum(len(keywords) for keywords in self.keywords.values())
        total_additions = len(self.user_additions)
        
        print("\n📊 STATISTIK:")
        print("=" * 30)
        print(f"Koncepter:      {total_concepts:3d}")
        print(f"Synonymer:      {total_synonyms:3d}")
        print(f"Nøgleord:       {total_keywords:3d}")
        print(f"Tilføjelser:    {total_additions:3d}")

def main():
    """Main CLI function"""
    parser = argparse.ArgumentParser(description="CLI til administration af juridiske koncepter")
    
    subparsers = parser.add_subparsers(dest='command', help='Tilgængelige kommandoer')
    
    # List command
    subparsers.add_parser('list', help='Vis alle koncepter og synonymer')
    
    # Add synonym command
    add_parser = subparsers.add_parser('add', help='Tilføj synonym til eksisterende koncept')
    add_parser.add_argument('concept', help='Konceptnavn')
    add_parser.add_argument('synonym', help='Synonym der skal tilføjes')
    
    # Create concept command
    create_parser = subparsers.add_parser('create', help='Opret nyt koncept')
    create_parser.add_argument('concept', help='Konceptnavn')
    create_parser.add_argument('synonyms', help='Kommasepareret liste af synonymer')
    
    # Remove synonym command
    remove_parser = subparsers.add_parser('remove', help='Fjern synonym fra koncept')
    remove_parser.add_argument('concept', help='Konceptnavn')
    remove_parser.add_argument('synonym', help='Synonym der skal fjernes')
    
    # Search command
    search_parser = subparsers.add_parser('search', help='Søg efter synonymer')
    search_parser.add_argument('term', help='Søgeterm')
    
    # Stats command
    subparsers.add_parser('stats', help='Vis statistik')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    # Initialize manager
    manager = CLIConceptsManager()
    
    # Execute commands
    if args.command == 'list':
        manager.list_concepts()
    elif args.command == 'add':
        manager.add_synonym(args.concept, args.synonym)
    elif args.command == 'create':
        synonyms = [s.strip() for s in args.synonyms.split(',')]
        manager.create_concept(args.concept, synonyms)
    elif args.command == 'remove':
        manager.remove_synonym(args.concept, args.synonym)
    elif args.command == 'search':
        manager.search_synonym(args.term)
    elif args.command == 'stats':
        manager.show_stats()

if __name__ == "__main__":
    main()