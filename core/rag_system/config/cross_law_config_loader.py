#!/usr/bin/env python3
"""
Cross-Law Configuration Loader
Loads persistent cross-law relations from YAML configuration
"""

import yaml
import os
from typing import List, Dict, Any
from pathlib import Path

# Import the relation classes
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from core.retrieval.multi_domain_graph_retriever import CrossLawRelation, CrossLawRelationType

class CrossLawConfigLoader:
    """Loads cross-law relations from YAML configuration file"""
    
    def __init__(self, config_path: str = None):
        """
        Initialize the config loader
        
        Args:
            config_path: Path to the YAML config file. If None, uses default path.
        """
        if config_path is None:
            # Default path relative to project root
            project_root = Path(__file__).parent.parent.parent
            config_path = project_root / "config" / "cross_law_relations.yaml"
        
        self.config_path = Path(config_path)
        self.config_data = None
        
    def load_config(self) -> Dict[str, Any]:
        """
        Load the YAML configuration file
        
        Returns:
            Dictionary containing the configuration data
        """
        try:
            if not self.config_path.exists():
                raise FileNotFoundError(f"Configuration file not found: {self.config_path}")
            
            with open(self.config_path, 'r', encoding='utf-8') as file:
                self.config_data = yaml.safe_load(file)
            
            print(f"✅ Loaded cross-law configuration from: {self.config_path}")
            return self.config_data
            
        except Exception as e:
            print(f"❌ Error loading configuration: {e}")
            return {}
    
    def get_cross_law_relations(self) -> List[CrossLawRelation]:
        """
        Convert YAML configuration to CrossLawRelation objects
        
        Returns:
            List of CrossLawRelation objects
        """
        if self.config_data is None:
            self.load_config()
        
        if not self.config_data or 'cross_law_relations' not in self.config_data:
            print("⚠️ No cross-law relations found in configuration")
            return []
        
        relations = []
        
        for relation_data in self.config_data['cross_law_relations']:
            try:
                # Convert string relation type to enum
                relation_type_str = relation_data.get('relation_type', 'COORDINATION')
                relation_type = CrossLawRelationType(relation_type_str)
                
                # Create CrossLawRelation object
                relation = CrossLawRelation(
                    source_law=relation_data['source_law'],
                    source_entity=relation_data['source_entity'],
                    target_law=relation_data['target_law'],
                    target_entity=relation_data['target_entity'],
                    relation_type=relation_type,
                    strength=relation_data.get('strength', 0.5),
                    explanation=relation_data.get('explanation', ''),
                    legal_basis=relation_data.get('legal_basis', '')
                )
                
                relations.append(relation)
                
                # Add bidirectional relation if specified
                if relation_data.get('bidirectional', False):
                    bidirectional_relation = CrossLawRelation(
                        source_law=relation_data['target_law'],
                        source_entity=relation_data['target_entity'],
                        target_law=relation_data['source_law'],
                        target_entity=relation_data['source_entity'],
                        relation_type=relation_type,
                        strength=relation_data.get('strength', 0.5),
                        explanation=f"Omvendt relation: {relation_data.get('explanation', '')}",
                        legal_basis=relation_data.get('legal_basis', '')
                    )
                    relations.append(bidirectional_relation)
                
            except Exception as e:
                print(f"⚠️ Error processing relation {relation_data}: {e}")
                continue
        
        print(f"✅ Loaded {len(relations)} cross-law relations from configuration")
        return relations
    
    def get_metadata(self) -> Dict[str, Any]:
        """
        Get metadata from configuration
        
        Returns:
            Dictionary containing metadata
        """
        if self.config_data is None:
            self.load_config()
        
        return self.config_data.get('metadata', {})
    
    def get_relation_types(self) -> Dict[str, str]:
        """
        Get relation type definitions
        
        Returns:
            Dictionary mapping relation types to descriptions
        """
        if self.config_data is None:
            self.load_config()
        
        return self.config_data.get('relation_types', {})
    
    def get_strength_levels(self) -> Dict[str, str]:
        """
        Get strength level definitions
        
        Returns:
            Dictionary mapping strength ranges to descriptions
        """
        if self.config_data is None:
            self.load_config()
        
        return self.config_data.get('strength_levels', {})
    
    def validate_config(self) -> bool:
        """
        Validate the configuration file
        
        Returns:
            True if configuration is valid, False otherwise
        """
        if self.config_data is None:
            self.load_config()
        
        if not self.config_data:
            return False
        
        # Check required sections
        required_sections = ['cross_law_relations']
        for section in required_sections:
            if section not in self.config_data:
                print(f"❌ Missing required section: {section}")
                return False
        
        # Validate each relation
        for i, relation in enumerate(self.config_data['cross_law_relations']):
            required_fields = ['source_law', 'source_entity', 'target_law', 'target_entity']
            for field in required_fields:
                if field not in relation:
                    print(f"❌ Relation {i}: Missing required field: {field}")
                    return False
        
        print("✅ Configuration validation passed")
        return True

def test_config_loader():
    """Test function for the configuration loader"""
    print("🧪 TESTING CROSS-LAW CONFIG LOADER")
    print("=" * 50)
    
    loader = CrossLawConfigLoader()
    
    # Test loading
    config = loader.load_config()
    print(f"📊 Configuration loaded: {bool(config)}")
    
    # Test validation
    is_valid = loader.validate_config()
    print(f"✅ Configuration valid: {is_valid}")
    
    # Test relation loading
    relations = loader.get_cross_law_relations()
    print(f"📋 Relations loaded: {len(relations)}")
    
    # Show first few relations
    for i, relation in enumerate(relations[:3]):
        print(f"   {i+1}. {relation.source_entity} ({relation.source_law}) ↔ {relation.target_entity} ({relation.target_law})")
    
    # Test metadata
    metadata = loader.get_metadata()
    print(f"📄 Metadata: {metadata.get('version', 'N/A')} - {metadata.get('total_relations', 0)} relations")

if __name__ == "__main__":
    test_config_loader() 