#!/usr/bin/env python3
"""
HETZNER KONFIGURATION EKSEMPLER
Forskellige måder at konfigurere forbindelse til Hetzner server
"""

from core.rag_system.config.database_config import DatabaseConfig

# ===============================================
# METODE 1: Environment Variable Placeholder
# ===============================================

import os

def setup_hetzner_with_env_var():
    """Use environment variable for Hetzner URL"""
    
    # Set environment variable
    os.environ["WEAVIATE_URL"] = "http://37.27.205.43:8080"
    
    # DatabaseConfig will automatically use it
    config = DatabaseConfig.from_env()
    print(f"✅ Using env var: {config.weaviate_url}")
    
    return config

# ===============================================
# METODE 2: Custom Hetzner Config Class
# ===============================================

def create_custom_hetzner_config():
    """Create custom configuration for different Hetzner setups"""
    
    class HetznerConfig:
        # Production Hetzner server
        PRODUCTION = DatabaseConfig(
            weaviate_url="http://37.27.205.43:8080",
            weaviate_api_key=None,
            connection_timeout=15,
            cache_enabled=True
        )
        
        # Development/Test Hetzner
        DEVELOPMENT = DatabaseConfig(
            weaviate_url="http://37.27.205.43:8080",
            weaviate_api_key=None,
            connection_timeout=10,
            cache_enabled=False  # For testing
        )
        
        # Local fallback
        LOCAL = DatabaseConfig(
            weaviate_url="http://localhost:8080",
            weaviate_api_key=None,
            connection_timeout=5
        )
    
    return HetznerConfig

# ===============================================
# METODE 3: Dynamic Configuration Function
# ===============================================

def get_database_config(environment: str = "production"):
    """Get database config based on environment"""
    
    configs = {
        "production": DatabaseConfig.hetzner_production(),
        "hetzner": DatabaseConfig.hetzner_production(),
        "local": DatabaseConfig.local_development(),
        "development": DatabaseConfig.local_development()
    }
    
    return configs.get(environment, DatabaseConfig.hetzner_production())

# ===============================================
# METODE 4: AI-Agent Terminal Configuration
# ===============================================

def configure_ai_agent_terminal_for_hetzner():
    """Configure AI-Agent Terminal with different database options"""
    
    class AIAgentTerminalWithConfig:
        def __init__(self, database_environment="hetzner"):
            # Get database config
            self.db_config = get_database_config(database_environment)
            print(f"🌐 AI-Agent using: {self.db_config.weaviate_url}")
            
            # Initialize components with config
            self.initialize_components_with_config()
        
        def initialize_components_with_config(self):
            """Initialize components with specific database config"""
            try:
                # RAG Adapter with config
                from core.ai_agent.tools.rag_adapter import RAGAdapter
                self.rag_adapter = RAGAdapter()  # Already uses Hetzner by default
                
                # SimpleRAG with config
                from core.rag_system.simple_rag import SimpleRAG, RAGConfig
                rag_config = RAGConfig(verbose=False)
                self.simple_rag = SimpleRAG(rag_config)  # Already uses Hetzner by default
                
                # SearchEngine with explicit URL
                from core.rag_system.search import SearchEngine
                self.search_engine = SearchEngine(
                    weaviate_url=self.db_config.weaviate_url,
                    verbose=False
                )
                
                print("✅ All components configured for Hetzner")
                
            except Exception as e:
                print(f"❌ Configuration error: {e}")
                raise
    
    return AIAgentTerminalWithConfig

# ===============================================
# METODE 5: Configuration File Approach
# ===============================================

def create_config_file_approach():
    """Use configuration file for Hetzner settings"""
    
    import json
    
    # Create config file
    config_data = {
        "database": {
            "production": {
                "url": "http://37.27.205.43:8080",
                "api_key": None,
                "timeout": 15,
                "cache_enabled": True
            },
            "development": {
                "url": "http://localhost:8080", 
                "api_key": None,
                "timeout": 5,
                "cache_enabled": False
            }
        },
        "current_environment": "production"
    }
    
    # Save config
    with open("config/database_environments.json", "w") as f:
        json.dump(config_data, f, indent=2)
    
    print("✅ Created config/database_environments.json")
    
    # Load and use config
    def load_database_config():
        try:
            with open("config/database_environments.json", "r") as f:
                config = json.load(f)
            
            env = config["current_environment"]
            db_config = config["database"][env]
            
            return DatabaseConfig(
                weaviate_url=db_config["url"],
                weaviate_api_key=db_config.get("api_key"),
                connection_timeout=db_config["timeout"],
                cache_enabled=db_config["cache_enabled"]
            )
        except Exception as e:
            print(f"⚠️ Config file error, using Hetzner default: {e}")
            return DatabaseConfig.hetzner_production()
    
    return load_database_config

# ===============================================
# SIMPLE PLACEHOLDER EXAMPLE
# ===============================================

def simple_hetzner_placeholder():
    """Simplest way to use Hetzner as placeholder"""
    
    # Option 1: Just use the existing method (RECOMMENDED)
    config = DatabaseConfig.hetzner_production()
    print(f"Simple Hetzner: {config.weaviate_url}")
    
    # Option 2: Environment variable override
    import os
    os.environ["HETZNER_SERVER"] = "37.27.205.43"
    hetzner_url = f"http://{os.environ.get('HETZNER_SERVER', 'localhost')}:8080"
    print(f"Env-based Hetzner: {hetzner_url}")
    
    # Option 3: Simple function
    def get_hetzner_url(use_hetzner=True):
        if use_hetzner:
            return "http://37.27.205.43:8080"  # Hetzner placeholder
        else:
            return "http://localhost:8080"     # Local fallback
    
    url = get_hetzner_url(use_hetzner=True)
    print(f"Function-based: {url}")

# ===============================================
# DEMONSTRATION
# ===============================================

if __name__ == "__main__":
    print("🌐 HETZNER KONFIGURATION EKSEMPLER")
    print("=" * 40)
    
    print("\n1️⃣ Environment Variable Method:")
    setup_hetzner_with_env_var()
    
    print("\n2️⃣ Custom Config Class:")
    HetznerConfig = create_custom_hetzner_config()
    print(f"Production: {HetznerConfig.PRODUCTION.weaviate_url}")
    print(f"Development: {HetznerConfig.DEVELOPMENT.weaviate_url}")
    
    print("\n3️⃣ Dynamic Configuration:")
    prod_config = get_database_config("production")
    local_config = get_database_config("local")
    print(f"Production: {prod_config.weaviate_url}")
    print(f"Local: {local_config.weaviate_url}")
    
    print("\n4️⃣ Simple Placeholders:")
    simple_hetzner_placeholder()
    
    print("\n✅ All methods demonstrated!")
    print("💡 Recommendation: Use DatabaseConfig.hetzner_production() - it's already perfect!") 