#!/usr/bin/env python3
"""
JAILA RAG - Main Integration Example
Viser hvordan hybrid systemet integreres i main.py
"""

import asyncio
import time
from pathlib import Path

# Import hybrid components
from core.rag_system.orchestrator.integration_manager import HybridIntegrationManager

class JAILAHybridMain:
    """
    Udvider eksisterende main.py med hybrid funktionalitet
    """
    
    def __init__(self):
        self.hybrid_manager = None
        self.is_hybrid_enabled = False
        
        # CLI kommando mapping
        self.hybrid_commands = {
            "/upload-version": self.handle_upload_version,
            "/version-status": self.handle_version_status,
            "/auto-sync": self.handle_auto_sync,
            "/tier-benchmark": self.handle_tier_benchmark,
            "/hybrid-status": self.handle_hybrid_status,
            "/hybrid-enable": self.handle_hybrid_enable,
            "/hybrid-disable": self.handle_hybrid_disable
        }
    
    async def initialize_hybrid_system(self) -> bool:
        """Initialize hybrid system hvis muligt"""
        
        try:
            print("🚀 Initializing JAILA Hybrid System...")
            self.hybrid_manager = HybridIntegrationManager()
            
            if self.hybrid_manager.initialize_system():
                self.is_hybrid_enabled = True
                print("✅ Hybrid system enabled successfully")
                print("📊 Available tiers: Current, Complete, Graph")
                print("🎯 Smart routing: ACTIVE")
                return True
            else:
                print("⚠️  Hybrid system initialization failed - falling back to standard mode")
                return False
                
        except Exception as e:
            print(f"⚠️  Hybrid system not available: {e}")
            print("🔄 Continuing with standard JAILA functionality")
            return False
    
    async def process_query(self, query: str, context: dict = None) -> dict:
        """
        Process query med hybrid routing hvis aktiveret,
        ellers fall back til standard JAILA
        """
        
        if self.is_hybrid_enabled and self.hybrid_manager:
            # Use hybrid processing
            print(f"🎯 Processing with hybrid routing...")
            response = self.hybrid_manager.process_hybrid_query(query, context)
            
            # Display tier information
            if response.get("routing_info"):
                routing = response["routing_info"]
                print(f"   → Routed to: {routing['primary_tier'].upper()} tier")
                print(f"   → Confidence: {routing['confidence']:.2f}")
                print(f"   → Time: {response.get('processing_time_ms', 0)}ms")
                
                if response.get("fallback_used"):
                    print(f"   ⚠️  Fallback used: {response['tier_used']} tier")
            
            return response
        else:
            # Fall back to standard processing
            return await self.process_standard_query(query, context)
    
    async def process_standard_query(self, query: str, context: dict = None) -> dict:
        """Standard JAILA query processing (existing functionality)"""
        
        print("🔍 Processing with standard JAILA...")
        
        # Dette ville være eksisterende main.py logik
        # For nu returner vi mock response
        await asyncio.sleep(0.1)  # Simuler processing
        
        return {
            "success": True,
            "results": ["Standard JAILA response"],
            "processing_mode": "standard",
            "message": "Hybrid system not available - using standard mode"
        }
    
    async def handle_upload_version(self, args: list) -> dict:
        """Handle /upload-version kommando"""
        
        if not self.is_hybrid_enabled:
            return {"error": "Hybrid system not enabled"}
        
        if len(args) < 2:
            return {
                "error": "Usage: /upload-version <law_domain> <jsonl_file_path>",
                "example": "/upload-version aktieavancebeskatningsloven chunks.jsonl"
            }
        
        law_domain = args[0].lower()
        jsonl_file = args[1]
        
        # Validate file exists
        if not Path(jsonl_file).exists():
            return {"error": f"File not found: {jsonl_file}"}
        
        print(f"📤 Uploading new version for {law_domain}...")
        upload_stats = self.hybrid_manager.upload_new_version(jsonl_file, law_domain)
        
        if upload_stats.get("error"):
            return {"error": upload_stats["error"]}
        
        # Display upload statistics
        print("✅ Upload completed successfully!")
        print(f"   📊 Complete tier: {upload_stats['complete_tier']['uploaded']} uploaded")
        print(f"   ⚡ Current tier: {upload_stats['current_tier']['uploaded']} uploaded, {upload_stats['current_tier']['replaced']} replaced")
        print(f"   🔗 Graph tier: {upload_stats['graph_tier']['synced']} synced")
        print(f"   ⏱️  Total time: {upload_stats['total_time']:.2f}s")
        
        if upload_stats.get("version_info"):
            version = upload_stats["version_info"]
            print(f"   📋 Version: {version.get('law_version', 'Unknown')}")
            print(f"   📅 Effective: {version.get('effective_from', 'Unknown')}")
        
        return upload_stats
    
    async def handle_version_status(self, args: list) -> dict:
        """Handle /version-status kommando"""
        
        if not self.is_hybrid_enabled:
            return {"error": "Hybrid system not enabled"}
        
        print("📊 Version Status Across All Tiers")
        print("=" * 50)
        
        status = self.hybrid_manager.get_system_status()
        
        # Display database info
        db_info = status.get("database_info", {})
        print(f"🗄️  Database: {'✅ Connected' if db_info.get('connected') else '❌ Disconnected'}")
        print(f"🏗️  Schemas: {'✅ Ready' if db_info.get('schemas_ready') else '❌ Not Ready'}")
        
        # Display active domains
        active_domains = db_info.get("active_domains", [])
        print(f"📚 Active Domains: {', '.join(active_domains)}")
        
        # Display performance metrics
        perf = status.get("performance_metrics", {})
        print(f"\n📈 Performance Metrics:")
        print(f"   Total Queries: {perf.get('total_queries_processed', 0)}")
        print(f"   Avg Response: {perf.get('average_response_time_ms', 0)}ms")
        print(f"   Routing Accuracy: {perf.get('routing_accuracy_percent', 0)}%")
        print(f"   Fallback Usage: {perf.get('fallback_usage_percent', 0)}%")
        
        # Display tier usage
        tier_usage = perf.get("tier_usage_distribution", {})
        if tier_usage:
            print(f"\n🎯 Tier Usage Distribution:")
            for tier, percentage in tier_usage.items():
                print(f"   {tier.title()}: {percentage:.1f}%")
        
        return status
    
    async def handle_auto_sync(self, args: list) -> dict:
        """Handle /auto-sync kommando"""
        
        if not self.is_hybrid_enabled:
            return {"error": "Hybrid system not enabled"}
        
        if len(args) < 1:
            return {
                "error": "Usage: /auto-sync <law_domain>",
                "example": "/auto-sync ligningsloven"
            }
        
        law_domain = args[0].lower()
        
        print(f"🔄 Syncing {law_domain} across all tiers...")
        
        # Dette ville trigge manual sync
        # For nu returner vi mock response
        await asyncio.sleep(1)
        
        return {
            "success": True,
            "message": f"Sync completed for {law_domain}",
            "tiers_synced": ["current", "complete", "graph"]
        }
    
    async def handle_tier_benchmark(self, args: list) -> dict:
        """Handle /tier-benchmark kommando"""
        
        if not self.is_hybrid_enabled:
            return {"error": "Hybrid system not enabled"}
        
        if len(args) < 2:
            return {
                "error": "Usage: /tier-benchmark <paragraph> <law_domain>",
                "example": "/tier-benchmark §16 ligningsloven"
            }
        
        paragraph = args[0]
        law_domain = args[1].lower()
        test_query = f"Hvad siger {law_domain}s {paragraph}?"
        
        print(f"🏁 Benchmarking all tiers for: {test_query}")
        print("   Running 5 iterations per tier...")
        
        benchmark_results = self.hybrid_manager.benchmark_tiers(test_query, iterations=5)
        
        # Display benchmark results
        print("\n📊 Benchmark Results:")
        for tier, stats in benchmark_results["benchmark_stats"].items():
            if stats.get("avg_response_time_ms", -1) > 0:
                print(f"   {tier.title()}: {stats['avg_response_time_ms']}ms avg (success: {stats['success_rate_percent']}%)")
            else:
                print(f"   {tier.title()}: ❌ Failed ({stats.get('error', 'Unknown error')})")
        
        return benchmark_results
    
    async def handle_hybrid_status(self, args: list) -> dict:
        """Handle /hybrid-status kommando"""
        
        status_info = {
            "hybrid_enabled": self.is_hybrid_enabled,
            "manager_initialized": self.hybrid_manager is not None
        }
        
        if self.is_hybrid_enabled and self.hybrid_manager:
            system_status = self.hybrid_manager.get_system_status()
            status_info.update(system_status)
            
            print("✅ Hybrid System Status: ACTIVE")
            print(f"   🗄️  Database: {'Connected' if system_status['integration_status']['database_connected'] else 'Disconnected'}")
            print(f"   🎯 Query Routing: {'Active' if system_status['integration_status']['routing_active'] else 'Inactive'}")
            print(f"   📊 Total Queries: {system_status['performance_metrics']['total_queries_processed']}")
            
        else:
            print("⚠️  Hybrid System Status: DISABLED")
            print("   Using standard JAILA functionality")
        
        return status_info
    
    async def handle_hybrid_enable(self, args: list) -> dict:
        """Handle /hybrid-enable kommando"""
        
        if self.is_hybrid_enabled:
            return {"message": "Hybrid system already enabled"}
        
        success = await self.initialize_hybrid_system()
        
        if success:
            return {"message": "Hybrid system enabled successfully"}
        else:
            return {"error": "Failed to enable hybrid system"}
    
    async def handle_hybrid_disable(self, args: list) -> dict:
        """Handle /hybrid-disable kommando"""
        
        if not self.is_hybrid_enabled:
            return {"message": "Hybrid system already disabled"}
        
        self.is_hybrid_enabled = False
        self.hybrid_manager = None
        
        print("⚠️  Hybrid system disabled - using standard JAILA functionality")
        return {"message": "Hybrid system disabled"}
    
    async def process_command(self, command_line: str) -> dict:
        """Process CLI kommando med hybrid support"""
        
        parts = command_line.strip().split()
        if not parts:
            return {"error": "Empty command"}
        
        command = parts[0]
        args = parts[1:] if len(parts) > 1 else []
        
        # Check if it's a hybrid command
        if command in self.hybrid_commands:
            return await self.hybrid_commands[command](args)
        
        # Otherwise process as regular query
        return await self.process_query(command_line)
    
    def display_hybrid_help(self):
        """Display hybrid system hjælp"""
        
        print("\n🎯 JAILA Hybrid System Commands:")
        print("=" * 40)
        print("/upload-version <domain> <file>   - Upload new law version")
        print("/version-status                   - Show version status across tiers")
        print("/auto-sync <domain>               - Manually sync domain across tiers")
        print("/tier-benchmark <§> <domain>      - Benchmark tier performance")
        print("/hybrid-status                    - Show hybrid system status")
        print("/hybrid-enable                    - Enable hybrid system")
        print("/hybrid-disable                   - Disable hybrid system")
        print("\nExamples:")
        print("/upload-version aktieavancebeskatningsloven chunks.jsonl")
        print("/tier-benchmark §16 ligningsloven")
        print("/auto-sync kildeskatteloven")

# Integration eksempel for eksisterende main.py
async def integrate_with_existing_main():
    """
    Eksempel på hvordan hybrid systemet integreres med eksisterende main.py
    """
    
    # Initialize hybrid main
    jaila_hybrid = JAILAHybridMain()
    
    # Try to enable hybrid system
    await jaila_hybrid.initialize_hybrid_system()
    
    # Main loop simulation
    print("\n🎉 JAILA RAG System Ready!")
    print("Type queries or commands. /help for hybrid commands, /quit to exit")
    
    while True:
        try:
            user_input = input("\n💬 JAILA> ").strip()
            
            if user_input.lower() in ["/quit", "exit", "quit"]:
                print("👋 Goodbye!")
                break
            
            if user_input.lower() == "/help":
                jaila_hybrid.display_hybrid_help()
                continue
            
            if not user_input:
                continue
            
            # Process command/query
            start_time = time.time()
            response = await jaila_hybrid.process_command(user_input)
            processing_time = (time.time() - start_time) * 1000
            
            # Display response
            if response.get("success"):
                print(f"✅ Success (processed in {processing_time:.1f}ms)")
                if response.get("results"):
                    for i, result in enumerate(response["results"][:3], 1):
                        if isinstance(result, str):
                            print(f"   {i}. {result[:100]}...")
                        else:
                            print(f"   {i}. {str(result)[:100]}...")
            elif response.get("error"):
                print(f"❌ Error: {response['error']}")
            else:
                print(f"ℹ️  {response.get('message', 'No specific message')}")
            
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Unexpected error: {e}")

if __name__ == "__main__":
    asyncio.run(integrate_with_existing_main()) 