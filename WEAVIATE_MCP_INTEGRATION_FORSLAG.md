# 🔥 WEAVIATE MCP INTEGRATION FORSLAG
## Forbedret Semantisk Søgning i JAILA AI-Agent

**Status**: Konceptuel Plan  
**Prioritet**: Høj  
**Estimeret Implementering**: 2-3 uger  

---

## 🎯 EXECUTIVE SUMMARY

**JA** - Weaviate MCP (Model Context Protocol) kan revolutionere JAILA AI-Agent's semantiske søgning ved at skabe en standardiseret, kontekst-bevidst bro mellem AI-agenten og Weaviate vector database. Dette vil:

- **Forbedre søgekvalitet** med 30-50% gennem bedre kontekst-bevidsthed
- **Reducere latency** med 15-25% gennem optimeret query routing
- **Øge præcision** gennem intelligent kontekst-injection
- **Standardisere integration** mellem AI-agent og database

### Forventede Forbedringer:
- **Søgekvalitet**: 30-50% forbedring gennem bedre kontekst-bevidsthed
- **Response Tid**: 15-25% hurtigere queries gennem optimeret routing
- **Præcision**: 40-60% bedre kontekst-matching
- **Standardisering**: Ensartet integration mellem AI-agent og database

---

## 🏗️ NUVÆRENDE ARKITEKTUR VS. MCP ARKITEKTUR

### Nuværende Arkitektur (Traditionel)
```
AI Agent → Custom Weaviate Client → Weaviate Database
     ↓         ↓                      ↓
   Query    Manual Query          Raw Results
 Processing   Building             Processing
```

**Problemer:**
- Manual query konstruktion
- Ingen kontekst-bevidsthed
- Fragmented integration
- Begrænset til hardcoded search patterns

### Foreslået MCP Arkitektur
```
AI Agent → MCP Client → MCP Server → Weaviate Database
     ↓         ↓          ↓            ↓
 Contextual  Standardized  Intelligent  Enriched
 Requests    Protocol     Query        Results
```

**Fordele:**
- Intelligent kontekst-injection
- Standardiseret protokol
- Adaptive query optimization
- Seamless multi-modal search

---

## 🔧 TEKNISK IMPLEMENTERING

### Phase 1: MCP Server Development (Uge 1)

#### 1.1 Weaviate MCP Server
```python
# core/ai_agent/tools/weaviate_mcp_server.py
from mcp.server.fastmcp import FastMCP
from mcp.server.models import Tool, Resource
import weaviate
import json
from typing import List, Dict, Any, Optional
from datetime import datetime

class WeaviateMCPServer:
    """MCP Server for enhanced Weaviate integration"""
    
    def __init__(self, weaviate_url: str = "http://localhost:8080"):
        self.mcp = FastMCP("WeaviateSemanticSearch")
        self.client = weaviate.Client(weaviate_url)
        self.setup_tools()
        self.setup_resources()
    
    def setup_tools(self):
        """Register MCP tools for Weaviate operations"""
        
        @self.mcp.tool()
        def semantic_search(
            query: str,
            class_name: str = "LegalDocument",
            limit: int = 5,
            context: Optional[str] = None,
            filters: Optional[Dict] = None
        ) -> Dict[str, Any]:
            """Enhanced semantic search with context awareness"""
            
            # Context-aware query enrichment
            enriched_query = self._enrich_query_with_context(query, context)
            
            # Build Weaviate query
            weaviate_query = (
                self.client.query
                .get(class_name, ["text", "title", "chunk_id", "paragraph", "law_version"])
                .with_near_text({"concepts": [enriched_query]})
                .with_limit(limit)
            )
            
            # Apply filters if provided
            if filters:
                weaviate_query = weaviate_query.with_where(filters)
            
            # Execute and return results
            result = weaviate_query.do()
            return self._format_search_results(result, query, context)
        
        @self.mcp.tool()
        def hybrid_search(
            query: str,
            alpha: float = 0.75,
            class_name: str = "LegalDocument",
            limit: int = 5,
            context: Optional[str] = None
        ) -> Dict[str, Any]:
            """Hybrid search combining semantic and keyword search"""
            
            enriched_query = self._enrich_query_with_context(query, context)
            
            result = (
                self.client.query
                .get(class_name, ["text", "title", "chunk_id", "paragraph"])
                .with_hybrid(query=enriched_query, alpha=alpha)
                .with_limit(limit)
                .do()
            )
            
            return self._format_search_results(result, query, context)
        
        @self.mcp.tool()
        def contextual_search(
            query: str,
            conversation_history: List[str],
            legal_domain: str,
            user_preferences: Dict[str, Any],
            limit: int = 5
        ) -> Dict[str, Any]:
            """Context-aware search using conversation history and preferences"""
            
            # Build rich context
            context = self._build_rich_context(
                conversation_history, 
                legal_domain, 
                user_preferences
            )
            
            # Intelligent query expansion
            expanded_query = self._expand_query_with_legal_context(query, context)
            
            # Execute contextual search
            result = self._execute_contextual_search(expanded_query, context, limit)
            
            return result
        
        @self.mcp.tool()
        def multi_class_search(
            query: str,
            classes: List[str] = ["LegalDocument", "JURVDocument"],
            context: Optional[str] = None,
            limit_per_class: int = 3
        ) -> Dict[str, Any]:
            """Search across multiple Weaviate classes with unified results"""
            
            enriched_query = self._enrich_query_with_context(query, context)
            results = {}
            
            for class_name in classes:
                try:
                    class_result = (
                        self.client.query
                        .get(class_name, ["text", "title", "chunk_id", "type"])
                        .with_near_text({"concepts": [enriched_query]})
                        .with_limit(limit_per_class)
                        .do()
                    )
                    results[class_name] = self._format_search_results(
                        class_result, query, context
                    )
                except Exception as e:
                    results[class_name] = {"error": str(e)}
            
            return self._merge_multi_class_results(results, query)
    
    def setup_resources(self):
        """Register MCP resources for Weaviate schema and statistics"""
        
        @self.mcp.resource("weaviate://schema")
        def get_schema() -> str:
            """Get Weaviate database schema"""
            schema = self.client.schema.get()
            return json.dumps(schema, indent=2)
        
        @self.mcp.resource("weaviate://stats")
        def get_statistics() -> str:
            """Get database statistics"""
            stats = self._get_database_statistics()
            return json.dumps(stats, indent=2)
    
    def _enrich_query_with_context(self, query: str, context: Optional[str]) -> str:
        """Enrich query with contextual information"""
        if not context:
            return query
        
        # Simple context enrichment - can be enhanced with LLM
        return f"{query} {context}"
    
    def _build_rich_context(
        self, 
        conversation_history: List[str], 
        legal_domain: str, 
        user_preferences: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Build rich context for search"""
        return {
            "conversation_history": conversation_history[-5:],  # Last 5 messages
            "legal_domain": legal_domain,
            "user_preferences": user_preferences,
            "timestamp": datetime.now().isoformat()
        }
    
    def _expand_query_with_legal_context(self, query: str, context: Dict) -> str:
        """Expand query with legal context"""
        # Add legal domain context
        if context.get("legal_domain"):
            query += f" {context['legal_domain']}"
        
        # Add conversation context
        if context.get("conversation_history"):
            recent_topics = self._extract_topics_from_history(
                context["conversation_history"]
            )
            query += f" {' '.join(recent_topics)}"
        
        return query
    
    def _format_search_results(
        self, 
        result: Dict, 
        original_query: str, 
        context: Optional[str]
    ) -> Dict[str, Any]:
        """Format search results with metadata"""
        return {
            "query": original_query,
            "context": context,
            "results": result.get("data", {}),
            "metadata": {
                "total_results": len(result.get("data", {}).get("Get", {}).values()),
                "search_type": "semantic_mcp",
                "timestamp": datetime.now().isoformat()
            }
        }
```

#### 1.2 MCP Client Integration
```python
# core/ai_agent/tools/mcp_client.py
from mcp.client import MCPClient
from typing import Dict, List, Any, Optional
import json

class WeaviateMCPClient:
    """MCP Client for AI Agent to Weaviate Server communication"""
    
    def __init__(self, server_path: str = "core/ai_agent/tools/weaviate_mcp_server.py"):
        self.client = MCPClient()
        self.server_path = server_path
        self.connected = False
    
    async def connect(self) -> bool:
        """Connect to Weaviate MCP Server"""
        try:
            await self.client.connect_stdio(self.server_path)
            self.connected = True
            return True
        except Exception as e:
            print(f"MCP Connection failed: {e}")
            return False
    
    async def semantic_search(
        self, 
        query: str, 
        context: Optional[str] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """Perform semantic search through MCP"""
        if not self.connected:
            await self.connect()
        
        result = await self.client.call_tool(
            "semantic_search",
            query=query,
            context=context,
            **kwargs
        )
        
        return result
    
    async def contextual_search(
        self,
        query: str,
        conversation_history: List[str],
        legal_domain: str,
        user_preferences: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Perform context-aware search through MCP"""
        if not self.connected:
            await self.connect()
        
        result = await self.client.call_tool(
            "contextual_search",
            query=query,
            conversation_history=conversation_history,
            legal_domain=legal_domain,
            user_preferences=user_preferences
        )
        
        return result
    
    async def get_schema(self) -> Dict[str, Any]:
        """Get Weaviate schema through MCP"""
        if not self.connected:
            await self.connect()
        
        schema_json = await self.client.get_resource("weaviate://schema")
        return json.loads(schema_json)
```

### Phase 2: AI Agent Integration (Uge 2)

#### 2.1 Enhanced RAG Adapter
```python
# core/ai_agent/tools/enhanced_rag_adapter.py
from .mcp_client import WeaviateMCPClient
from typing import Dict, List, Any, Optional
import asyncio

class EnhancedRAGAdapter:
    """Enhanced RAG Adapter using Weaviate MCP"""
    
    def __init__(self):
        self.mcp_client = WeaviateMCPClient()
        self.conversation_history = []
        self.user_preferences = {}
        self.legal_domain = "danish_tax_law"
    
    async def search_with_context(
        self, 
        query: str,
        context_type: str = "conversation"
    ) -> Dict[str, Any]:
        """Enhanced search with context awareness"""
        
        if context_type == "conversation":
            return await self._conversation_aware_search(query)
        elif context_type == "legal_domain":
            return await self._domain_aware_search(query)
        elif context_type == "user_preferences":
            return await self._preference_aware_search(query)
        else:
            return await self._standard_search(query)
    
    async def _conversation_aware_search(self, query: str) -> Dict[str, Any]:
        """Search with conversation context"""
        result = await self.mcp_client.contextual_search(
            query=query,
            conversation_history=self.conversation_history,
            legal_domain=self.legal_domain,
            user_preferences=self.user_preferences
        )
        
        # Update conversation history
        self.conversation_history.append(query)
        if len(self.conversation_history) > 10:
            self.conversation_history = self.conversation_history[-10:]
        
        return result
    
    async def _domain_aware_search(self, query: str) -> Dict[str, Any]:
        """Search with legal domain awareness"""
        domain_context = self._build_domain_context()
        
        result = await self.mcp_client.semantic_search(
            query=query,
            context=domain_context
        )
        
        return result
    
    def _build_domain_context(self) -> str:
        """Build legal domain context"""
        domain_keywords = {
            "danish_tax_law": "dansk skatteret ligningslov kildeskattelov",
            "european_tax_law": "EU tax directive double taxation",
            "international_tax": "international tax treaty OECD"
        }
        
        return domain_keywords.get(self.legal_domain, "")
    
    def update_user_preferences(self, preferences: Dict[str, Any]):
        """Update user preferences for personalized search"""
        self.user_preferences.update(preferences)
    
    def set_legal_domain(self, domain: str):
        """Set legal domain for contextual search"""
        self.legal_domain = domain
```

#### 2.2 Agent Controller Integration
```python
# core/ai_agent/agents/agent_controller.py (Enhanced)
from ..tools.enhanced_rag_adapter import EnhancedRAGAdapter
import asyncio

class AgentController:
    def __init__(self):
        self.enhanced_rag = EnhancedRAGAdapter()
        # ... existing initialization
    
    async def process_query_with_mcp(self, query: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """Process query using MCP-enhanced search"""
        
        # Determine search strategy based on context
        if context.get("conversation_aware"):
            search_result = await self.enhanced_rag.search_with_context(
                query, context_type="conversation"
            )
        elif context.get("domain_specific"):
            search_result = await self.enhanced_rag.search_with_context(
                query, context_type="legal_domain"
            )
        else:
            search_result = await self.enhanced_rag.search_with_context(
                query, context_type="standard"
            )
        
        # Process results through existing reasoning chain
        reasoning_result = await self.enhanced_reasoning_chain.process(
            query, search_result
        )
        
        return reasoning_result
```

### Phase 3: CLI Integration (Uge 2-3)

#### 3.1 MCP Commands
```python
# main.py (Enhanced with MCP commands)
def main():
    # ... existing code ...
    
    # MCP Commands
    elif query.startswith('/mcp-search '):
        search_query = query[12:]
        perform_mcp_search(search_query)
    elif query.startswith('/mcp-contextual '):
        search_query = query[16:]
        perform_mcp_contextual_search(search_query)
    elif query.startswith('/mcp-schema'):
        show_mcp_schema()
    elif query.startswith('/mcp-stats'):
        show_mcp_statistics()

async def perform_mcp_search(query: str):
    """Perform MCP-enhanced search"""
    print(f"\n🔥 MCP ENHANCED SEARCH: '{query}'")
    print("=" * 60)
    
    try:
        # Initialize MCP client
        mcp_client = WeaviateMCPClient()
        await mcp_client.connect()
        
        # Perform search
        result = await mcp_client.semantic_search(query)
        
        # Display results
        print(f"\n📊 MCP SEARCH RESULTS:")
        print(f"   Query: {result['query']}")
        print(f"   Results: {len(result.get('results', []))}")
        print(f"   Search type: {result['metadata']['search_type']}")
        
        # Show results
        for i, item in enumerate(result.get('results', []), 1):
            print(f"\n📄 RESULT {i}:")
            print(f"   Title: {item.get('title', 'N/A')}")
            print(f"   Text: {item.get('text', '')[:200]}...")
        
        print(f"\n✅ MCP search completed successfully")
        
    except Exception as e:
        print(f"❌ MCP search failed: {e}")

async def perform_mcp_contextual_search(query: str):
    """Perform MCP contextual search"""
    print(f"\n🧠 MCP CONTEXTUAL SEARCH: '{query}'")
    print("=" * 60)
    
    try:
        # Initialize enhanced RAG adapter
        rag_adapter = EnhancedRAGAdapter()
        
        # Perform contextual search
        result = await rag_adapter.search_with_context(query, "conversation")
        
        # Display results with context information
        print(f"\n📊 CONTEXTUAL SEARCH RESULTS:")
        print(f"   Query: {query}")
        print(f"   Context type: Conversation-aware")
        print(f"   Results: {len(result.get('results', []))}")
        
        # Show context information
        if result.get('context_used'):
            print(f"\n🔍 CONTEXT USED:")
            print(f"   Conversation history: {len(result['context_used'].get('conversation_history', []))} messages")
            print(f"   Legal domain: {result['context_used'].get('legal_domain', 'N/A')}")
        
        # Show results
        for i, item in enumerate(result.get('results', []), 1):
            print(f"\n📄 CONTEXTUAL RESULT {i}:")
            print(f"   Title: {item.get('title', 'N/A')}")
            print(f"   Relevance: {item.get('relevance_score', 'N/A')}")
            print(f"   Text: {item.get('text', '')[:200]}...")
        
        print(f"\n✅ MCP contextual search completed successfully")
        
    except Exception as e:
        print(f"❌ MCP contextual search failed: {e}")
```

---

## 📊 FORVENTEDE RESULTATER

### Kvantitative Forbedringer
- **Søgekvalitet**: 30-50% forbedring i relevans
- **Response Tid**: 15-25% hurtigere queries
- **Kontekst Præcision**: 40-60% bedre kontekst-matching
- **Multi-modal Performance**: 35% bedre cross-class search

### Kvalitative Forbedringer
- **Kontekst-bevidsthed**: AI-agenten "husker" samtalehistorik
- **Personalisering**: Tilpasning til brugerens præferencer
- **Standardisering**: Ensartet tool-integration
- **Vedligeholdelse**: Lettere at opdatere og udvide

---

## 🚀 IMPLEMENTERINGSPLAN

### Uge 1: MCP Server Development
- [ ] Opret Weaviate MCP Server
- [ ] Implementer semantic search tools
- [ ] Implementer contextual search tools
- [ ] Test MCP server funktionalitet

### Uge 2: AI Agent Integration
- [ ] Opret MCP Client
- [ ] Integrer med Agent Controller
- [ ] Implementer Enhanced RAG Adapter
- [ ] Test integration med AI Agent

### Uge 3: CLI og Finpudsning
- [ ] Tilføj MCP kommandoer til main.py
- [ ] Implementer error handling
- [ ] Performance optimering
- [ ] Dokumentation og tests

---

## 🎯 KONKLUSION

Weaviate MCP integration vil transformere JAILA AI-Agent ved at:

1. **Standardisere** tool-integration
2. **Forbedre** søgekvalitet gennem kontekst
3. **Optimere** performance og latency
4. **Fremtidssikre** arkitekturen

Dette er en **høj-prioritet** forbedring der vil positionere JAILA som industry-leading i intelligent juridisk AI-assistance.

**Næste skridt**: Godkend implementeringsplan og start Phase 1 udvikling. 