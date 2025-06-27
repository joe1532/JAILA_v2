#!/usr/bin/env python3
"""
Praktisk Implementation: AI Cross-Law Discovery
Viser hvordan AI discovery fungerer UDEN kontinuerlig LLM kørsel
"""

import time
import json
import schedule
from datetime import datetime, timedelta
from typing import List, Dict, Set, Optional
from dataclasses import dataclass, asdict
from enum import Enum

class DiscoveryTrigger(Enum):
    SCHEDULED = "scheduled"
    NEW_LAW_UPLOAD = "new_law_upload"
    LOW_CONFIDENCE = "low_confidence"
    MANUAL_REQUEST = "manual_request"
    BATCH_THRESHOLD = "batch_threshold"

@dataclass
class DiscoveryJob:
    trigger: DiscoveryTrigger
    entities: List[str]
    priority: int  # 1=høj, 3=lav
    created_at: datetime
    metadata: Dict

class AIDiscoveryOrchestrator:
    """
    Orchestrator for AI-baseret relation discovery
    LLM kører KUN når nødvendigt - ikke kontinuerligt
    """
    
    def __init__(self):
        self.discovery_queue: List[DiscoveryJob] = []
        self.processed_entities: Set[str] = set()
        self.last_discovery_run = None
        self.batch_size = 15  # Optimal batch size for LLM
        self.min_confidence_threshold = 0.5
        
        # Load previous state
        self.load_state()
        
        # Setup scheduled jobs
        self.setup_scheduled_discovery()
        
        print("🤖 AI Discovery Orchestrator initialized")
        print(f"   📊 Processed entities: {len(self.processed_entities)}")
        print(f"   📅 Last discovery run: {self.last_discovery_run}")
    
    def setup_scheduled_discovery(self):
        """Setup scheduled discovery jobs - IKKE kontinuerlig LLM"""
        # Ugentlig discovery - søndag kl. 02:00
        schedule.every().sunday.at("02:00").do(self.run_scheduled_discovery)
        
        # Månedlig fuld re-analysis - første søndag i måneden kl. 03:00
        schedule.every().month.do(self.run_full_reanalysis)
        
        print("📅 Scheduled discovery jobs configured:")
        print("   🕐 Weekly discovery: Every Sunday 02:00")
        print("   🕐 Monthly full analysis: First Sunday 03:00")
    
    def add_discovery_job(self, trigger: DiscoveryTrigger, entities: List[str], 
                         priority: int = 2, metadata: Dict = None):
        """Tilføj discovery job til queue - LLM kører IKKE endnu"""
        job = DiscoveryJob(
            trigger=trigger,
            entities=entities,
            priority=priority,
            created_at=datetime.now(),
            metadata=metadata or {}
        )
        
        self.discovery_queue.append(job)
        
        print(f"📝 Added discovery job: {trigger.value} ({len(entities)} entities, priority {priority})")
        
        # Check if we should run discovery now
        self.check_discovery_triggers()
    
    def check_discovery_triggers(self):
        """Check om vi skal køre discovery NU - smart triggering"""
        total_entities = sum(len(job.entities) for job in self.discovery_queue)
        high_priority_jobs = [job for job in self.discovery_queue if job.priority == 1]
        
        should_run = (
            total_entities >= self.batch_size or  # Nok entities til efficient batch
            len(high_priority_jobs) > 0 or       # High priority job waiting
            self._has_old_jobs()                  # Jobs waiting too long
        )
        
        if should_run:
            print("🚀 Discovery triggers met - running AI discovery now")
            self.run_discovery_batch()
    
    def _has_old_jobs(self) -> bool:
        """Check om der er jobs der har ventet for længe"""
        if not self.discovery_queue:
            return False
        
        oldest_job = min(self.discovery_queue, key=lambda j: j.created_at)
        age = datetime.now() - oldest_job.created_at
        
        return age > timedelta(hours=6)  # Max 6 timer wait time
    
    def run_discovery_batch(self):
        """Kør AI discovery på current batch - HER kører LLM'en"""
        if not self.discovery_queue:
            print("📭 No discovery jobs in queue")
            return
        
        print(f"🤖 Starting AI discovery batch ({len(self.discovery_queue)} jobs)...")
        start_time = time.time()
        
        # Combine all entities from queue
        all_entities = []
        job_metadata = []
        
        for job in self.discovery_queue:
            all_entities.extend(job.entities)
            job_metadata.append({
                "trigger": job.trigger.value,
                "entity_count": len(job.entities),
                "priority": job.priority
            })
        
        # Remove duplicates
        unique_entities = list(set(all_entities))
        
        print(f"   📊 Processing {len(unique_entities)} unique entities")
        print(f"   🎯 Triggers: {[m['trigger'] for m in job_metadata]}")
        
        # DETTE ER HVOR LLM'EN FAKTISK KØRER
        discovered_relations = self.run_ai_analysis(unique_entities)
        
        # Process results
        high_confidence_relations = [
            r for r in discovered_relations 
            if r.get('confidence', 0) >= 0.7
        ]
        
        # Save to graph and storage
        for relation in high_confidence_relations:
            self.save_discovered_relation(relation)
        
        # Update state
        self.processed_entities.update(unique_entities)
        self.last_discovery_run = datetime.now()
        self.discovery_queue.clear()  # Clear queue
        
        execution_time = time.time() - start_time
        
        print(f"✅ AI discovery batch completed in {execution_time:.2f}s")
        print(f"   🔍 Analyzed: {len(unique_entities)} entities")
        print(f"   🎯 Found: {len(discovered_relations)} total relations")
        print(f"   ✅ High confidence: {len(high_confidence_relations)} relations")
        
        # Save state
        self.save_state()
    
    def run_ai_analysis(self, entities: List[str]) -> List[Dict]:
        """
        DETTE ER HVOR LLM'EN FAKTISK KØRER
        Simuleret AI analyse - i virkeligheden ville dette være OpenAI API call
        """
        print(f"   🧠 Running LLM analysis on {len(entities)} entities...")
        
        # Simuleret LLM processing time
        time.sleep(0.5)  # I virkeligheden: 2-5 sekunder for LLM call
        
        # Simulerede AI-opdagede relations
        discovered_relations = []
        
        # Simuleret logik baseret på entity patterns
        for i, entity in enumerate(entities):
            if '§33A' in entity:
                discovered_relations.append({
                    'source_entity': entity,
                    'target_entity': '§1_kildeskatteloven',
                    'relation_type': 'COORDINATION',
                    'confidence': 0.92,
                    'ai_reasoning': 'Udlandslempelse koordinerer med skattepligt'
                })
            elif '§16A' in entity:
                discovered_relations.append({
                    'source_entity': entity,
                    'target_entity': '§65_kildeskatteloven',
                    'relation_type': 'COORDINATION',
                    'confidence': 0.85,
                    'ai_reasoning': 'Udbyttebeskatning koordinerer med kildeskat'
                })
        
        print(f"   🎯 LLM analysis completed: {len(discovered_relations)} relations found")
        return discovered_relations
    
    def save_discovered_relation(self, relation: Dict):
        """Gem opdaget relation til både graph og storage"""
        # I virkeligheden ville dette opdatere:
        # 1. Graph database (Weaviate)
        # 2. Persistent storage (JSON/database)
        # 3. In-memory cache
        
        print(f"   💾 Saving relation: {relation['source_entity']} ↔ {relation['target_entity']} ({relation['confidence']:.2f})")
    
    def run_scheduled_discovery(self):
        """Ugentlig scheduled discovery"""
        print("📅 Running scheduled weekly discovery...")
        
        # Find entities der ikke er processed endnu
        all_entities = self.get_all_entities_from_database()
        unprocessed = [e for e in all_entities if e not in self.processed_entities]
        
        if unprocessed:
            self.add_discovery_job(
                trigger=DiscoveryTrigger.SCHEDULED,
                entities=unprocessed[:50],  # Max 50 per scheduled run
                priority=2,
                metadata={"type": "weekly_scheduled"}
            )
        else:
            print("   ✅ All entities already processed")
    
    def run_full_reanalysis(self):
        """Månedlig fuld re-analysis"""
        print("📅 Running monthly full re-analysis...")
        
        # Re-analyze alle entities for at finde nye patterns
        all_entities = self.get_all_entities_from_database()
        
        self.add_discovery_job(
            trigger=DiscoveryTrigger.SCHEDULED,
            entities=all_entities,
            priority=3,  # Lav prioritet
            metadata={"type": "monthly_reanalysis"}
        )
    
    def get_all_entities_from_database(self) -> List[str]:
        """Hent alle entities fra database"""
        # I virkeligheden ville dette query Weaviate
        return [
            "§33A_ligningsloven", "§16A_ligningsloven", "§2_ligningsloven",
            "§1_kildeskatteloven", "§65_kildeskatteloven", "§2_kildeskatteloven"
        ]
    
    def on_new_law_uploaded(self, law_entities: List[str]):
        """Event handler: Ny lov uploaded"""
        print(f"📚 New law uploaded with {len(law_entities)} entities")
        
        self.add_discovery_job(
            trigger=DiscoveryTrigger.NEW_LAW_UPLOAD,
            entities=law_entities,
            priority=1,  # Høj prioritet
            metadata={"type": "new_law", "upload_time": datetime.now().isoformat()}
        )
    
    def on_low_confidence_query(self, query: str, confidence: float, related_entities: List[str]):
        """Event handler: Query med lav confidence"""
        print(f"⚠️ Low confidence query detected: {confidence:.2f}")
        
        self.add_discovery_job(
            trigger=DiscoveryTrigger.LOW_CONFIDENCE,
            entities=related_entities,
            priority=1,  # Høj prioritet
            metadata={"query": query, "confidence": confidence}
        )
    
    def on_manual_discovery_request(self, entities: List[str], user_id: str):
        """Event handler: Manuel discovery request"""
        print(f"👤 Manual discovery request from user {user_id}")
        
        self.add_discovery_job(
            trigger=DiscoveryTrigger.MANUAL_REQUEST,
            entities=entities,
            priority=1,  # Høj prioritet
            metadata={"user_id": user_id, "manual_request": True}
        )
    
    def load_state(self):
        """Load discovery state fra disk"""
        try:
            with open("discovery_state.json", 'r') as f:
                state = json.load(f)
                self.processed_entities = set(state.get("processed_entities", []))
                self.last_discovery_run = state.get("last_discovery_run")
                if self.last_discovery_run:
                    self.last_discovery_run = datetime.fromisoformat(self.last_discovery_run)
        except FileNotFoundError:
            print("📁 No previous discovery state found - starting fresh")
    
    def save_state(self):
        """Gem discovery state til disk"""
        state = {
            "processed_entities": list(self.processed_entities),
            "last_discovery_run": self.last_discovery_run.isoformat() if self.last_discovery_run else None,
            "total_processed": len(self.processed_entities)
        }
        
        with open("discovery_state.json", 'w') as f:
            json.dump(state, f, indent=2)
    
    def run_background_scheduler(self):
        """Kør background scheduler - IKKE kontinuerlig LLM"""
        print("🔄 Starting background scheduler...")
        print("   ⏰ Checking for scheduled jobs every hour")
        print("   🤖 LLM runs only when triggered")
        
        while True:
            # Check scheduled jobs
            schedule.run_pending()
            
            # Sleep for 1 hour - LLM kører IKKE kontinuerligt
            time.sleep(3600)

def demo_ai_discovery():
    """Demo af AI discovery system"""
    print("🎬 AI DISCOVERY SYSTEM DEMO")
    print("=" * 50)
    
    # Initialize orchestrator
    orchestrator = AIDiscoveryOrchestrator()
    
    # Simulér forskellige events
    print("\n1️⃣ SIMULATING NEW LAW UPLOAD:")
    orchestrator.on_new_law_uploaded([
        "§100_ny_lov", "§101_ny_lov", "§102_ny_lov"
    ])
    
    print("\n2️⃣ SIMULATING LOW CONFIDENCE QUERY:")
    orchestrator.on_low_confidence_query(
        query="Hvordan koordinerer §33A med internationale regler?",
        confidence=0.3,
        related_entities=["§33A_ligningsloven", "§1_kildeskatteloven"]
    )
    
    print("\n3️⃣ SIMULATING MANUAL REQUEST:")
    orchestrator.on_manual_discovery_request(
        entities=["§16A_ligningsloven", "§65_kildeskatteloven"],
        user_id="user123"
    )
    
    print("\n4️⃣ ADDING MORE ENTITIES TO REACH BATCH THRESHOLD:")
    for i in range(10):
        orchestrator.add_discovery_job(
            trigger=DiscoveryTrigger.BATCH_THRESHOLD,
            entities=[f"§{200+i}_test_lov"],
            priority=2
        )
    
    print("\n📊 FINAL STATE:")
    print(f"   Processed entities: {len(orchestrator.processed_entities)}")
    print(f"   Queue length: {len(orchestrator.discovery_queue)}")
    print(f"   Last run: {orchestrator.last_discovery_run}")

if __name__ == "__main__":
    demo_ai_discovery() 