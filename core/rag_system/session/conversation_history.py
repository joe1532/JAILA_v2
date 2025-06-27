#!/usr/bin/env python3
"""
Conversation History - Track conversation context and history
"""

import time
from typing import List, Dict, Optional, Any
from dataclasses import dataclass
from enum import Enum

class TurnType(Enum):
    """Types of conversation turns"""
    USER_QUESTION = "user_question"
    SYSTEM_ANSWER = "system_answer"
    CLARIFICATION_REQUEST = "clarification_request"
    CLARIFICATION_RESPONSE = "clarification_response"

@dataclass
class ConversationTurn:
    """Single turn in conversation"""
    turn_id: str
    turn_type: TurnType
    content: str
    timestamp: float
    metadata: Dict[str, Any]
    
    # Analysis data
    complexity: Optional[str] = None
    search_strategy: Optional[str] = None
    documents_used: int = 0
    generation_time: float = 0.0
    tokens_used: int = 0
    cost: float = 0.0

class ConversationHistory:
    """
    Manage conversation history and context for RAG sessions
    """
    
    def __init__(self, session_id: str, max_turns: int = 50, verbose: bool = False):
        """
        Initialize conversation history
        
        Args:
            session_id: Unique session identifier
            max_turns: Maximum turns to keep in memory
            verbose: Print debug information
        """
        self.session_id = session_id
        self.max_turns = max_turns
        self.verbose = verbose
        
        # Conversation data
        self.turns: List[ConversationTurn] = []
        self.turn_counter = 0
        
        # Context tracking
        self.current_topic: Optional[str] = None
        self.active_legal_areas: List[str] = []
        self.referenced_laws: List[str] = []
        
        # Session statistics
        self.session_stats = {
            "start_time": time.time(),
            "total_questions": 0,
            "total_tokens": 0,
            "total_cost": 0.0,
            "average_response_time": 0.0
        }
        
        if verbose:
            print(f"✅ Conversation History initialized for session: {session_id}")
    
    def add_user_question(self, question: str, metadata: Dict[str, Any] = None) -> str:
        """
        Add user question to history
        
        Args:
            question: User's question
            metadata: Additional metadata
            
        Returns:
            Turn ID
        """
        turn_id = f"turn_{self.turn_counter:03d}"
        self.turn_counter += 1
        
        turn = ConversationTurn(
            turn_id=turn_id,
            turn_type=TurnType.USER_QUESTION,
            content=question,
            timestamp=time.time(),
            metadata=metadata or {}
        )
        
        self._add_turn(turn)
        self.session_stats["total_questions"] += 1
        
        if self.verbose:
            print(f"📝 Added user question: {turn_id}")
        
        return turn_id
    
    def add_system_answer(self, answer: str, turn_id: str, generation_data: Dict[str, Any] = None) -> str:
        """
        Add system answer to history
        
        Args:
            answer: System's answer
            turn_id: Related question turn ID
            generation_data: Data from answer generation
            
        Returns:
            Answer turn ID
        """
        answer_turn_id = f"answer_{self.turn_counter:03d}"
        self.turn_counter += 1
        
        # Extract generation statistics
        gen_data = generation_data or {}
        
        turn = ConversationTurn(
            turn_id=answer_turn_id,
            turn_type=TurnType.SYSTEM_ANSWER,
            content=answer,
            timestamp=time.time(),
            metadata={
                "related_question_turn": turn_id,
                **gen_data.get("metadata", {})
            },
            complexity=gen_data.get("complexity"),
            search_strategy=gen_data.get("search_strategy"),
            documents_used=gen_data.get("documents_used", 0),
            generation_time=gen_data.get("generation_time", 0.0),
            tokens_used=gen_data.get("tokens_used", 0),
            cost=gen_data.get("cost", 0.0)
        )
        
        self._add_turn(turn)
        
        # Update session statistics
        self.session_stats["total_tokens"] += turn.tokens_used
        self.session_stats["total_cost"] += turn.cost
        
        # Update average response time
        total_time = sum(t.generation_time for t in self.turns if t.turn_type == TurnType.SYSTEM_ANSWER)
        answer_count = len([t for t in self.turns if t.turn_type == TurnType.SYSTEM_ANSWER])
        if answer_count > 0:
            self.session_stats["average_response_time"] = total_time / answer_count
        
        if self.verbose:
            print(f"🤖 Added system answer: {answer_turn_id} (cost: ${turn.cost:.4f})")
        
        return answer_turn_id
    
    def add_clarification_request(self, request: str, gaps: List[str] = None) -> str:
        """
        Add clarification request to history
        
        Args:
            request: Clarification request text
            gaps: List of information gaps identified
            
        Returns:
            Turn ID
        """
        turn_id = f"clarify_{self.turn_counter:03d}"
        self.turn_counter += 1
        
        turn = ConversationTurn(
            turn_id=turn_id,
            turn_type=TurnType.CLARIFICATION_REQUEST,
            content=request,
            timestamp=time.time(),
            metadata={
                "information_gaps": gaps or [],
                "requires_user_response": True
            }
        )
        
        self._add_turn(turn)
        
        if self.verbose:
            print(f"❓ Added clarification request: {turn_id}")
        
        return turn_id
    
    def add_clarification_response(self, response: str, clarification_turn_id: str) -> str:
        """
        Add user's clarification response
        
        Args:
            response: User's clarification response
            clarification_turn_id: ID of related clarification request
            
        Returns:
            Turn ID
        """
        turn_id = f"clarify_resp_{self.turn_counter:03d}"
        self.turn_counter += 1
        
        turn = ConversationTurn(
            turn_id=turn_id,
            turn_type=TurnType.CLARIFICATION_RESPONSE,
            content=response,
            timestamp=time.time(),
            metadata={
                "related_clarification_turn": clarification_turn_id
            }
        )
        
        self._add_turn(turn)
        
        if self.verbose:
            print(f"💬 Added clarification response: {turn_id}")
        
        return turn_id
    
    def get_conversation_context(self, max_turns: Optional[int] = None) -> str:
        """
        Get formatted conversation context for LLM
        
        Args:
            max_turns: Maximum turns to include (default: last 10)
            
        Returns:
            Formatted conversation context
        """
        limit = max_turns or min(10, len(self.turns))
        recent_turns = self.turns[-limit:] if limit < len(self.turns) else self.turns
        
        context_lines = []
        context_lines.append("SAMTALE HISTORIK:")
        
        for turn in recent_turns:
            if turn.turn_type == TurnType.USER_QUESTION:
                context_lines.append(f"BRUGER: {turn.content}")
            elif turn.turn_type == TurnType.SYSTEM_ANSWER:
                # Truncate long answers for context
                answer = turn.content[:300] + "..." if len(turn.content) > 300 else turn.content
                context_lines.append(f"SYSTEM: {answer}")
            elif turn.turn_type == TurnType.CLARIFICATION_REQUEST:
                context_lines.append(f"AFKLARING: {turn.content}")
            elif turn.turn_type == TurnType.CLARIFICATION_RESPONSE:
                context_lines.append(f"BRUGER SVAR: {turn.content}")
        
        return "\n".join(context_lines)
    
    def get_recent_questions(self, count: int = 3) -> List[str]:
        """Get recent user questions for context"""
        questions = [turn.content for turn in self.turns 
                    if turn.turn_type == TurnType.USER_QUESTION]
        return questions[-count:] if count < len(questions) else questions
    
    def get_legal_context(self) -> Dict[str, List[str]]:
        """Extract legal context from conversation"""
        # Analyze all turns for legal references
        laws = set()
        areas = set()
        
        for turn in self.turns:
            content = turn.content.lower()
            
            # Extract law references
            if "kildeskat" in content:
                laws.add("Kildeskatteloven")
            if "lignings" in content:
                laws.add("Ligningsloven")
            if "selskabsskat" in content:
                laws.add("Selskabsskatteloven")
            if "moms" in content:
                laws.add("Momsloven")
            
            # Extract legal areas
            if any(term in content for term in ["skattepligt", "indkomst", "skat"]):
                areas.add("Skatteret")
            if any(term in content for term in ["selskab", "virksomhed"]):
                areas.add("Selskabsret")
            if any(term in content for term in ["fradrag", "afskrivning"]):
                areas.add("Fradragsret")
        
        return {
            "referenced_laws": list(laws),
            "legal_areas": list(areas)
        }
    
    def _add_turn(self, turn: ConversationTurn):
        """Add turn and maintain max_turns limit"""
        self.turns.append(turn)
        
        # Remove oldest turns if over limit
        if len(self.turns) > self.max_turns:
            removed = self.turns.pop(0)
            if self.verbose:
                print(f"🗑️ Removed old turn: {removed.turn_id}")
    
    def get_session_summary(self) -> Dict[str, Any]:
        """Get session summary statistics"""
        legal_context = self.get_legal_context()
        
        return {
            "session_id": self.session_id,
            "duration_minutes": (time.time() - self.session_stats["start_time"]) / 60,
            "total_turns": len(self.turns),
            "questions_asked": self.session_stats["total_questions"],
            "total_tokens_used": self.session_stats["total_tokens"],
            "total_cost": self.session_stats["total_cost"],
            "average_response_time": self.session_stats["average_response_time"],
            "legal_context": legal_context
        }
    
    def export_conversation(self) -> Dict[str, Any]:
        """Export complete conversation for analysis"""
        return {
            "session_id": self.session_id,
            "session_stats": self.session_stats,
            "turns": [
                {
                    "turn_id": turn.turn_id,
                    "turn_type": turn.turn_type.value,
                    "content": turn.content,
                    "timestamp": turn.timestamp,
                    "metadata": turn.metadata,
                    "complexity": turn.complexity,
                    "search_strategy": turn.search_strategy,
                    "documents_used": turn.documents_used,
                    "generation_time": turn.generation_time,
                    "tokens_used": turn.tokens_used,
                    "cost": turn.cost
                }
                for turn in self.turns
            ]
        } 