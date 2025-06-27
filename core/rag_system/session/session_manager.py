#!/usr/bin/env python3
"""
Session Manager - Manage user sessions and conversation state
"""

import time
import uuid
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from enum import Enum

from .conversation_history import ConversationHistory

class SessionStatus(Enum):
    """Session status types"""
    ACTIVE = "active"
    PAUSED = "paused"
    EXPIRED = "expired"
    CLOSED = "closed"

@dataclass
class SessionConfig:
    """Configuration for session management"""
    session_timeout_minutes: int = 30
    max_conversations_per_session: int = 50
    auto_save_conversations: bool = True
    enable_session_analytics: bool = True

@dataclass
class Session:
    """User session data"""
    session_id: str
    user_id: Optional[str]
    created_at: float
    last_activity: float
    status: SessionStatus
    conversation_history: ConversationHistory
    session_data: Dict[str, Any]

class SessionManager:
    """
    Manage user sessions and conversation state for JAILA RAG
    """
    
    def __init__(self, config: SessionConfig = None, verbose: bool = False):
        """
        Initialize session manager
        
        Args:
            config: Session configuration
            verbose: Print debug information
        """
        self.config = config or SessionConfig()
        self.verbose = verbose
        
        # Active sessions
        self.sessions: Dict[str, Session] = {}
        
        # Session analytics
        self.analytics = {
            "total_sessions_created": 0,
            "total_sessions_expired": 0,
            "total_conversations": 0,
            "average_session_duration": 0.0
        }
        
        if verbose:
            print("✅ Session Manager initialized")
            print(f"   Session timeout: {self.config.session_timeout_minutes} minutes")
    
    def create_session(self, user_id: Optional[str] = None) -> str:
        """
        Create new user session
        
        Args:
            user_id: Optional user identifier
            
        Returns:
            Session ID
        """
        session_id = str(uuid.uuid4())
        current_time = time.time()
        
        # Create conversation history
        conversation_history = ConversationHistory(
            session_id=session_id,
            max_turns=self.config.max_conversations_per_session,
            verbose=self.verbose
        )
        
        # Create session
        session = Session(
            session_id=session_id,
            user_id=user_id,
            created_at=current_time,
            last_activity=current_time,
            status=SessionStatus.ACTIVE,
            conversation_history=conversation_history,
            session_data={}
        )
        
        self.sessions[session_id] = session
        self.analytics["total_sessions_created"] += 1
        
        if self.verbose:
            print(f"🆕 Created new session: {session_id}")
        
        return session_id
    
    def get_session(self, session_id: str) -> Optional[Session]:
        """
        Get session by ID
        
        Args:
            session_id: Session identifier
            
        Returns:
            Session object or None
        """
        session = self.sessions.get(session_id)
        
        if session:
            # Check if session is expired
            if self._is_session_expired(session):
                self._expire_session(session_id)
                return None
            
            # Update last activity
            session.last_activity = time.time()
        
        return session
    
    def add_conversation_turn(self, session_id: str, question: str, answer: str, 
                            generation_data: Dict[str, Any] = None) -> bool:
        """
        Add conversation turn to session
        
        Args:
            session_id: Session identifier
            question: User question
            answer: System answer
            generation_data: Answer generation data
            
        Returns:
            True if successful
        """
        session = self.get_session(session_id)
        if not session:
            if self.verbose:
                print(f"❌ Session not found: {session_id}")
            return False
        
        # Add question and answer to conversation history
        question_turn_id = session.conversation_history.add_user_question(question)
        answer_turn_id = session.conversation_history.add_system_answer(
            answer, question_turn_id, generation_data
        )
        
        # Update analytics
        self.analytics["total_conversations"] += 1
        
        if self.verbose:
            print(f"💬 Added conversation turn to session: {session_id}")
        
        return True
    
    def add_clarification_request(self, session_id: str, request: str, 
                                 gaps: List[str] = None) -> Optional[str]:
        """
        Add clarification request to session
        
        Args:
            session_id: Session identifier
            request: Clarification request text
            gaps: Information gaps identified
            
        Returns:
            Turn ID if successful
        """
        session = self.get_session(session_id)
        if not session:
            return None
        
        turn_id = session.conversation_history.add_clarification_request(request, gaps)
        
        if self.verbose:
            print(f"❓ Added clarification request to session: {session_id}")
        
        return turn_id
    
    def add_clarification_response(self, session_id: str, response: str, 
                                  clarification_turn_id: str) -> Optional[str]:
        """
        Add clarification response to session
        
        Args:
            session_id: Session identifier
            response: User's clarification response
            clarification_turn_id: Related clarification turn ID
            
        Returns:
            Turn ID if successful
        """
        session = self.get_session(session_id)
        if not session:
            return None
        
        turn_id = session.conversation_history.add_clarification_response(
            response, clarification_turn_id
        )
        
        if self.verbose:
            print(f"💬 Added clarification response to session: {session_id}")
        
        return turn_id
    
    def get_conversation_context(self, session_id: str, max_turns: Optional[int] = None) -> Optional[str]:
        """
        Get conversation context for session
        
        Args:
            session_id: Session identifier
            max_turns: Maximum turns to include
            
        Returns:
            Formatted conversation context
        """
        session = self.get_session(session_id)
        if not session:
            return None
        
        return session.conversation_history.get_conversation_context(max_turns)
    
    def set_session_data(self, session_id: str, key: str, value: Any) -> bool:
        """
        Set session-specific data
        
        Args:
            session_id: Session identifier
            key: Data key
            value: Data value
            
        Returns:
            True if successful
        """
        session = self.get_session(session_id)
        if not session:
            return False
        
        session.session_data[key] = value
        return True
    
    def get_session_data(self, session_id: str, key: str, default: Any = None) -> Any:
        """
        Get session-specific data
        
        Args:
            session_id: Session identifier
            key: Data key
            default: Default value if key not found
            
        Returns:
            Data value or default
        """
        session = self.get_session(session_id)
        if not session:
            return default
        
        return session.session_data.get(key, default)
    
    def pause_session(self, session_id: str) -> bool:
        """
        Pause session (keeps it in memory but marks as paused)
        
        Args:
            session_id: Session identifier
            
        Returns:
            True if successful
        """
        session = self.get_session(session_id)
        if not session:
            return False
        
        session.status = SessionStatus.PAUSED
        
        if self.verbose:
            print(f"⏸️ Paused session: {session_id}")
        
        return True
    
    def resume_session(self, session_id: str) -> bool:
        """
        Resume paused session
        
        Args:
            session_id: Session identifier
            
        Returns:
            True if successful
        """
        session = self.sessions.get(session_id)  # Don't use get_session to avoid expiry check
        if not session or session.status != SessionStatus.PAUSED:
            return False
        
        session.status = SessionStatus.ACTIVE
        session.last_activity = time.time()
        
        if self.verbose:
            print(f"▶️ Resumed session: {session_id}")
        
        return True
    
    def close_session(self, session_id: str) -> bool:
        """
        Close session (marks as closed but keeps for analytics)
        
        Args:
            session_id: Session identifier
            
        Returns:
            True if successful
        """
        session = self.sessions.get(session_id)
        if not session:
            return False
        
        session.status = SessionStatus.CLOSED
        
        # Update analytics
        duration = time.time() - session.created_at
        self._update_session_duration_analytics(duration)
        
        if self.verbose:
            print(f"🔒 Closed session: {session_id}")
        
        return True
    
    def cleanup_expired_sessions(self) -> int:
        """
        Clean up expired sessions
        
        Returns:
            Number of sessions cleaned up
        """
        expired_sessions = []
        
        for session_id, session in self.sessions.items():
            if self._is_session_expired(session):
                expired_sessions.append(session_id)
        
        for session_id in expired_sessions:
            self._expire_session(session_id)
        
        if self.verbose and expired_sessions:
            print(f"🧹 Cleaned up {len(expired_sessions)} expired sessions")
        
        return len(expired_sessions)
    
    def get_active_sessions(self) -> List[str]:
        """Get list of active session IDs"""
        return [session_id for session_id, session in self.sessions.items() 
                if session.status == SessionStatus.ACTIVE]
    
    def get_session_summary(self, session_id: str) -> Optional[Dict[str, Any]]:
        """
        Get session summary
        
        Args:
            session_id: Session identifier
            
        Returns:
            Session summary dictionary
        """
        session = self.get_session(session_id)
        if not session:
            return None
        
        conversation_summary = session.conversation_history.get_session_summary()
        
        return {
            "session_id": session_id,
            "user_id": session.user_id,
            "status": session.status.value,
            "created_at": session.created_at,
            "last_activity": session.last_activity,
            "duration_minutes": (time.time() - session.created_at) / 60,
            "conversation_summary": conversation_summary,
            "session_data_keys": list(session.session_data.keys())
        }
    
    def get_manager_statistics(self) -> Dict[str, Any]:
        """Get session manager statistics"""
        active_count = len([s for s in self.sessions.values() 
                           if s.status == SessionStatus.ACTIVE])
        paused_count = len([s for s in self.sessions.values() 
                           if s.status == SessionStatus.PAUSED])
        closed_count = len([s for s in self.sessions.values() 
                           if s.status == SessionStatus.CLOSED])
        
        return {
            **self.analytics,
            "current_sessions": {
                "total": len(self.sessions),
                "active": active_count,
                "paused": paused_count,
                "closed": closed_count
            }
        }
    
    def _is_session_expired(self, session: Session) -> bool:
        """Check if session is expired"""
        if session.status in [SessionStatus.CLOSED, SessionStatus.EXPIRED]:
            return True
        
        timeout_seconds = self.config.session_timeout_minutes * 60
        return (time.time() - session.last_activity) > timeout_seconds
    
    def _expire_session(self, session_id: str):
        """Mark session as expired"""
        session = self.sessions.get(session_id)
        if session:
            session.status = SessionStatus.EXPIRED
            self.analytics["total_sessions_expired"] += 1
            
            # Update duration analytics
            duration = time.time() - session.created_at
            self._update_session_duration_analytics(duration)
            
            if self.verbose:
                print(f"⏰ Expired session: {session_id}")
    
    def _update_session_duration_analytics(self, duration: float):
        """Update average session duration analytics"""
        total_closed = self.analytics["total_sessions_expired"] + len([
            s for s in self.sessions.values() if s.status == SessionStatus.CLOSED
        ])
        
        if total_closed > 0:
            current_total = self.analytics["average_session_duration"] * (total_closed - 1)
            self.analytics["average_session_duration"] = (current_total + duration) / total_closed 