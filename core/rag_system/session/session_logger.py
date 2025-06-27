#!/usr/bin/env python3
"""
Session Logger for RAG operations
Provides logging functionality for RAG sessions and operations
"""

import logging
import time
import uuid
from typing import Dict, List, Any, Optional
from datetime import datetime
from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass
class SessionInfo:
    """Information about a RAG session"""
    session_id: str
    query: str
    session_type: str
    start_time: float
    end_time: Optional[float] = None
    status: str = "active"
    
class SessionLogger:
    """Logger for RAG sessions and operations"""
    
    def __init__(self, enable_logging: bool = True):
        """
        Initialize SessionLogger
        
        Args:
            enable_logging: Whether to enable logging
        """
        self.enable_logging = enable_logging
        self.sessions: Dict[str, SessionInfo] = {}
        
        if self.enable_logging:
            logger.info("📝 SessionLogger initialized")
    
    def start_session(self, query: str, session_type: str = "simple") -> str:
        """
        Start a new RAG session
        
        Args:
            query: The user query
            session_type: Type of session (simple, multihop, etc.)
        
        Returns:
            Session ID
        """
        session_id = str(uuid.uuid4())[:8]
        
        session_info = SessionInfo(
            session_id=session_id,
            query=query,
            session_type=session_type,
            start_time=time.time()
        )
        
        self.sessions[session_id] = session_info
        
        if self.enable_logging:
            logger.debug(f"🟢 Started session {session_id}: {query[:50]}...")
        
        return session_id
    
    def log_result(self, session_id: str, answer: str, chunks: List[Any], 
                   metadata: Optional[Dict[str, Any]] = None):
        """
        Log the result of a RAG operation
        
        Args:
            session_id: Session identifier
            answer: Generated answer
            chunks: Retrieved chunks
            metadata: Additional metadata
        """
        if not self.enable_logging:
            return
        
        if session_id in self.sessions:
            session = self.sessions[session_id]
            session.end_time = time.time()
            session.status = "completed"
            
            duration = session.end_time - session.start_time
            
            logger.debug(f"✅ Session {session_id} completed in {duration:.2f}s")
            logger.debug(f"   Answer length: {len(answer)} chars")
            logger.debug(f"   Chunks: {len(chunks)}")
            
            if metadata:
                logger.debug(f"   Metadata: {metadata}")
        else:
            logger.warning(f"⚠️ Session {session_id} not found for result logging")
    
    def log_error(self, session_id: str, error: str):
        """
        Log an error for a RAG session
        
        Args:
            session_id: Session identifier
            error: Error message
        """
        if not self.enable_logging:
            return
        
        if session_id in self.sessions:
            session = self.sessions[session_id]
            session.end_time = time.time()
            session.status = "error"
            
            logger.error(f"❌ Session {session_id} failed: {error}")
        else:
            logger.warning(f"⚠️ Session {session_id} not found for error logging")
    
    def get_session_info(self, session_id: str) -> Optional[SessionInfo]:
        """
        Get information about a session
        
        Args:
            session_id: Session identifier
        
        Returns:
            Session information or None if not found
        """
        return self.sessions.get(session_id)
    
    def get_active_sessions(self) -> List[SessionInfo]:
        """
        Get all active sessions
        
        Returns:
            List of active sessions
        """
        return [s for s in self.sessions.values() if s.status == "active"]
    
    def clear_old_sessions(self, max_age_hours: int = 24):
        """
        Clear old sessions
        
        Args:
            max_age_hours: Maximum age in hours before clearing
        """
        current_time = time.time()
        cutoff_time = current_time - (max_age_hours * 3600)
        
        old_sessions = [
            sid for sid, session in self.sessions.items()
            if session.start_time < cutoff_time
        ]
        
        for session_id in old_sessions:
            del self.sessions[session_id]
        
        if old_sessions and self.enable_logging:
            logger.info(f"🧹 Cleared {len(old_sessions)} old sessions")
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get session statistics
        
        Returns:
            Dictionary with session statistics
        """
        completed_sessions = [s for s in self.sessions.values() if s.end_time]
        
        if not completed_sessions:
            return {
                "total_sessions": len(self.sessions),
                "completed_sessions": 0,
                "active_sessions": len([s for s in self.sessions.values() if s.status == "active"]),
                "average_duration": 0.0
            }
        
        durations = [s.end_time - s.start_time for s in completed_sessions]
        avg_duration = sum(durations) / len(durations)
        
        return {
            "total_sessions": len(self.sessions),
            "completed_sessions": len(completed_sessions),
            "active_sessions": len([s for s in self.sessions.values() if s.status == "active"]),
            "error_sessions": len([s for s in self.sessions.values() if s.status == "error"]),
            "average_duration": avg_duration,
            "session_types": {
                t: len([s for s in self.sessions.values() if s.session_type == t])
                for t in set(s.session_type for s in self.sessions.values())
            }
        }