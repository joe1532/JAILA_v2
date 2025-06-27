"""
Legal Concepts Approval System
Hybrid learning with human validation workflow
"""

import yaml
import json
import logging
import os
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
from enum import Enum

class ApprovalStatus(Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    NEEDS_REVIEW = "needs_review"

class ApprovalPriority(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

@dataclass
class TermApprovalRequest:
    """Represents a term waiting for approval"""
    term_id: str
    term: str
    suggested_concept: str
    context: str
    confidence: float
    usage_count: int
    first_detected: str
    last_used: str
    priority: ApprovalPriority
    status: ApprovalStatus
    ai_reasoning: str
    similar_terms: List[str]
    legal_sources_found: List[str]
    created_by: str = "AI_AUTO_DETECTION"
    reviewed_by: Optional[str] = None
    review_date: Optional[str] = None
    review_notes: Optional[str] = None

class LegalConceptsApprovalSystem:
    """
    Manages the approval workflow for new legal concepts
    """
    
    def __init__(self, 
                 pending_file: str = "config/pending_legal_concepts.yaml",
                 approved_file: str = "config/danish_legal_concepts.yaml"):
        self.pending_file = pending_file
        self.approved_file = approved_file
        self.logger = logging.getLogger(__name__)
        self.pending_requests: Dict[str, TermApprovalRequest] = {}
        self.daily_limits = {
            "auto_detections": 10,
            "high_priority_reviews": 5,
            "total_approvals": 3
        }
        
        self.load_pending_requests()
    
    def submit_for_approval(self, 
                          term: str, 
                          context: str, 
                          suggested_concept: str,
                          confidence: float,
                          usage_count: int) -> str:
        """Submit a new term for approval"""
        
        # Generate unique ID
        term_id = f"term_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{hash(term) % 1000}"
        
        # Determine priority based on confidence and usage
        priority = self._calculate_priority(confidence, usage_count, term)
        
        # Get AI reasoning for the suggestion
        ai_reasoning = self._generate_ai_reasoning(term, context, suggested_concept)
        
        # Find similar existing terms
        similar_terms = self._find_similar_terms(term)
        
        # Search for legal sources
        legal_sources = self._search_legal_sources(term, context)
        
        request = TermApprovalRequest(
            term_id=term_id,
            term=term,
            suggested_concept=suggested_concept,
            context=context[:300],  # Limit context length
            confidence=confidence,
            usage_count=usage_count,
            first_detected=datetime.now().isoformat(),
            last_used=datetime.now().isoformat(),
            priority=priority,
            status=ApprovalStatus.PENDING,
            ai_reasoning=ai_reasoning,
            similar_terms=similar_terms,
            legal_sources_found=legal_sources
        )
        
        self.pending_requests[term_id] = request
        self.save_pending_requests()
        
        self.logger.info(f"Submitted term '{term}' for approval with ID {term_id}")
        return term_id
    
    def _calculate_priority(self, confidence: float, usage_count: int, term: str) -> ApprovalPriority:
        """Calculate priority for approval based on various factors"""
        
        # High-impact legal terms get priority
        critical_terms = ["skattepligt", "bopæl", "indkomst", "udlandslempelse"]
        if any(critical in term.lower() for critical in critical_terms):
            return ApprovalPriority.CRITICAL
        
        # High confidence + high usage = high priority
        if confidence >= 0.85 and usage_count >= 5:
            return ApprovalPriority.HIGH
        elif confidence >= 0.75 and usage_count >= 3:
            return ApprovalPriority.MEDIUM
        else:
            return ApprovalPriority.LOW
    
    def _generate_ai_reasoning(self, term: str, context: str, suggested_concept: str) -> str:
        """Generate AI reasoning for why this term should be added"""
        try:
            # Get AI suggestion with fallback
            from ...rag_system.llm import LLMManager, LLMConfig
            llm_manager = LLMManager(config=LLMConfig(), verbose=False)
            
            # Create intelligent suggestion prompt
            prompt = f"""
Analyser følgende juridiske term og giv en kort begrundelse for kategorisering:

**TERM:** {term}
**KONTEKST:** {context}
**FORESLÅET KATEGORI:** {suggested_concept}

**OPGAVE:**
Giv en 2-3 linje juridisk begrundelse for hvorfor dette term tilhører den foreslåede kategori.
Fokusér på juridisk relevans og sammenhæng.

**BEGRUNDELSE:**
"""
            
            response = llm_manager.generate_response(prompt)
            return response.strip()
            
        except Exception as e:
            self.logger.error(f"AI reasoning generation failed: {e}")
            return f"Automatisk kategorisering baseret på kontekst og usage pattern."
    
    def _find_similar_terms(self, term: str) -> List[str]:
        """Find similar terms in existing concepts"""
        # This would integrate with the existing concepts loader
        # For now, return empty list
        return []
    
    def _search_legal_sources(self, term: str, context: str) -> List[str]:
        """Search for legal sources that mention this term"""
        # This would integrate with RAG system to find legal sources
        # For now, return empty list
        return []
    
    def get_pending_for_review(self, limit: int = 10) -> List[TermApprovalRequest]:
        """Get pending requests ordered by priority"""
        pending = [req for req in self.pending_requests.values() 
                  if req.status == ApprovalStatus.PENDING]
        
        # Sort by priority and confidence
        priority_order = {
            ApprovalPriority.CRITICAL: 4,
            ApprovalPriority.HIGH: 3,
            ApprovalPriority.MEDIUM: 2,
            ApprovalPriority.LOW: 1
        }
        
        pending.sort(key=lambda x: (priority_order[x.priority], x.confidence), reverse=True)
        return pending[:limit]
    
    def approve_term(self, term_id: str, reviewer: str, notes: str = "") -> bool:
        """Approve a term and add it to the main concepts"""
        if term_id not in self.pending_requests:
            return False
        
        request = self.pending_requests[term_id]
        request.status = ApprovalStatus.APPROVED
        request.reviewed_by = reviewer
        request.review_date = datetime.now().isoformat()
        request.review_notes = notes
        
        # Add to main concepts file
        success = self._add_to_main_concepts(request)
        
        if success:
            self.save_pending_requests()
            self.logger.info(f"Approved term '{request.term}' by {reviewer}")
            return True
        else:
            request.status = ApprovalStatus.NEEDS_REVIEW
            return False
    
    def reject_term(self, term_id: str, reviewer: str, reason: str) -> bool:
        """Reject a term with reason"""
        if term_id not in self.pending_requests:
            return False
        
        request = self.pending_requests[term_id]
        request.status = ApprovalStatus.REJECTED
        request.reviewed_by = reviewer
        request.review_date = datetime.now().isoformat()
        request.review_notes = reason
        
        self.save_pending_requests()
        self.logger.info(f"Rejected term '{request.term}' by {reviewer}: {reason}")
        return True
    
    def _add_to_main_concepts(self, request: TermApprovalRequest) -> bool:
        """Add approved term to main concepts file"""
        try:
            from core.ai_agent.config.danish_legal_concepts_loader import DanishLegalConceptsLoader
            loader = DanishLegalConceptsLoader()
            
            success = loader.add_synonym(request.suggested_concept, request.term)
            if success:
                # Update usage statistics
                if request.suggested_concept in loader.concepts:
                    loader.concepts[request.suggested_concept].usage_count += request.usage_count
                loader.save_concepts()
            
            return success
            
        except Exception as e:
            self.logger.error(f"Failed to add term to main concepts: {e}")
            return False
    
    def load_pending_requests(self) -> None:
        """Load pending requests from file"""
        try:
            if not os.path.exists(self.pending_file):
                return
            
            with open(self.pending_file, 'r', encoding='utf-8') as file:
                data = yaml.safe_load(file)
            
            if not data:
                return
                
            for term_id, request_data in data.get('pending_requests', {}).items():
                # Convert string enums back to enum objects
                if 'priority' in request_data:
                    request_data['priority'] = ApprovalPriority(request_data['priority'])
                if 'status' in request_data:
                    request_data['status'] = ApprovalStatus(request_data['status'])
                    
                self.pending_requests[term_id] = TermApprovalRequest(**request_data)
            
            self.logger.info(f"Loaded {len(self.pending_requests)} pending requests")
            
        except Exception as e:
            self.logger.error(f"Error loading pending requests: {e}")
    
    def save_pending_requests(self) -> None:
        """Save pending requests to file"""
        try:
            # Ensure config directory exists
            os.makedirs(os.path.dirname(self.pending_file), exist_ok=True)
            
            data = {
                'metadata': {
                    'last_updated': datetime.now().isoformat(),
                    'total_pending': len([r for r in self.pending_requests.values() 
                                        if r.status == ApprovalStatus.PENDING]),
                    'total_approved_today': len([r for r in self.pending_requests.values() 
                                               if r.status == ApprovalStatus.APPROVED 
                                               and r.review_date 
                                               and r.review_date.startswith(datetime.now().strftime('%Y-%m-%d'))])
                },
                'pending_requests': {}
            }
            
            # Convert dataclass objects to dict with enum values as strings
            for term_id, request in self.pending_requests.items():
                request_dict = asdict(request)
                request_dict['priority'] = request.priority.value
                request_dict['status'] = request.status.value
                data['pending_requests'][term_id] = request_dict
            
            with open(self.pending_file, 'w', encoding='utf-8') as file:
                yaml.dump(data, file, default_flow_style=False, allow_unicode=True)
            
            self.logger.info(f"Saved {len(self.pending_requests)} pending requests")
            
        except Exception as e:
            self.logger.error(f"Error saving pending requests: {e}")
    
    def get_statistics(self) -> Dict:
        """Get approval system statistics"""
        today = datetime.now().strftime('%Y-%m-%d')
        
        stats = {
            'total_pending': len([r for r in self.pending_requests.values() 
                                if r.status == ApprovalStatus.PENDING]),
            'approved_today': len([r for r in self.pending_requests.values() 
                                 if r.status == ApprovalStatus.APPROVED 
                                 and r.review_date and r.review_date.startswith(today)]),
            'rejected_today': len([r for r in self.pending_requests.values() 
                                 if r.status == ApprovalStatus.REJECTED 
                                 and r.review_date and r.review_date.startswith(today)]),
            'high_priority_pending': len([r for r in self.pending_requests.values() 
                                        if r.status == ApprovalStatus.PENDING 
                                        and r.priority in [ApprovalPriority.HIGH, ApprovalPriority.CRITICAL]]),
            'by_priority': {
                priority.value: len([r for r in self.pending_requests.values() 
                                   if r.status == ApprovalStatus.PENDING and r.priority == priority])
                for priority in ApprovalPriority
            }
        }
        
        return stats

def create_approval_dashboard():
    """Create Streamlit dashboard for term approval"""
    st.title("🏛️ Juridiske Begreber - Godkendelsessystem")
    
    approval_system = LegalConceptsApprovalSystem()
    
    # Statistics overview
    stats = approval_system.get_statistics()
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Afventer godkendelse", stats['total_pending'])
    with col2:
        st.metric("Godkendt i dag", stats['approved_today'])
    with col3:
        st.metric("Afvist i dag", stats['rejected_today'])
    with col4:
        st.metric("Høj prioritet", stats['high_priority_pending'])
    
    # Pending requests for review
    st.subheader("📋 Afventer Godkendelse")
    
    pending_requests = approval_system.get_pending_for_review(20)
    
    if not pending_requests:
        st.info("Ingen termer afventer godkendelse")
        return
    
    for request in pending_requests:
        with st.expander(f"🔍 {request.term} ({request.priority.value.upper()})"):
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.write(f"**Term:** {request.term}")
                st.write(f"**Foreslået kategori:** {request.suggested_concept}")
                st.write(f"**Kontekst:** {request.context}")
                st.write(f"**AI begrundelse:** {request.ai_reasoning}")
                st.write(f"**Anvendelser:** {request.usage_count}")
                st.write(f"**Tillid:** {request.confidence:.2f}")
                
                if request.similar_terms:
                    st.write(f"**Lignende termer:** {', '.join(request.similar_terms)}")
                
                if request.legal_sources_found:
                    st.write(f"**Juridiske kilder:** {', '.join(request.legal_sources_found)}")
            
            with col2:
                st.write(f"**Prioritet:** {request.priority.value}")
                st.write(f"**Først detekteret:** {request.first_detected[:10]}")
                st.write(f"**Sidst anvendt:** {request.last_used[:10]}")
                
                # Approval buttons
                col_approve, col_reject = st.columns(2)
                
                with col_approve:
                    if st.button(f"✅ Godkend", key=f"approve_{request.term_id}"):
                        reviewer = st.session_state.get('reviewer_name', 'Unknown')
                        notes = st.text_input(f"Noter for {request.term}", key=f"notes_{request.term_id}")
                        
                        if approval_system.approve_term(request.term_id, reviewer, notes):
                            st.success(f"Term '{request.term}' godkendt!")
                            st.experimental_rerun()
                        else:
                            st.error("Fejl ved godkendelse")
                
                with col_reject:
                    if st.button(f"❌ Afvis", key=f"reject_{request.term_id}"):
                        reviewer = st.session_state.get('reviewer_name', 'Unknown')
                        reason = st.text_input(f"Årsag til afvisning", key=f"reason_{request.term_id}")
                        
                        if reason and approval_system.reject_term(request.term_id, reviewer, reason):
                            st.success(f"Term '{request.term}' afvist!")
                            st.experimental_rerun()
                        elif not reason:
                            st.warning("Angiv årsag til afvisning")
    
    # Reviewer identification
    st.sidebar.subheader("👤 Reviewer Information")
    reviewer_name = st.sidebar.text_input("Dit navn/initialer", key="reviewer_name")
    if reviewer_name:
        st.session_state['reviewer_name'] = reviewer_name

if __name__ == "__main__":
    create_approval_dashboard() 