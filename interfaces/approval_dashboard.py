"""
Streamlit Dashboard for Legal Concepts Approval System
"""

import streamlit as st
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.ai_agent.config.legal_concepts_approval_system import (
    LegalConceptsApprovalSystem, 
    ApprovalStatus, 
    ApprovalPriority
)

def create_approval_dashboard():
    """Create Streamlit dashboard for term approval"""
    st.set_page_config(
        page_title="JAILA - Juridiske Begreber Godkendelse",
        page_icon="⚖️",
        layout="wide"
    )
    
    st.title("🏛️ Juridiske Begreber - Godkendelsessystem")
    st.markdown("*Hybrid AI-læring med juridisk ekspert validering*")
    
    # Initialize approval system
    try:
        approval_system = LegalConceptsApprovalSystem()
    except Exception as e:
        st.error(f"Fejl ved initialisering af godkendelsessystem: {e}")
        return
    
    # Sidebar for reviewer info
    st.sidebar.header("👤 Reviewer Information")
    reviewer_name = st.sidebar.text_input(
        "Dit navn/initialer", 
        value=st.session_state.get('reviewer_name', ''),
        key="reviewer_input"
    )
    if reviewer_name:
        st.session_state['reviewer_name'] = reviewer_name
    
    # Statistics overview
    stats = approval_system.get_statistics()
    
    st.header("📊 Dagens Oversigt")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "🔄 Afventer godkendelse", 
            stats['total_pending'],
            help="Antal termer der venter på juridisk review"
        )
    with col2:
        st.metric(
            "✅ Godkendt i dag", 
            stats['approved_today'],
            help="Antal termer godkendt i dag"
        )
    with col3:
        st.metric(
            "❌ Afvist i dag", 
            stats['rejected_today'],
            help="Antal termer afvist i dag"
        )
    with col4:
        st.metric(
            "🔴 Høj prioritet", 
            stats['high_priority_pending'],
            help="Kritiske og høj prioritet termer"
        )
    
    # Priority breakdown
    if stats['total_pending'] > 0:
        st.subheader("📈 Prioritetsfordeling")
        priority_cols = st.columns(4)
        
        priority_colors = {
            'critical': '🔴',
            'high': '🟠', 
            'medium': '🟡',
            'low': '🟢'
        }
        
        for i, (priority, count) in enumerate(stats['by_priority'].items()):
            with priority_cols[i]:
                st.metric(
                    f"{priority_colors.get(priority, '⚪')} {priority.upper()}", 
                    count
                )
    
    # Main approval interface
    st.header("📋 Termer til Godkendelse")
    
    if not reviewer_name:
        st.warning("⚠️ Angiv dit navn i sidebar for at kunne godkende termer")
        return
    
    # Get pending requests
    pending_requests = approval_system.get_pending_for_review(20)
    
    if not pending_requests:
        st.info("🎉 Ingen termer afventer godkendelse!")
        st.balloons()
        return
    
    # Filter options
    col_filter1, col_filter2 = st.columns(2)
    with col_filter1:
        priority_filter = st.selectbox(
            "Filtrer efter prioritet",
            ["Alle"] + [p.value.title() for p in ApprovalPriority],
            key="priority_filter"
        )
    
    with col_filter2:
        show_count = st.slider("Antal termer at vise", 5, 50, 10)
    
    # Filter requests
    if priority_filter != "Alle":
        filtered_requests = [
            req for req in pending_requests 
            if req.priority.value == priority_filter.lower()
        ]
    else:
        filtered_requests = pending_requests
    
    filtered_requests = filtered_requests[:show_count]
    
    # Display pending requests
    for i, request in enumerate(filtered_requests):
        priority_emoji = {
            ApprovalPriority.CRITICAL: "🔴",
            ApprovalPriority.HIGH: "🟠",
            ApprovalPriority.MEDIUM: "🟡",
            ApprovalPriority.LOW: "🟢"
        }
        
        with st.expander(
            f"{priority_emoji[request.priority]} **{request.term}** → {request.suggested_concept} "
            f"(Tillid: {request.confidence:.2f})",
            expanded=(i < 3 and request.priority in [ApprovalPriority.CRITICAL, ApprovalPriority.HIGH])
        ):
            col_info, col_action = st.columns([2, 1])
            
            with col_info:
                st.markdown(f"**📝 Term:** `{request.term}`")
                st.markdown(f"**📂 Foreslået kategori:** `{request.suggested_concept}`")
                st.markdown(f"**📖 Kontekst:** {request.context}")
                st.markdown(f"**🤖 AI begrundelse:** {request.ai_reasoning}")
                
                # Additional info in columns
                info_col1, info_col2 = st.columns(2)
                with info_col1:
                    st.markdown(f"**📊 Anvendelser:** {request.usage_count}")
                    st.markdown(f"**🎯 Tillid:** {request.confidence:.2f}")
                with info_col2:
                    st.markdown(f"**📅 Først detekteret:** {request.first_detected[:10]}")
                    st.markdown(f"**⏰ Sidst anvendt:** {request.last_used[:10]}")
                
                if request.similar_terms:
                    st.markdown(f"**🔗 Lignende termer:** {', '.join(request.similar_terms)}")
                
                if request.legal_sources_found:
                    st.markdown(f"**📚 Juridiske kilder:** {', '.join(request.legal_sources_found)}")
            
            with col_action:
                st.markdown(f"**🏷️ Prioritet:** {request.priority.value.upper()}")
                st.markdown(f"**🆔 ID:** `{request.term_id[-8:]}`")
                
                # Notes input
                notes_key = f"notes_{request.term_id}"
                notes = st.text_area(
                    "📝 Noter (valgfrit)",
                    key=notes_key,
                    height=60,
                    placeholder="Tilføj eventuelle noter..."
                )
                
                # Action buttons
                col_approve, col_reject = st.columns(2)
                
                with col_approve:
                    if st.button(
                        "✅ Godkend", 
                        key=f"approve_{request.term_id}",
                        type="primary",
                        use_container_width=True
                    ):
                        if approval_system.approve_term(request.term_id, reviewer_name, notes):
                            st.success(f"✅ Term '{request.term}' godkendt!")
                            st.rerun()
                        else:
                            st.error("❌ Fejl ved godkendelse")
                
                with col_reject:
                    # Rejection reason
                    reason_key = f"reason_{request.term_id}"
                    reason = st.text_input(
                        "Årsag til afvisning",
                        key=reason_key,
                        placeholder="Angiv årsag..."
                    )
                    
                    if st.button(
                        "❌ Afvis", 
                        key=f"reject_{request.term_id}",
                        type="secondary",
                        use_container_width=True
                    ):
                        if not reason:
                            st.warning("⚠️ Angiv årsag til afvisning")
                        elif approval_system.reject_term(request.term_id, reviewer_name, reason):
                            st.success(f"❌ Term '{request.term}' afvist!")
                            st.rerun()
                        else:
                            st.error("❌ Fejl ved afvisning")
    
    # Footer with system info
    st.markdown("---")
    st.markdown("### 🔧 System Information")
    
    col_sys1, col_sys2 = st.columns(2)
    with col_sys1:
        st.markdown(f"**📁 Pending file:** `{approval_system.pending_file}`")
        st.markdown(f"**📚 Concepts file:** `{approval_system.approved_file}`")
    
    with col_sys2:
        st.markdown(f"**👤 Current reviewer:** {reviewer_name}")
        st.markdown(f"**⏰ Last updated:** {stats.get('last_updated', 'Unknown')}")

def main():
    """Main function to run the dashboard"""
    create_approval_dashboard()

if __name__ == "__main__":
    main() 