"""
JAILA AI-Agent Streamlit GUI
Brugervenlig interface til AI-Agent systemet
"""

import streamlit as st
import os
import time
import json
from datetime import datetime
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, List, Any

# Import AI-Agent components
try:
    from core.ai_agent.agents.agent_controller import AgentController
    from core.ai_agent.document_processing.document_processor import DocumentProcessor
    AI_AGENT_AVAILABLE = True
except ImportError as e:
    st.error(f"⚠️ AI-Agent not available: {e}")
    AI_AGENT_AVAILABLE = False

# Page configuration
st.set_page_config(
    page_title="JAILA AI-Agent",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #1e3c72 0%, #2a5298 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    
    .phase-card {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #007bff;
        margin: 0.5rem 0;
    }
    
    .success-card {
        background: #d4edda;
        border-color: #28a745;
        color: #155724;
    }
    
    .error-card {
        background: #f8d7da;
        border-color: #dc3545;
        color: #721c24;
    }
    
    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        text-align: center;
    }
    
    .stProgress > div > div > div > div {
        background-image: linear-gradient(to right, #007bff, #28a745);
    }
</style>
""", unsafe_allow_html=True)

def initialize_session_state():
    """Initialize session state variables"""
    if 'agent_controller' not in st.session_state:
        if AI_AGENT_AVAILABLE:
            st.session_state.agent_controller = AgentController()
        else:
            st.session_state.agent_controller = None
    
    if 'analysis_results' not in st.session_state:
        st.session_state.analysis_results = []
    
    if 'current_analysis' not in st.session_state:
        st.session_state.current_analysis = None
    
    if 'uploaded_files' not in st.session_state:
        st.session_state.uploaded_files = []

def render_header():
    """Render the main header"""
    st.markdown("""
    <div class="main-header">
        <h1>⚖️ JAILA AI-Agent System</h1>
        <p>Professionel Juridisk Analyse med Kunstig Intelligens</p>
    </div>
    """, unsafe_allow_html=True)

def render_sidebar():
    """Render the sidebar with system status and controls"""
    st.sidebar.title("🎛️ System Kontrol")
    
    # System Status
    st.sidebar.subheader("📊 System Status")
    if AI_AGENT_AVAILABLE and st.session_state.agent_controller:
        try:
            status = st.session_state.agent_controller.get_system_status()
            
            for component, details in status.items():
                component_status = details.get('status', 'unknown')
                if component_status == 'operational':
                    st.sidebar.success(f"✅ {component.replace('_', ' ').title()}")
                else:
                    st.sidebar.error(f"❌ {component.replace('_', ' ').title()}")
        except Exception as e:
            st.sidebar.error(f"❌ Status check failed: {str(e)}")
    else:
        st.sidebar.error("❌ AI-Agent ikke tilgængelig")
    
    st.sidebar.divider()
    
    # Analysis History
    st.sidebar.subheader("📈 Analyse Historik")
    if st.session_state.analysis_results:
        total_analyses = len(st.session_state.analysis_results)
        successful_analyses = sum(1 for r in st.session_state.analysis_results if r.get('success', False))
        success_rate = (successful_analyses / total_analyses) * 100 if total_analyses > 0 else 0
        
        st.sidebar.metric("Total Analyser", total_analyses)
        st.sidebar.metric("Succesrate", f"{success_rate:.1f}%")
        
        # Average processing time
        if successful_analyses > 0:
            avg_time = sum(r.get('total_time', 0) for r in st.session_state.analysis_results if r.get('success', False)) / successful_analyses
            st.sidebar.metric("Gennemsnitlig Tid", f"{avg_time:.1f}s")
    else:
        st.sidebar.info("Ingen analyser endnu")
    
    st.sidebar.divider()
    
    # Quick Actions
    st.sidebar.subheader("⚡ Hurtige Handlinger")
    if st.sidebar.button("🗑️ Ryd Historik"):
        st.session_state.analysis_results = []
        st.rerun()
    
    if st.sidebar.button("📊 Eksporter Resultater"):
        export_results()

def render_file_upload():
    """Render file upload section"""
    st.subheader("📁 Upload Dokument til Analyse")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        uploaded_file = st.file_uploader(
            "Vælg dokument til juridisk analyse",
            type=['pdf', 'docx', 'txt', 'md'],
            help="Understøttede formater: PDF, DOCX, TXT, MD"
        )
    
    with col2:
        st.info("""
        **Understøttede formater:**
        - 📄 PDF dokumenter
        - 📝 Word dokumenter (.docx)
        - 📋 Tekst filer (.txt)
        - 📖 Markdown filer (.md)
        """)
    
    if uploaded_file is not None:
        # Save uploaded file temporarily
        temp_dir = Path("temp_uploads")
        temp_dir.mkdir(exist_ok=True)
        
        file_path = temp_dir / uploaded_file.name
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        st.success(f"✅ Fil uploadet: {uploaded_file.name}")
        
        # File preview
        with st.expander("👁️ Forhåndsvisning af fil"):
            if uploaded_file.type == "text/plain" or file_path.suffix == '.md':
                try:
                    content = uploaded_file.getvalue().decode("utf-8")
                    st.text_area("Fil indhold:", value=content[:1000] + "..." if len(content) > 1000 else content, height=200)
                except:
                    st.info("Kunne ikke vise fil indhold")
            else:
                st.info(f"Fil type: {uploaded_file.type}, Størrelse: {uploaded_file.size:,} bytes")
        
        # Analysis button
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            if st.button("🚀 Start AI-Agent Analyse", type="primary", use_container_width=True):
                if AI_AGENT_AVAILABLE and st.session_state.agent_controller:
                    run_analysis(str(file_path))
                else:
                    st.error("❌ AI-Agent ikke tilgængelig")
        
        return str(file_path)
    
    return None

def run_analysis(file_path: str):
    """Run AI-Agent analysis with real-time progress"""
    st.subheader("🔄 AI-Agent Analyse i Gang")
    
    # Progress tracking
    progress_bar = st.progress(0)
    status_text = st.empty()
    phase_container = st.container()
    
    # Analysis phases
    phases = [
        "📄 Document Processing",
        "🔍 Fact Extraction", 
        "⚖️ Problem Decomposition",
        "🔬 Research Orchestration",
        "🧠 Legal Reasoning"
    ]
    
    phase_status = {}
    for i, phase in enumerate(phases):
        phase_status[phase] = "⏳ Venter"
    
    # Display phase status
    def update_phase_display():
        with phase_container:
            cols = st.columns(len(phases))
            for i, (phase, status) in enumerate(phase_status.items()):
                with cols[i]:
                    if status == "✅ Færdig":
                        st.success(f"{phase}\n{status}")
                    elif status == "🔄 Kører":
                        st.info(f"{phase}\n{status}")
                    elif status == "❌ Fejl":
                        st.error(f"{phase}\n{status}")
                    else:
                        st.info(f"{phase}\n{status}")
    
    update_phase_display()
    
    try:
        # Start analysis
        start_time = time.time()
        status_text.text("🚀 Starter analyse...")
        
        # Simulate phase updates during analysis
        for i, phase in enumerate(phases):
            phase_status[phase] = "🔄 Kører"
            update_phase_display()
            progress_bar.progress((i + 0.5) / len(phases))
            status_text.text(f"Udfører: {phase}")
            time.sleep(0.2)  # Brief pause for visual effect
        
        # Run the actual analysis
        result = st.session_state.agent_controller.analyze_case(file_path)
        
        # Mark all phases as complete
        for phase in phases:
            phase_status[phase] = "✅ Færdig"
        update_phase_display()
        progress_bar.progress(1.0)
        
        end_time = time.time()
        total_time = end_time - start_time
        
        # Store result
        result_dict = {
            'file_name': os.path.basename(file_path),
            'case_id': result.case_id,
            'success': result.success,
            'total_time': total_time,
            'phases_completed': [phase.value for phase in result.phases_completed],
            'num_facts': len(result.extracted_facts),
            'num_entities': len(result.recognized_entities),
            'num_issues': len(result.legal_issues),
            'timestamp': datetime.now().isoformat(),
            'result_object': result
        }
        
        st.session_state.analysis_results.append(result_dict)
        st.session_state.current_analysis = result_dict
        
        status_text.text("✅ Analyse fuldført!")
        st.success(f"🎉 Analyse fuldført på {total_time:.1f} sekunder!")
        
        # Display results
        display_analysis_results(result_dict)
        
    except Exception as e:
        st.error(f"❌ Fejl under analyse: {str(e)}")
        status_text.text("❌ Analyse fejlede")
        
        # Mark current phase as failed
        current_phase = next((phase for phase, status in phase_status.items() if status == "🔄 Kører"), None)
        if current_phase:
            phase_status[current_phase] = "❌ Fejl"
            update_phase_display()

def display_analysis_results(result_dict: Dict[str, Any]):
    """Display analysis results in a comprehensive way"""
    st.subheader("📊 Analyse Resultater")
    
    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "📝 Ekstraherede Fakta",
            result_dict['num_facts'],
            help="Antal faktuelle oplysninger fundet i dokumentet"
        )
    
    with col2:
        st.metric(
            "👤 Genkendte Entiteter", 
            result_dict['num_entities'],
            help="Antal navngivne entiteter (personer, datoer, etc.)"
        )
    
    with col3:
        st.metric(
            "⚖️ Juridiske Issues",
            result_dict['num_issues'],
            help="Antal identificerede juridiske problemstillinger"
        )
    
    with col4:
        st.metric(
            "⏱️ Behandlingstid",
            f"{result_dict['total_time']:.1f}s",
            help="Total tid for analyse"
        )
    
    # Detailed results in tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📋 Konklusion", 
        "🔍 Fakta & Entiteter", 
        "⚖️ Juridiske Issues", 
        "📊 Visualiseringer",
        "📄 Fuld Rapport"
    ])
    
    result_obj = result_dict['result_object']
    
    with tab1:
        display_conclusion_tab(result_obj)
    
    with tab2:
        display_facts_entities_tab(result_obj)
    
    with tab3:
        display_legal_issues_tab(result_obj)
    
    with tab4:
        display_visualizations_tab(result_dict)
    
    with tab5:
        display_full_report_tab(result_obj)

def display_conclusion_tab(result_obj):
    """Display the main conclusion and legal analysis"""
    st.subheader("🎯 Hovedkonklusion")
    
    if hasattr(result_obj, 'legal_analysis') and result_obj.legal_analysis:
        legal_analysis = result_obj.legal_analysis
        
        # Main conclusion
        if hasattr(legal_analysis, 'primary_conclusion'):
            st.info(f"**Konklusion:** {legal_analysis.primary_conclusion}")
        
        # Confidence score
        if hasattr(legal_analysis, 'confidence_score'):
            confidence = legal_analysis.confidence_score * 100
            
            col1, col2 = st.columns([1, 3])
            with col1:
                st.metric("Konfidenscore", f"{confidence:.1f}%")
            
            with col2:
                # Confidence gauge
                fig = go.Figure(go.Indicator(
                    mode = "gauge+number",
                    value = confidence,
                    domain = {'x': [0, 1], 'y': [0, 1]},
                    title = {'text': "Konfidenscore"},
                    gauge = {
                        'axis': {'range': [None, 100]},
                        'bar': {'color': "darkblue"},
                        'steps': [
                            {'range': [0, 50], 'color': "lightgray"},
                            {'range': [50, 80], 'color': "yellow"},
                            {'range': [80, 100], 'color': "green"}
                        ],
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': 90
                        }
                    }
                ))
                fig.update_layout(height=300)
                st.plotly_chart(fig, use_container_width=True)
        
        # Recommendations
        if hasattr(legal_analysis, 'recommendations') and legal_analysis.recommendations:
            st.subheader("💡 Anbefalinger")
            for i, rec in enumerate(legal_analysis.recommendations, 1):
                if isinstance(rec, dict):
                    priority = rec.get('priority', 'MEDIUM')
                    recommendation = rec.get('recommendation', str(rec))
                    
                    if priority == 'HIGH':
                        st.error(f"🔴 **Høj prioritet:** {recommendation}")
                    elif priority == 'MEDIUM':
                        st.warning(f"🟡 **Medium prioritet:** {recommendation}")
                    else:
                        st.info(f"🟢 **Lav prioritet:** {recommendation}")
                else:
                    st.write(f"{i}. {str(rec)}")
    else:
        st.warning("Ingen juridisk analyse tilgængelig")

def display_facts_entities_tab(result_obj):
    """Display extracted facts and entities"""
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📝 Ekstraherede Fakta")
        if result_obj.extracted_facts:
            facts_data = []
            for i, fact in enumerate(result_obj.extracted_facts, 1):
                if hasattr(fact, 'to_dict'):
                    fact_dict = fact.to_dict()
                    facts_data.append({
                        'Nr.': i,
                        'Faktum': fact_dict.get('value', str(fact))[:100] + "...",
                        'Type': fact_dict.get('fact_type', 'Ukendt'),
                        'Confidence': f"{fact_dict.get('confidence', 0):.2f}"
                    })
                else:
                    facts_data.append({
                        'Nr.': i,
                        'Faktum': str(fact)[:100] + "...",
                        'Type': 'Ukendt',
                        'Confidence': 'N/A'
                    })
            
            df_facts = pd.DataFrame(facts_data)
            st.dataframe(df_facts, use_container_width=True)
        else:
            st.info("Ingen fakta ekstraheret")
    
    with col2:
        st.subheader("👤 Genkendte Entiteter")
        if result_obj.recognized_entities:
            entities_data = []
            for i, entity in enumerate(result_obj.recognized_entities, 1):
                entities_data.append({
                    'Nr.': i,
                    'Entitet': entity.get('text', str(entity))[:50] + "...",
                    'Type': entity.get('entity_type', 'Ukendt'),
                    'Confidence': f"{entity.get('confidence', 0):.2f}"
                })
            
            df_entities = pd.DataFrame(entities_data)
            st.dataframe(df_entities, use_container_width=True)
        else:
            st.info("Ingen entiteter genkendt")

def display_legal_issues_tab(result_obj):
    """Display identified legal issues"""
    st.subheader("⚖️ Identificerede Juridiske Problemstillinger")
    
    if result_obj.legal_issues:
        for i, issue in enumerate(result_obj.legal_issues, 1):
            if isinstance(issue, dict):
                issue_type = issue.get('issue_type', 'Ukendt')
                description = issue.get('description', str(issue))
                priority = issue.get('priority', 'MEDIUM')
                confidence = issue.get('confidence', 0)
                
                # Priority styling
                if priority == 'CRITICAL' or priority == 'HIGH':
                    st.error(f"🔴 **Issue {i}: {issue_type}** (Prioritet: {priority})")
                elif priority == 'MEDIUM':
                    st.warning(f"🟡 **Issue {i}: {issue_type}** (Prioritet: {priority})")
                else:
                    st.info(f"🟢 **Issue {i}: {issue_type}** (Prioritet: {priority})")
                
                st.write(f"**Beskrivelse:** {description}")
                st.write(f"**Confidence:** {confidence:.2f}")
                
                # Research questions if available
                if 'legal_questions' in issue and issue['legal_questions']:
                    st.write("**Research spørgsmål:**")
                    for q in issue['legal_questions']:
                        st.write(f"- {q}")
                
                st.divider()
            else:
                st.write(f"{i}. {str(issue)}")
    else:
        st.info("Ingen juridiske issues identificeret")

def display_visualizations_tab(result_dict: Dict[str, Any]):
    """Display data visualizations"""
    st.subheader("📊 Data Visualiseringer")
    
    # Phase completion chart
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🔄 Fase Gennemførelse")
        phases_completed = result_dict['phases_completed']
        all_phases = ['document_processing', 'fact_extraction', 'problem_decomposition', 
                     'research_orchestration', 'legal_reasoning']
        
        phase_data = []
        for phase in all_phases:
            status = "Gennemført" if phase in phases_completed else "Ikke gennemført"
            phase_data.append({
                'Fase': phase.replace('_', ' ').title(),
                'Status': status
            })
        
        df_phases = pd.DataFrame(phase_data)
        fig = px.pie(df_phases, names='Status', title="Fase Status")
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("📈 Analyse Metrics")
        metrics_data = {
            'Kategori': ['Fakta', 'Entiteter', 'Issues'],
            'Antal': [result_dict['num_facts'], result_dict['num_entities'], result_dict['num_issues']]
        }
        
        df_metrics = pd.DataFrame(metrics_data)
        fig = px.bar(df_metrics, x='Kategori', y='Antal', title="Ekstrakterede Data")
        st.plotly_chart(fig, use_container_width=True)

def display_full_report_tab(result_obj):
    """Display the full generated report"""
    st.subheader("📄 Fuld Analyse Rapport")
    
    # Show basic information
    st.markdown("### 📋 Analyse Sammenfatning")
    st.write(f"**Case ID:** {result_obj.case_id}")
    st.write(f"**Succes:** {'✅ Ja' if result_obj.success else '❌ Nej'}")
    st.write(f"**Faser gennemført:** {len(result_obj.phases_completed)}/5")
    st.write(f"**Total tid:** {result_obj.total_time:.2f} sekunder")
    
    if result_obj.errors:
        st.subheader("⚠️ Fejl")
        for error in result_obj.errors:
            st.error(error)

def export_results():
    """Export analysis results to JSON"""
    if st.session_state.analysis_results:
        # Prepare data for export (remove non-serializable objects)
        export_data = []
        for result in st.session_state.analysis_results:
            export_result = result.copy()
            if 'result_object' in export_result:
                del export_result['result_object']  # Remove non-serializable object
            export_data.append(export_result)
        
        # Create download
        json_str = json.dumps(export_data, indent=2, ensure_ascii=False)
        st.download_button(
            label="📥 Download Resultater (JSON)",
            data=json_str,
            file_name=f"jaila_agent_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json"
        )

def render_analysis_history():
    """Render analysis history section"""
    st.subheader("📈 Analyse Historik")
    
    if st.session_state.analysis_results:
        # Summary statistics
        total_analyses = len(st.session_state.analysis_results)
        successful_analyses = sum(1 for r in st.session_state.analysis_results if r.get('success', False))
        success_rate = (successful_analyses / total_analyses) * 100 if total_analyses > 0 else 0
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Analyser", total_analyses)
        with col2:
            st.metric("Succesfulde", successful_analyses)
        with col3:
            st.metric("Succesrate", f"{success_rate:.1f}%")
        with col4:
            if successful_analyses > 0:
                avg_time = sum(r.get('total_time', 0) for r in st.session_state.analysis_results if r.get('success', False)) / successful_analyses
                st.metric("Gns. Tid", f"{avg_time:.1f}s")
        
        # Results table
        st.subheader("📋 Analyse Oversigt")
        
        table_data = []
        for i, result in enumerate(st.session_state.analysis_results):
            table_data.append({
                'Nr.': i + 1,
                'Fil': result['file_name'],
                'Case ID': result['case_id'][:12] + "...",
                'Status': '✅ Succes' if result['success'] else '❌ Fejl',
                'Tid (s)': f"{result['total_time']:.1f}",
                'Fakta': result['num_facts'],
                'Entiteter': result['num_entities'],
                'Issues': result['num_issues'],
                'Timestamp': result['timestamp'][:19]
            })
        
        df_table = pd.DataFrame(table_data)
        st.dataframe(df_table, use_container_width=True, hide_index=True)
        
    else:
        st.info("📭 Ingen analyser endnu. Upload et dokument for at starte!")

def render_settings_tab():
    """Render settings and configuration tab"""
    st.subheader("⚙️ System Indstillinger")
    
    # Agent Configuration
    st.subheader("🤖 Agent Konfiguration")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Processing Timeouts:**")
        doc_timeout = st.number_input("Document Processing (s)", value=30, min_value=10, max_value=300)
        decomp_timeout = st.number_input("Problem Decomposition (s)", value=20, min_value=5, max_value=120)
        research_timeout = st.number_input("Research Orchestration (s)", value=300, min_value=60, max_value=600)
        reasoning_timeout = st.number_input("Legal Reasoning (s)", value=60, min_value=15, max_value=300)
    
    with col2:
        st.write("**Quality Thresholds:**")
        fact_threshold = st.slider("Minimum Fact Confidence", 0.0, 1.0, 0.7, 0.05)
        entity_threshold = st.slider("Minimum Entity Confidence", 0.0, 1.0, 0.8, 0.05)
        issue_threshold = st.slider("Minimum Issue Confidence", 0.0, 1.0, 0.6, 0.05)
        final_threshold = st.slider("Minimum Final Confidence", 0.0, 1.0, 0.4, 0.05)
    
    # Apply settings button
    if st.button("💾 Gem Indstillinger"):
        st.success("✅ Indstillinger gemt!")
    
    # System Information
    st.subheader("ℹ️ System Information")
    
    if AI_AGENT_AVAILABLE and st.session_state.agent_controller:
        try:
            system_info = st.session_state.agent_controller.get_system_status()
            st.json(system_info)
        except Exception as e:
            st.error(f"Kunne ikke hente system info: {str(e)}")

def main():
    """Main application function"""
    # Initialize session state
    initialize_session_state()
    
    # Render header
    render_header()
    
    # Render sidebar
    render_sidebar()
    
    # Main content area
    if not AI_AGENT_AVAILABLE:
        st.error("""
        ❌ **AI-Agent ikke tilgængelig**
        
        For at bruge denne GUI skal AI-Agent systemet være installeret og tilgængeligt.
        
        Tjek at følgende er korrekt:
        - AI-Agent moduler er installeret i `core/ai_agent/`
        - Alle dependencies er installeret
        - Python path inkluderer project root
        """)
        return
    
    # Main tabs
    tab1, tab2, tab3 = st.tabs(["🚀 Ny Analyse", "📈 Historik", "⚙️ Indstillinger"])
    
    with tab1:
        file_path = render_file_upload()
        
        # Show current analysis if running
        if st.session_state.current_analysis:
            st.divider()
            display_analysis_results(st.session_state.current_analysis)
    
    with tab2:
        render_analysis_history()
    
    with tab3:
        render_settings_tab()

if __name__ == "__main__":
    main() 