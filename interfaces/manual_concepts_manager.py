import streamlit as st
import yaml
import json
from pathlib import Path
from typing import Dict, List, Optional, Set
from datetime import datetime
import pandas as pd

# Import the legal concepts system
try:
    from core.ai_agent.config.danish_legal_concepts_loader import DanishLegalConceptsLoader, LegalConcept
    from core.ai_agent.config.legal_concepts_approval_system import LegalConceptsApprovalSystem, TermSubmission, TermStatus
    SYSTEM_AVAILABLE = True
except ImportError:
    SYSTEM_AVAILABLE = False
    st.error("Juridiske konceptsystemer er ikke tilgængelige")

class ManualConceptsManager:
    """Manual interface for managing legal concepts, synonyms and keywords"""
    
    def __init__(self):
        self.config_dir = Path("config")
        self.config_dir.mkdir(exist_ok=True)
        
        # File paths
        self.manual_concepts_file = self.config_dir / "manual_legal_concepts.yaml"
        self.user_additions_file = self.config_dir / "user_concept_additions.yaml"
        self.keywords_file = self.config_dir / "legal_keywords.yaml"
        
        # Initialize systems if available
        if SYSTEM_AVAILABLE:
            self.concepts_loader = DanishLegalConceptsLoader()
            self.approval_system = LegalConceptsApprovalSystem()
        
        # Load existing manual concepts
        self.manual_concepts = self._load_manual_concepts()
        self.user_additions = self._load_user_additions()
        self.keywords = self._load_keywords()
    
    def _load_manual_concepts(self) -> Dict[str, List[str]]:
        """Load manually defined concepts"""
        if self.manual_concepts_file.exists():
            with open(self.manual_concepts_file, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f) or {}
        return {
            'skattepligt': ['fuldt skattepligtig', 'begrænset skattepligtig', 'skattesubjekt'],
            'bopæl': ['hjemsted', 'bolig', 'ophold', 'tilknytning'],
            'indkomst': ['løn', 'honorar', 'provision', 'bonus', 'naturalydelser'],
            'fradrag': ['ligningsmæssigt fradrag', 'standardfradrag', 'bundfradrag'],
            'koordination': ['dobbeltbeskatning', 'udlandslempelse', 'creditlempelse']
        }
    
    def _load_user_additions(self) -> Dict[str, Dict]:
        """Load user additions with metadata"""
        if self.user_additions_file.exists():
            with open(self.user_additions_file, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f) or {}
        return {}
    
    def _load_keywords(self) -> Dict[str, List[str]]:
        """Load legal keywords by category"""
        if self.keywords_file.exists():
            with open(self.keywords_file, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f) or {}
        return {
            'skattelovgivning': ['skat', 'afgift', 'moms', 'told'],
            'personer': ['fysisk person', 'juridisk person', 'selskab'],
            'geografi': ['Danmark', 'udland', 'EU', 'tredjeland'],
            'tid': ['skatteår', 'indkomstår', 'opgørelsesperiode']
        }
    
    def save_manual_concepts(self):
        """Save manual concepts to file"""
        with open(self.manual_concepts_file, 'w', encoding='utf-8') as f:
            yaml.dump(self.manual_concepts, f, default_flow_style=False, allow_unicode=True)
    
    def save_user_additions(self):
        """Save user additions to file"""
        with open(self.user_additions_file, 'w', encoding='utf-8') as f:
            yaml.dump(self.user_additions, f, default_flow_style=False, allow_unicode=True)
    
    def save_keywords(self):
        """Save keywords to file"""
        with open(self.keywords_file, 'w', encoding='utf-8') as f:
            yaml.dump(self.keywords, f, default_flow_style=False, allow_unicode=True)
    
    def add_synonym_to_concept(self, concept_name: str, synonym: str, source: str = "manual"):
        """Add a synonym to an existing concept"""
        if concept_name not in self.manual_concepts:
            self.manual_concepts[concept_name] = []
        
        if synonym not in self.manual_concepts[concept_name]:
            self.manual_concepts[concept_name].append(synonym)
            
            # Track the addition
            addition_key = f"{concept_name}:{synonym}"
            self.user_additions[addition_key] = {
                'concept': concept_name,
                'term': synonym,
                'source': source,
                'added_date': datetime.now().isoformat(),
                'status': 'active'
            }
            
            return True
        return False
    
    def create_new_concept(self, concept_name: str, synonyms: List[str], source: str = "manual"):
        """Create a new legal concept with synonyms"""
        self.manual_concepts[concept_name] = synonyms
        
        # Track each synonym addition
        for synonym in synonyms:
            addition_key = f"{concept_name}:{synonym}"
            self.user_additions[addition_key] = {
                'concept': concept_name,
                'term': synonym,
                'source': source,
                'added_date': datetime.now().isoformat(),
                'status': 'active'
            }
    
    def add_keyword_category(self, category: str, keywords: List[str]):
        """Add a new keyword category"""
        self.keywords[category] = keywords
    
    def submit_to_approval_system(self, concept_name: str, terms: List[str], context: str = ""):
        """Submit terms to the approval system for AI learning"""
        if not SYSTEM_AVAILABLE:
            st.warning("Godkendelsessystem ikke tilgængeligt")
            return False
        
        try:
            for term in terms:
                submission = TermSubmission(
                    term=term,
                    context=context or f"Manuel tilføjelse til koncept: {concept_name}",
                    confidence=1.0,  # High confidence for manual additions
                    usage_count=1,
                    detected_concept=concept_name,
                    source_info={'source': 'manual_addition', 'user': 'manual'},
                    submitted_date=datetime.now()
                )
                
                self.approval_system.submit_term_for_approval(submission)
            
            return True
        except Exception as e:
            st.error(f"Fejl ved indsendelse til godkendelsessystem: {e}")
            return False

def run_manual_concepts_interface():
    """Main Streamlit interface for manual concepts management"""
    
    st.title("🔧 Manuel Juridisk Begrebsadministration")
    st.markdown("*Tilføj og administrer juridiske synonymer og nøgleord*")
    
    if not SYSTEM_AVAILABLE:
        st.error("⚠️ Juridiske konceptsystemer er ikke tilgængelige")
        return
    
    # Initialize manager
    if 'concepts_manager' not in st.session_state:
        st.session_state.concepts_manager = ManualConceptsManager()
    
    manager = st.session_state.concepts_manager
    
    # Sidebar navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox(
        "Vælg funktion:",
        ["📝 Tilføj Synonymer", "🆕 Opret Nyt Koncept", "🏷️ Administrer Nøgleord", 
         "📊 Oversigt", "💾 Import/Export", "🔄 Integration"]
    )
    
    if page == "📝 Tilføj Synonymer":
        show_add_synonyms_page(manager)
    elif page == "🆕 Opret Nyt Koncept":
        show_create_concept_page(manager)
    elif page == "🏷️ Administrer Nøgleord":
        show_manage_keywords_page(manager)
    elif page == "📊 Oversigt":
        show_overview_page(manager)
    elif page == "💾 Import/Export":
        show_import_export_page(manager)
    elif page == "🔄 Integration":
        show_integration_page(manager)

def show_add_synonyms_page(manager: ManualConceptsManager):
    """Page for adding synonyms to existing concepts"""
    
    st.header("📝 Tilføj Synonymer til Eksisterende Koncepter")
    
    # Select existing concept
    concept_names = list(manager.manual_concepts.keys())
    if not concept_names:
        st.warning("Ingen koncepter fundet. Opret først et nyt koncept.")
        return
    
    selected_concept = st.selectbox("Vælg koncept:", concept_names)
    
    if selected_concept:
        st.subheader(f"Nuværende synonymer for '{selected_concept}':")
        current_synonyms = manager.manual_concepts[selected_concept]
        
        # Display current synonyms as tags
        cols = st.columns(min(len(current_synonyms), 4))
        for i, synonym in enumerate(current_synonyms):
            with cols[i % 4]:
                st.markdown(f"`{synonym}`")
        
        st.markdown("---")
        
        # Add new synonyms
        st.subheader("Tilføj nye synonymer:")
        
        # Single synonym input
        new_synonym = st.text_input("Enkelt synonym:", placeholder="f.eks. 'skatteyder'")
        
        if st.button("➕ Tilføj Enkelt Synonym"):
            if new_synonym.strip():
                if manager.add_synonym_to_concept(selected_concept, new_synonym.strip()):
                    manager.save_manual_concepts()
                    manager.save_user_additions()
                    st.success(f"✅ Tilføjet '{new_synonym}' til '{selected_concept}'")
                    st.rerun()
                else:
                    st.warning(f"'{new_synonym}' findes allerede i '{selected_concept}'")
            else:
                st.error("Indtast venligst et synonym")
        
        # Multiple synonyms input
        st.markdown("**Eller tilføj flere synonymer på én gang:**")
        multiple_synonyms = st.text_area(
            "Flere synonymer (ét per linje):",
            placeholder="skatteyder\nindkomstmodtager\nskattepligtig person"
        )
        
        if st.button("➕ Tilføj Flere Synonymer"):
            if multiple_synonyms.strip():
                synonyms_list = [s.strip() for s in multiple_synonyms.split('\n') if s.strip()]
                added_count = 0
                
                for synonym in synonyms_list:
                    if manager.add_synonym_to_concept(selected_concept, synonym):
                        added_count += 1
                
                if added_count > 0:
                    manager.save_manual_concepts()
                    manager.save_user_additions()
                    st.success(f"✅ Tilføjet {added_count} nye synonymer til '{selected_concept}'")
                    st.rerun()
                else:
                    st.warning("Ingen nye synonymer blev tilføjet (måske findes de allerede)")

def show_create_concept_page(manager: ManualConceptsManager):
    """Page for creating new legal concepts"""
    
    st.header("🆕 Opret Nyt Juridisk Koncept")
    
    # New concept form
    with st.form("new_concept_form"):
        concept_name = st.text_input(
            "Konceptnavn:",
            placeholder="f.eks. 'ejendomsbeskatning'",
            help="Brug små bogstaver og undgå mellemrum"
        )
        
        concept_description = st.text_area(
            "Beskrivelse (valgfri):",
            placeholder="Kort beskrivelse af det juridiske koncept"
        )
        
        synonyms_input = st.text_area(
            "Synonymer (ét per linje):",
            placeholder="ejendomsavance\nfasteejendom\ngrundværdi\nbyggeværdi",
            help="Indtast alle relaterede termer, ét per linje"
        )
        
        submit_to_ai = st.checkbox(
            "Send også til AI-godkendelsessystem",
            help="Indsend termerne til AI-systemet for læring og godkendelse"
        )
        
        if st.form_submit_button("🆕 Opret Koncept"):
            if concept_name.strip() and synonyms_input.strip():
                synonyms_list = [s.strip() for s in synonyms_input.split('\n') if s.strip()]
                
                if concept_name in manager.manual_concepts:
                    st.error(f"Konceptet '{concept_name}' findes allerede!")
                else:
                    # Create the concept
                    manager.create_new_concept(concept_name, synonyms_list)
                    manager.save_manual_concepts()
                    manager.save_user_additions()
                    
                    st.success(f"✅ Oprettet nyt koncept '{concept_name}' med {len(synonyms_list)} synonymer")
                    
                    # Submit to AI system if requested
                    if submit_to_ai:
                        context = f"Nyt manuelt koncept: {concept_description}" if concept_description else ""
                        if manager.submit_to_approval_system(concept_name, synonyms_list, context):
                            st.success("📤 Sendt til AI-godkendelsessystem")
                        else:
                            st.warning("⚠️ Kunne ikke sende til AI-godkendelsessystem")
                    
                    st.rerun()
            else:
                st.error("Udfyld venligst konceptnavn og mindst ét synonym")

def show_manage_keywords_page(manager: ManualConceptsManager):
    """Page for managing legal keywords by category"""
    
    st.header("🏷️ Administrer Juridiske Nøgleord")
    
    # Display existing keyword categories
    st.subheader("Eksisterende Nøgleordskategorier:")
    
    for category, keywords in manager.keywords.items():
        with st.expander(f"📂 {category} ({len(keywords)} nøgleord)"):
            st.write("**Nøgleord:**")
            cols = st.columns(min(len(keywords), 3))
            for i, keyword in enumerate(keywords):
                with cols[i % 3]:
                    st.markdown(f"• `{keyword}`")
            
            # Add new keywords to existing category
            new_keyword = st.text_input(f"Tilføj nøgleord til '{category}':", key=f"keyword_{category}")
            if st.button(f"➕ Tilføj", key=f"add_keyword_{category}"):
                if new_keyword.strip() and new_keyword.strip() not in keywords:
                    manager.keywords[category].append(new_keyword.strip())
                    manager.save_keywords()
                    st.success(f"✅ Tilføjet '{new_keyword}' til '{category}'")
                    st.rerun()
    
    st.markdown("---")
    
    # Create new keyword category
    st.subheader("Opret Ny Nøgleordskategori:")
    
    with st.form("new_keyword_category"):
        category_name = st.text_input("Kategorinavn:", placeholder="f.eks. 'procedurerret'")
        keywords_input = st.text_area(
            "Nøgleord (ét per linje):",
            placeholder="sagsbehandling\nklagemuligheder\nfrister"
        )
        
        if st.form_submit_button("🆕 Opret Kategori"):
            if category_name.strip() and keywords_input.strip():
                keywords_list = [k.strip() for k in keywords_input.split('\n') if k.strip()]
                
                if category_name in manager.keywords:
                    st.error(f"Kategorien '{category_name}' findes allerede!")
                else:
                    manager.add_keyword_category(category_name, keywords_list)
                    manager.save_keywords()
                    st.success(f"✅ Oprettet kategori '{category_name}' med {len(keywords_list)} nøgleord")
                    st.rerun()

def show_overview_page(manager: ManualConceptsManager):
    """Overview page showing all concepts and statistics"""
    
    st.header("📊 Oversigt over Juridiske Koncepter")
    
    # Statistics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Koncepter", len(manager.manual_concepts))
    
    with col2:
        total_synonyms = sum(len(synonyms) for synonyms in manager.manual_concepts.values())
        st.metric("Synonymer", total_synonyms)
    
    with col3:
        st.metric("Nøgleordskategorier", len(manager.keywords))
    
    with col4:
        total_keywords = sum(len(keywords) for keywords in manager.keywords.values())
        st.metric("Nøgleord", total_keywords)
    
    # Detailed concept overview
    st.subheader("Detaljeret Konceptoversigt:")
    
    # Create dataframe for better display
    concept_data = []
    for concept, synonyms in manager.manual_concepts.items():
        concept_data.append({
            'Koncept': concept,
            'Antal Synonymer': len(synonyms),
            'Synonymer': ', '.join(synonyms[:3]) + ('...' if len(synonyms) > 3 else ''),
            'Seneste Tilføjelser': len([a for a in manager.user_additions.values() 
                                      if a.get('concept') == concept])
        })
    
    if concept_data:
        df = pd.DataFrame(concept_data)
        st.dataframe(df, use_container_width=True)
    
    # Recent additions
    st.subheader("Seneste Tilføjelser:")
    
    recent_additions = sorted(
        manager.user_additions.values(),
        key=lambda x: x.get('added_date', ''),
        reverse=True
    )[:10]
    
    if recent_additions:
        for addition in recent_additions:
            col1, col2, col3 = st.columns([2, 2, 1])
            with col1:
                st.write(f"**{addition.get('concept', 'N/A')}**")
            with col2:
                st.write(f"`{addition.get('term', 'N/A')}`")
            with col3:
                date_str = addition.get('added_date', '')[:10] if addition.get('added_date') else 'N/A'
                st.write(date_str)
    else:
        st.info("Ingen tilføjelser endnu")

def show_import_export_page(manager: ManualConceptsManager):
    """Page for importing and exporting concepts"""
    
    st.header("💾 Import/Export Juridiske Koncepter")
    
    # Export section
    st.subheader("📤 Eksporter Koncepter")
    
    export_format = st.selectbox("Vælg format:", ["YAML", "JSON", "CSV"])
    
    if st.button("📥 Download Koncepter"):
        if export_format == "YAML":
            data = yaml.dump({
                'concepts': manager.manual_concepts,
                'keywords': manager.keywords,
                'user_additions': manager.user_additions
            }, default_flow_style=False, allow_unicode=True)
            st.download_button(
                "💾 Download YAML",
                data=data,
                file_name="juridiske_koncepter.yaml",
                mime="application/x-yaml"
            )
        
        elif export_format == "JSON":
            data = json.dumps({
                'concepts': manager.manual_concepts,
                'keywords': manager.keywords,
                'user_additions': manager.user_additions
            }, indent=2, ensure_ascii=False)
            st.download_button(
                "💾 Download JSON",
                data=data,
                file_name="juridiske_koncepter.json",
                mime="application/json"
            )
    
    st.markdown("---")
    
    # Import section
    st.subheader("📤 Importer Koncepter")
    
    uploaded_file = st.file_uploader(
        "Upload konceptfil:",
        type=['yaml', 'yml', 'json'],
        help="Upload en YAML eller JSON fil med juridiske koncepter"
    )
    
    if uploaded_file is not None:
        try:
            content = uploaded_file.read().decode('utf-8')
            
            if uploaded_file.name.endswith(('.yaml', '.yml')):
                data = yaml.safe_load(content)
            else:
                data = json.loads(content)
            
            st.write("**Preview af importerede data:**")
            st.json(data)
            
            if st.button("✅ Importer Data"):
                # Merge imported concepts
                if 'concepts' in data:
                    for concept, synonyms in data['concepts'].items():
                        if concept in manager.manual_concepts:
                            # Merge synonyms
                            existing = set(manager.manual_concepts[concept])
                            new_synonyms = set(synonyms)
                            manager.manual_concepts[concept] = list(existing.union(new_synonyms))
                        else:
                            manager.manual_concepts[concept] = synonyms
                
                # Merge keywords
                if 'keywords' in data:
                    for category, keywords in data['keywords'].items():
                        if category in manager.keywords:
                            existing = set(manager.keywords[category])
                            new_keywords = set(keywords)
                            manager.keywords[category] = list(existing.union(new_keywords))
                        else:
                            manager.keywords[category] = keywords
                
                # Save changes
                manager.save_manual_concepts()
                manager.save_keywords()
                
                st.success("✅ Data importeret succesfuldt!")
                st.rerun()
                
        except Exception as e:
            st.error(f"Fejl ved import: {e}")

def show_integration_page(manager: ManualConceptsManager):
    """Page for integration with AI systems"""
    
    st.header("🔄 Integration med AI-Systemer")
    
    if not SYSTEM_AVAILABLE:
        st.error("AI-systemer er ikke tilgængelige")
        return
    
    # Status of AI systems
    st.subheader("📊 System Status")
    
    try:
        # Check concepts loader
        concepts_count = len(manager.concepts_loader.concepts) if hasattr(manager.concepts_loader, 'concepts') else 0
        st.success(f"✅ Konceptloader: {concepts_count} koncepter")
        
        # Check approval system
        pending_count = len([t for t in manager.approval_system.pending_terms.values() 
                           if t.status == TermStatus.PENDING])
        st.success(f"✅ Godkendelsessystem: {pending_count} ventende termer")
        
    except Exception as e:
        st.error(f"Fejl ved systemcheck: {e}")
    
    st.markdown("---")
    
    # Sync with AI systems
    st.subheader("🔄 Synkroniser med AI-Systemer")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("📤 Send Alle Koncepter til Godkendelse"):
            success_count = 0
            for concept, synonyms in manager.manual_concepts.items():
                if manager.submit_to_approval_system(concept, synonyms, "Manuel synkronisering"):
                    success_count += 1
            
            if success_count > 0:
                st.success(f"✅ Sendt {success_count} koncepter til godkendelse")
            else:
                st.warning("⚠️ Ingen koncepter blev sendt")
    
    with col2:
        if st.button("📥 Hent Godkendte Termer"):
            st.info("🔄 Funktion under udvikling...")
    
    # Manual term submission
    st.subheader("📝 Manuel Term Indsendelse")
    
    with st.form("manual_submission"):
        term = st.text_input("Term:", placeholder="f.eks. 'ejendomsskat'")
        concept = st.selectbox("Tilhørende koncept:", list(manager.manual_concepts.keys()))
        context = st.text_area("Kontekst:", placeholder="Hvor blev termen fundet eller hvorfor er den relevant?")
        
        if st.form_submit_button("📤 Send til Godkendelse"):
            if term.strip() and concept:
                if manager.submit_to_approval_system(concept, [term], context):
                    st.success(f"✅ Sendt '{term}' til godkendelse under koncept '{concept}'")
                else:
                    st.error("❌ Fejl ved indsendelse")

# Main execution
if __name__ == "__main__":
    st.set_page_config(
        page_title="Manuel Juridisk Begrebsadministration",
        page_icon="🔧",
        layout="wide"
    )
    
    run_manual_concepts_interface()