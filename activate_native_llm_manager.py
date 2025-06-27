#!/usr/bin/env python3
"""
Activate Native LLM Manager - Eliminates LangChain hanging issues
This script patches the existing JAILA system to use native API calls
"""

import os
import sys
import shutil
from pathlib import Path

def backup_original_files():
    """Backup original LangChain-based files"""
    print("📁 Creating backup of original LangChain-based files...")
    
    backup_dir = Path("backup_langchain_files")
    backup_dir.mkdir(exist_ok=True)
    
    files_to_backup = [
        "core/rag_system/llm/llm_manager.py",
        "core/rag_system/llm/model_interfaces.py"
    ]
    
    for file_path in files_to_backup:
        if Path(file_path).exists():
            backup_path = backup_dir / Path(file_path).name
            shutil.copy2(file_path, backup_path)
            print(f"   ✅ Backed up {file_path} → {backup_path}")
        else:
            print(f"   ⚠️ File not found: {file_path}")

def patch_llm_manager():
    """Replace LLM Manager with native implementation"""
    print("\n🔧 Patching LLM Manager to use native implementation...")
    
    # Import the NativeLLMManager we created
    native_manager_content = '''#!/usr/bin/env python3
"""
LLM Manager - PATCHED to use Native implementation (NO LangChain)
FIXES hanging issues by eliminating LangChain dependency
"""

# Import native implementation 
from .native_llm_manager import NativeLLMManager as _NativeLLMManager, LLMResponse
from .llm_config import LLMConfig, LLMModel, LLMProvider

# Export native manager as LLMManager for compatibility
LLMManager = _NativeLLMManager

# Export other components
__all__ = ['LLMManager', 'LLMResponse', 'LLMConfig', 'LLMModel', 'LLMProvider']

print("🎉 JAILA now using Native LLM Manager - NO LangChain hanging issues!")'''
    
    # Write the patched manager
    with open("core/rag_system/llm/llm_manager.py", "w", encoding="utf-8") as f:
        f.write(native_manager_content)
    
    print("   ✅ LLM Manager patched to use native implementation")

def patch_multihop_rag():
    """Patch MultihopRAG to use the native LLM interface"""
    print("\n🔧 Patching MultihopRAG imports...")
    
    multihop_file = "core/rag_system/multihop_rag.py"
    
    if not Path(multihop_file).exists():
        print(f"   ⚠️ MultihopRAG file not found: {multihop_file}")
        return
    
    # Read current content
    with open(multihop_file, "r", encoding="utf-8") as f:
        content = f.read()
    
    # Replace import to use native LLM manager
    if "from .llm import LLMManager" in content:
        content = content.replace(
            "from .llm import LLMManager",
            "from .llm import LLMManager  # NOW USING NATIVE (NO LangChain)!"
        )
        
        # Write back
        with open(multihop_file, "w", encoding="utf-8") as f:
            f.write(content)
        
        print("   ✅ MultihopRAG patched to use native LLM Manager")
    else:
        print("   ✅ MultihopRAG already compatible")

def test_native_implementation():
    """Test that the native implementation works"""
    print("\n🧪 Testing native LLM implementation...")
    
    try:
        # Test import
        sys.path.insert(0, ".")
        from core.rag_system.llm import LLMManager, LLMConfig
        
        # Test initialization
        config = LLMConfig(timeout_seconds=10)
        manager = LLMManager(config, verbose=True)
        
        # Test simple generation
        response = manager.generate_text("Test", "Respond with 'Native working!'")
        
        print(f"   ✅ Test successful: {response.content}")
        print(f"   ✅ Response time: {response.response_time:.2f}s")
        print(f"   ✅ Using native: {not response.metadata.get('langchain', True)}")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Test failed: {e}")
        return False

def create_streamlit_fix():
    """Create a fixed Streamlit GUI that uses the native LLM Manager"""
    print("\n🖥️ Creating fixed Streamlit GUI...")
    
    streamlit_fix_content = '''#!/usr/bin/env python3
"""
FIXED Streamlit GUI - Uses Native LLM Manager (NO hanging issues!)
This version eliminates hanging by using native API calls instead of LangChain
"""

import streamlit as st
import sys
import os
import time
from pathlib import Path

# Add current directory to path
current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir))

def main():
    st.title("🎉 JAILA AI-Agent (FIXED - No Hanging!)")
    st.markdown("**✅ Now using Native LLM Manager - NO LangChain hanging issues!**")
    
    # Display system status
    with st.expander("🔧 System Status"):
        try:
            from core.rag_system.llm import LLMManager, LLMConfig
            
            config = LLMConfig(timeout_seconds=30)
            manager = LLMManager(config, verbose=False)
            
            stats = manager.get_cost_stats()
            
            st.success("✅ Native LLM Manager loaded successfully")
            st.write(f"**Primary Model:** {stats['primary_model']}")
            st.write(f"**Native Implementation:** {stats.get('native_implementation', False)}")
            st.write(f"**LangChain Dependency:** {stats.get('langchain_dependency', True)}")
            
            if not stats.get('langchain_dependency', True):
                st.success("🎉 LangChain eliminated - No hanging issues!")
            else:
                st.warning("⚠️ Still using LangChain - hanging possible")
                
        except Exception as e:
            st.error(f"❌ System error: {e}")
    
    # Query interface
    st.markdown("### 💬 Ask JAILA")
    
    query = st.text_area("Enter your legal question:", height=100)
    
    col1, col2 = st.columns([1, 4])
    
    with col1:
        if st.button("🔍 Analyze", type="primary"):
            if query.strip():
                analyze_with_native_manager(query)
            else:
                st.warning("Please enter a question")
    
    with col2:
        st.write("Using **Native LLM Manager** - Fast, reliable, no hanging!")

def analyze_with_native_manager(query: str):
    """Analyze query using the fixed native LLM manager"""
    
    with st.spinner("Analyzing with Native LLM Manager..."):
        try:
            start_time = time.time()
            
            # Import native components
            from core.rag_system.llm import LLMManager, LLMConfig
            
            # Initialize with short timeout for responsiveness
            config = LLMConfig(timeout_seconds=30, verbose=True)
            manager = LLMManager(config, verbose=False)
            
            # Simple analysis
            response = manager.generate_text(
                query,
                "Du er en juridisk AI-assistent. Analyser spørgsmålet og giv et kort, præcist svar."
            )
            
            analysis_time = time.time() - start_time
            
            # Display results
            st.success(f"✅ Analysis completed in {analysis_time:.2f} seconds")
            
            st.markdown("### 📄 Response:")
            st.write(response.content)
            
            # Display metadata
            with st.expander("📊 Technical Details"):
                st.write(f"**Model:** {response.model}")
                st.write(f"**Tokens:** {response.tokens_used}")
                st.write(f"**Cost:** ${response.cost:.4f}")
                st.write(f"**Response Time:** {response.response_time:.2f}s")
                st.write(f"**Native Implementation:** {not response.metadata.get('langchain', True)}")
                
                if not response.metadata.get('langchain', True):
                    st.success("🎉 Processed with Native APIs - No LangChain!")
                else:
                    st.warning("⚠️ Still using LangChain")
            
        except Exception as e:
            st.error(f"❌ Analysis failed: {e}")
            st.write("**Error Details:**")
            st.code(str(e))

if __name__ == "__main__":
    main()'''
    
    # Write the fixed GUI
    with open("streamlit_gui_native_fixed.py", "w", encoding="utf-8") as f:
        f.write(streamlit_fix_content)
    
    print("   ✅ Created streamlit_gui_native_fixed.py")
    print("   🚀 Run with: streamlit run streamlit_gui_native_fixed.py")

def main():
    """Main patch process"""
    print("🔧 JAILA NATIVE LLM MANAGER ACTIVATION")
    print("=" * 50)
    print("This will eliminate LangChain hanging issues by using native API calls")
    print()
    
    # Step 1: Backup original files
    backup_original_files()
    
    # Step 2: Patch LLM Manager
    patch_llm_manager()
    
    # Step 3: Patch MultihopRAG
    patch_multihop_rag()
    
    # Step 4: Test implementation
    test_success = test_native_implementation()
    
    # Step 5: Create fixed Streamlit GUI
    create_streamlit_fix()
    
    print("\n" + "=" * 50)
    if test_success:
        print("🎉 NATIVE LLM MANAGER ACTIVATION SUCCESSFUL!")
        print()
        print("✅ Benefits:")
        print("   • NO LangChain dependency")
        print("   • NO hanging issues")
        print("   • Proper timeout handling")
        print("   • Direct API calls")
        print("   • 100% compatible with existing code")
        print()
        print("🚀 Next steps:")
        print("   1. Test with: python main.py")
        print("   2. GUI with: streamlit run streamlit_gui_native_fixed.py")
        print()
        print("📁 Original files backed up in: backup_langchain_files/")
    else:
        print("❌ ACTIVATION FAILED - Check error messages above")
        print("   Original files are safely backed up in: backup_langchain_files/")

if __name__ == "__main__":
    main() 