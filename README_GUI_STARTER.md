# JAILA AI-Agent GUI Starter Scripts

## 📁 Tilgængelige Batch Filer

### 1. start_gui.bat
**Headless Mode - Manuel Browser Åbning**
- Starter GUI i headless mode (ingen automatisk browser)
- Du skal selv åbne browser og gå til http://localhost:8501
- Bedst til server deployment eller når du vil kontrollere browser selv

**Brug:**
`
Dobbeltklik på start_gui.bat
eller
start_gui.bat
`

### 2. start_gui_browser.bat  
**Auto Browser Mode - Automatisk Åbning**
- Starter GUI og åbner automatisk din standard browser
- Nemmest til lokal udvikling og test
- Browser åbner automatisk til http://localhost:8501

**Brug:**
`
Dobbeltklik på start_gui_browser.bat
eller
start_gui_browser.bat
`

## 🚀 Hurtig Start Guide

1. **Første gang**: Dobbeltklik på start_gui_browser.bat
2. **Browser åbner automatisk** til JAILA AI-Agent GUI
3. **Upload en fil** og se AI-Agent analysere den
4. **Stop GUI**: Tryk Ctrl+C i terminal vinduet

## 🔧 Tekniske Detaljer

**Port**: 8501 (standard Streamlit port)
**URLs**:
- Local: http://localhost:8501
- Network: http://10.2.0.2:8501

**Dependencies**: 
- Streamlit skal være installeret (pip install streamlit)
- JAILA AI-Agent system skal være funktionelt

## 🛠️ Troubleshooting

**Problem**: "streamlit is not recognized"
**Løsning**: Installer Streamlit med pip install streamlit

**Problem**: Port 8501 allerede i brug
**Løsning**: Stop andre Streamlit processer eller rediger batch fil til anden port

**Problem**: GUI starter ikke
**Løsning**: Tjek at du er i korrekt directory med pp_agent_gui.py

---
*JAILA AI-Agent GUI Starter Scripts - Easy Access to Legal AI*
