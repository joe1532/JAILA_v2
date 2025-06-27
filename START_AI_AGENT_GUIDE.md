# 🚀 JAILA AI-Agent Start Guide

## ✅ **LØSNING: Din AI-Agent virker allerede!**

Din AI-Agent kan **allerede forbinde til Hetzner serveren** og fungerer perfekt. Problemet var kun PowerShell syntax.

---

## 🎯 **3 Måder at Starte AI-Agent:**

### **1. 🖱️ DOBBELTKLIK METODE (Anbefalet)**

**Windows Explorer:**
1. Åbn Windows Stifinder (File Explorer)
2. Naviger til `C:\Skatdata\Weaviate\JAILA RAG`
3. **Dobbeltklik på `start_ai_agent.bat`**
4. ✅ AI-Agent starter automatisk!

### **2. 💻 POWERSHELL METODE**

**PowerShell Terminal:**
```powershell
cd "C:\Skatdata\Weaviate\JAILA RAG"
.\start_ai_agent.bat
```

**⚠️ VIGTIGT:** Du SKAL bruge `.\` foran batch filnavnet i PowerShell!

### **3. 🐍 DIREKTE PYTHON METODE**

**Hvis batch fil ikke virker:**
```powershell
cd "C:\Skatdata\Weaviate\JAILA RAG"
python ai_agent_terminal.py
```

---

## 📊 **System Status - Alt Virker!**

✅ **Hetzner Forbindelse**: `http://37.27.205.43:8080` - FUNGERER  
✅ **RAG Adapter**: Alle 4 tools tilgængelige  
✅ **Database Search**: 4 sources fundet på 12 sekunder  
✅ **AI-Agent Components**: Alle komponenter initialiseret  

---

## 💡 **Sådan Bruger Du AI-Agent:**

### **Step 1: Start Systemet**
- Dobbeltklik på `start_ai_agent.bat` ELLER
- Brug PowerShell: `.\start_ai_agent.bat`

### **Step 2: Placer Input Filer**
**Placer filer i: `AI-agent input\` mappen**

**Understøttede formater:**
- `.txt` - Plain text spørgsmål
- `.md` - Markdown formaterede spørgsmål  
- `.json` - Strukturerede queries

**Eksempel input fil (`test_query.txt`):**
```
Hvad er forskellen mellem ligningslovens § 15 P og § 15 O?

Jeg vil gerne have en detaljeret sammenligning af disse to bestemmelser
med fokus på anvendelsesområder og betingelser.
```

### **Step 3: Automatisk Processing**
Systemet detecterer automatisk nye filer:

```
🔍 Ny fil detekteret: test_query.txt
📄 Processer: test_query.txt
🎯 Processing type: complex_legal
⚖️ Processing kompleks juridisk query...
✅ Completed i 15.2s
💾 Output: test_query_complex_legal_20250625_143022.json
```

### **Step 4: Hent Resultater**
**Resultater gemmes i: `AI-agent output\` mappen**

**To formater:**
- **JSON**: Struktureret data til videre processing
- **Markdown**: Læsbar rapport til mennesker

---

## 🔧 **Troubleshooting**

### **Problem: "start_ai_agent.bat not recognized"**
**Løsning:** Brug `.\start_ai_agent.bat` i PowerShell

### **Problem: "Python ikke fundet"**
**Løsning:** 
1. Installer Python fra https://www.python.org/downloads/
2. Husk at tilføje Python til PATH under installation

### **Problem: "ai_agent_terminal.py ikke fundet"**
**Løsning:** Sørg for at du er i roden af JAILA RAG projektet

### **Problem: Fejl under AI-Agent start**
**Mulige løsninger:**
- Check internet forbindelse til Hetzner server
- Verificer OPENAI_API_KEY miljøvariabel er sat
- Genstart computer og prøv igen

---

## 🎉 **Konklusion**

**Din AI-Agent er 100% operationel!** 

Du kan nu:
- ✅ Forbinde til Hetzner serveren automatisk
- ✅ Starte systemet ved dobbeltklik på batch fil
- ✅ Placere spørgsmål i input mappen
- ✅ Få automatisk juridisk analyse i output mappen
- ✅ Arbejde med alle 4 AI-Agent tools (simple_search, multihop_search, enhanced_search, analyze_with_llm)

**🚀 Start dit første spørgsmål nu ved at dobbeltklikke på `start_ai_agent.bat`!** 