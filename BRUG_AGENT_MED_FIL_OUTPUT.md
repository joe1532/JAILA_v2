# Sådan Bruger Du JAILA AI-Agent med Automatisk Fil Output

## Oversigt
JAILA AI-Agent kan nu automatisk skrive sin analyse tilbage til den samme `.md` fil som den læser fra. Dette gør det super nemt at have både spørgsmål og svar i samme dokument!

## Trin-for-Trin Guide

### 1. Opret en .md fil med din juridiske sag

Eksempel: `min_sag.md`
```markdown
# Juridisk Sag: [Titel]

## Faktiske Forhold
[Beskriv de faktiske forhold...]

## Juridisk Spørgsmål  
[Stil dit juridiske spørgsmål...]

## Relevante Lovbestemmelser (valgfrit)
- [Relevante paragraffer...]
```

### 2. Kør Agent analysen

```python
from core.ai_agent.agents.agent_controller import AgentController

# Initialiser Agent
agent = AgentController()

# Analyser sagen - skriver automatisk tilbage til samme fil
result = agent.analyze_case("min_sag.md")

# Tjek resultatet
if result.success:
    print("✅ Analyse gennemført og skrevet til fil!")
else:
    print("❌ Analyse fejlede")
```

### 3. Åbn filen og se resultatet

Din `.md` fil vil nu indeholde:
- **Original indhold** (uændret)
- **Ny analyse sektion** med:
  - 📊 Analyse oversigt
  - ⚖️ Juridisk konklusion  
  - 📋 Anvendte juridiske regler
  - 🔍 Subsumptionsanalyse
  - 💡 Anbefalinger
  - 🔧 Tekniske detaljer (foldbar)

## Praktisk Eksempel

### Før analyse:
```markdown
# Juridisk Sag: Tims Skattepligt

## Faktiske Forhold
Tim flytter til Østrig men beholder dansk bolig.

## Juridisk Spørgsmål
Ophører hans skattepligt til Danmark?
```

### Efter analyse:
```markdown  
# Juridisk Sag: Tims Skattepligt

## Faktiske Forhold
Tim flytter til Østrig men beholder dansk bolig.

## Juridisk Spørgsmål
Ophører hans skattepligt til Danmark?

## JAILA AI-Agent Analyse
**Analyseret:** 2025-06-21 14:12:14
**Status:** ✅ Succes
**Konfidenscore:** 84.0%

### ⚖️ Juridisk Konklusion
**Hovedkonklusion:** NEJ - Tims skattepligt ophører IKKE automatisk...

### 💡 Anbefalinger
1. **[HØJ]** Overvej at sælge den danske bolig
2. **[MEDIUM]** Dokumenter permanent bosætning i Østrig

[...resten af analysen...]
```

## Fordele

✅ **Alt i én fil** - Spørgsmål og svar samme sted  
✅ **Automatisk** - Ingen manuel kopiering  
✅ **Opdateres** - Erstatter gamle analyser  
✅ **Læsbar** - Pæn markdown formatering  
✅ **Detaljeret** - Fuld juridisk analyse  

## Demo og Test

Prøv det selv:
```bash
# Kør demo
python demo_file_output.py

# Eller test funktionaliteten
python quick_test_file_output.py
```

## Tips

💡 **Tip 1**: Brug beskrivende titler på dine sager  
💡 **Tip 2**: Inkluder alle relevante fakta i "Faktiske Forhold"  
💡 **Tip 3**: Stil konkrete juridiske spørgsmål  
💡 **Tip 4**: Analysen erstatter sig selv ved gentagne kørsler  

---
*JAILA AI-Agent System - Januar 2025* 