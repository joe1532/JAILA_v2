# JAILA AI-Agent File Output Feature

## Oversigt

JAILA AI-Agent systemet kan nu automatisk skrive sin analyse tilbage til den samme `.md` fil som den læser input fra. Dette gør det meget nemt at have både spørgsmålet og svaret i samme dokument.

## Funktionalitet

### Automatisk Fil Output
- Agent læser en `.md` fil med en juridisk sag
- Udfører komplet 5-fase analyse
- Skriver automatisk analyseresultatet tilbage til samme fil
- Ingen manuel kopiering eller separate output filer nødvendig

### Intelligent Opdatering
- **Første gang**: Tilføjer analyse sektion til slutningen af filen
- **Efterfølgende kørsler**: Erstatter eksisterende analyse (ingen duplikering)
- **Fejl-sikret**: Prøver stadig at skrive selv hvis analyse fejler

## Brug

### Grundlæggende Brug
```python
from core.ai_agent.agents.agent_controller import AgentController

# Initialiser Agent
agent = AgentController()

# Analyser case - skriver automatisk tilbage til filen
result = agent.analyze_case("min_juridiske_sag.md")

# Tjek om analysen blev skrevet til filen
if result.success:
    print("✅ Analyse skrevet til fil!")
```

### Eksempel .md Fil Format

**Før analyse:**
```markdown
# Juridisk Sag: Tims Skattepligt

## Faktiske Forhold
Tim er fuldt skattepligtig til Danmark...

## Juridisk Spørgsmål
Ophører Tims fulde skattepligt til Danmark?
```

**Efter analyse:**
```markdown
# Juridisk Sag: Tims Skattepligt

## Faktiske Forhold
Tim er fuldt skattepligtig til Danmark...

## Juridisk Spørgsmål
Ophører Tims fulde skattepligt til Danmark?

## JAILA AI-Agent Analyse
**Analyseret:** 2025-01-31 14:30:00
**Case ID:** case_1750507686_1234
**Status:** ✅ Succes
**Behandlingstid:** 45.2 sekunder
**Faser gennemført:** 5/5

### 📊 Analyse Oversigt
- **Ekstraherede fakta:** 22
- **Genkendte entiteter:** 8
- **Juridiske problemstillinger:** 1
- **Forskningsområder:** 3

### ⚖️ Juridisk Konklusion
**Hovedkonklusion:** Tims fulde skattepligt til Danmark ophører IKKE automatisk...
**Konfidenscore:** 84.0%

### 📋 Anvendte Juridiske Regler
1. **Kildeskatteloven § 1, stk. 1, nr. 1:** Fuld skattepligt for personer med bopæl i Danmark
2. **Ligningsloven § 33A:** Udlandslempelse for personer bosat i udlandet

### 🔍 Subsumptionsanalyse
**Analyse 1:**
- **Regel:** KSL § 1, stk. 1, nr. 1 - Bopælskriteriet
- **Relevante fakta:** Tim beholder dansk bolig, regelmæssige besøg
- **Konklusion:** Bopælskriteriet er opfyldt - skattepligt fortsætter

### 💡 Anbefalinger
1. **[HØJ]** Overvej at sælge den danske bolig hvis skattepligtsophør ønskes
2. **[MEDIUM]** Dokumenter permanent bosætning i Østrig

<details>
<summary>🔧 Tekniske Detaljer (klik for at udvide)</summary>

#### Ekstraherede Fakta
1. Tim er fuldt skattepligtig til Danmark (confidence: 0.95)
2. Tim bor i sin lejlighed i 2024 (confidence: 0.90)
...

</details>

---
*Analyse genereret af JAILA AI-Agent System*
```

## Analyse Sektion Format

### Hovedsektioner
1. **📊 Analyse Oversigt** - Statistik og oversigt
2. **⚖️ Juridisk Konklusion** - Hovedkonklusion og konfidenscore
3. **📋 Anvendte Juridiske Regler** - Relevante lovbestemmelser
4. **🔍 Subsumptionsanalyse** - Faktum-til-regel matching
5. **💡 Anbefalinger** - Konkrete handlingsanbefalinger
6. **🔧 Tekniske Detaljer** - Detaljeret teknisk information (foldbar)

### Automatisk Opdatering
- Regex pattern: `## JAILA AI-Agent Analyse.*?(?=\n## [^J]|\n# [^J]|$)`
- Erstatter eksisterende analyse hvis fundet
- Tilføjer ny analyse hvis ikke fundet
- Bevarer original fil struktur

## Demo og Test

### Kør Demo
```bash
python demo_file_output.py
```

### Test Funktionalitet
```bash
python test_agent_file_output.py
```

## Tekniske Detaljer

### Implementering
- **Metode**: `AgentController._write_analysis_to_file()`
- **Format generator**: `AgentController._generate_analysis_report()`
- **Aktivering**: Automatisk efter hver `analyze_case()` kald
- **Encoding**: UTF-8
- **Fejlhåndtering**: Robust med fallback

### Fil Kompatibilitet
- **Understøttede formater**: `.md` filer
- **Encoding**: UTF-8
- **Backup**: Ingen automatisk backup (original overskrevet)
- **Fejl-sikring**: Prøver at skrive selv ved analyse-fejl

## Fordele

### Workflow Forbedringer
- ✅ **Alt i én fil**: Spørgsmål og svar samme sted
- ✅ **Automatisk**: Ingen manuel kopiering
- ✅ **Versionering**: Erstatter gamle analyser
- ✅ **Læsbar**: Pæn markdown formatering
- ✅ **Detaljeret**: Fuld teknisk information tilgængelig

### Brugervenlighed
- ✅ **Simpel**: Bare kald `analyze_case()`
- ✅ **Konsistent**: Samme format hver gang
- ✅ **Foldbar**: Tekniske detaljer kan skjules
- ✅ **Navigerbar**: Klar sektion struktur

## Begrænsninger

- Kun `.md` filer understøttet
- Overskriver original fil (ingen backup)
- Kræver skrivetilladelser til fil
- Regex pattern kan fejle ved usædvanlige markdown strukturer

## Fremtidige Forbedringer

- [ ] Backup funktionalitet
- [ ] Understøttelse af andre fil formater
- [ ] Konfigurerbar output format
- [ ] Separat output fil option
- [ ] Version historik i samme fil

---
*Feature implementeret Januar 2025* 