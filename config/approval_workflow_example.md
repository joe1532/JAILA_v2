# 🏛️ Juridisk Ekspert - Daglig Godkendelsesworkflow

## 📅 **DAGLIG ROUTINE (5-10 minutter)**

### **Morgen Check (2-3 min)**
```
08:30 - Åbn godkendelsesdashboard
      ├── ✅ Se dagens statistikker
      ├── 🔴 Check KRITISK prioritet (0-2 termer)
      ├── 🟠 Check HØJ prioritet (2-5 termer)
      └── 📊 Vurder dagens workload
```

### **Hurtig Gennemgang (3-5 min)**
```
For hvert term:
├── 📖 Læs kontekst og AI-begrundelse
├── 🤔 Vurder juridisk relevans
├── ⚡ Træf hurtig beslutning:
│   ├── ✅ GODKEND (1 klik)
│   ├── ❌ AFVIS med kort årsag
│   └── ⏸️ UDSKYD til senere review
└── 📝 Tilføj kort note hvis relevant
```

## 🎯 **PRIORITERINGSSYSTEM**

### **🔴 KRITISK (Øjeblikkelig handling)**
- Kernebegreber: "skattepligt", "bopæl", "indkomst"
- Høj confidence (>0.85) + Høj usage (>5)
- Påvirker juridisk nøjagtighed direkte

### **🟠 HØJ (Samme dag)**
- Vigtige juridiske termer
- Medium-høj confidence (0.75-0.85)
- Moderate usage (3-5)

### **🟡 MEDIUM (Indenfor 2-3 dage)**
- Supplerende termer
- Medium confidence (0.65-0.75)
- Lav usage (1-3)

### **🟢 LAV (Ugevis)**
- Perifære termer
- Lav confidence (<0.65)
- Sjælden usage (<1)

## 💡 **GODKENDELSESKRITERIER**

### **✅ GODKEND hvis:**
```
Juridisk Korrekthed:
├── ✅ Termet er juridisk korrekt anvendt
├── ✅ Kategoriseringen er logisk
├── ✅ Ingen konflikt med eksisterende termer
└── ✅ Tilføjer værdi til systemet

AI Kvalitet:
├── ✅ AI-begrundelse er fornuftig
├── ✅ Kontekst understøtter kategorisering
├── ✅ Confidence level er passende
└── ✅ Usage pattern indikerer relevans
```

### **❌ AFVIS hvis:**
```
Juridiske Problemer:
├── ❌ Forkert juridisk forståelse
├── ❌ Misvisende kategorisering
├── ❌ Konflikt med etableret praksis
└── ❌ Irrelevant for dansk skatteret

Kvalitetsproblemer:
├── ❌ For lav confidence (<0.60)
├── ❌ Mangelfuld kontekst
├── ❌ Duplikering af eksisterende termer
└── ❌ Kunstig/konstrueret usage
```

## 📋 **EKSEMPEL WORKFLOW**

### **Scenario: Morgen den 15. januar 2025**

```
🔔 DASHBOARD VISER:
├── 📊 3 KRITISK prioritet
├── 📊 7 HØJ prioritet  
├── 📊 12 MEDIUM prioritet
└── 📊 23 LAV prioritet

⏰ TIDSBUDGET: 8 minutter
🎯 FOKUS: KRITISK + HØJ prioritet
```

### **KRITISK #1: "skattesubjekt"**
```
📋 TERM: "skattesubjekt"
📂 KATEGORI: "skattepligt" 
📖 KONTEKST: "...person der er skattesubjekt i Danmark..."
🤖 AI BEGRUNDELSE: "Skattesubjekt refererer til juridiske og fysiske personer der er underlagt skattepligt"
📊 CONFIDENCE: 0.89
📈 USAGE: 7 gange

🤔 JURIDISK VURDERING:
├── ✅ Korrekt juridisk term
├── ✅ Logisk kategorisering under "skattepligt"
├── ✅ Hyppig anvendelse indikerer relevans
└── ✅ AI-begrundelse er juridisk korrekt

⚡ BESLUTNING: ✅ GODKEND
📝 NOTE: "Standard skatteretligt begreb"
⏱️ TID: 45 sekunder
```

### **KRITISK #2: "hjemstedskommune"**
```
📋 TERM: "hjemstedskommune"
📂 KATEGORI: "bopæl"
📖 KONTEKST: "...skal betale skat til hjemstedskommune..."
🤖 AI BEGRUNDELSE: "Hjemstedskommune relaterer til bopælsbestemmelse og kommunal skattepligt"
📊 CONFIDENCE: 0.87
📈 USAGE: 4 gange

🤔 JURIDISK VURDERING:
├── ❌ PROBLEM: Hjemstedskommune er administrativ enhed, ikke bopælsbegreb
├── ❌ Forkert kategorisering - burde være under "administrativ_enhed"
├── ⚠️ AI-begrundelse er unøjagtig
└── ❌ Kan skabe forvirring om bopælsbegrebet

⚡ BESLUTNING: ❌ AFVIS
📝 ÅRSAG: "Hjemstedskommune er administrativ enhed, ikke bopælsbegreb. Forkert kategorisering."
⏱️ TID: 60 sekunder
```

### **HØJ #1: "erhvervsindkomst"**
```
📋 TERM: "erhvervsindkomst"
📂 KATEGORI: "indkomst"
📖 KONTEKST: "...erhvervsindkomst beskattes som personlig indkomst..."
🤖 AI BEGRUNDELSE: "Erhvervsindkomst er en specifik type indkomst under personlig indkomst"
📊 CONFIDENCE: 0.78
📈 USAGE: 3 gange

🤔 JURIDISK VURDERING:
├── ✅ Korrekt juridisk term
├── ✅ Korrekt kategorisering
├── ✅ Relevant for skatteretten
└── ✅ God AI-begrundelse

⚡ BESLUTNING: ✅ GODKEND
📝 NOTE: "Vigtig indkomstkategori"
⏱️ TID: 30 sekunder
```

### **DAGLIG RESULTAT:**
```
⏱️ TOTAL TID: 6 minutter 45 sekunder
📊 BEHANDLET: 10 termer (3 KRITISK + 7 HØJ)
✅ GODKENDT: 8 termer
❌ AFVIST: 2 termer
📈 SYSTEM FORBEDRING: +8 nye juridiske begreber
🎯 KVALITET BEVARET: Høj juridisk standard
```

## 🔄 **AUTOMATISEREDE PROCESSER**

### **AI Gør Automatisk:**
```
🤖 BAGGRUND PROCESSING:
├── 📊 Confidence scoring
├── 🔍 Kontekst udtraekning
├── 📈 Usage tracking
├── 🧠 AI begrundelser
├── 🔗 Lignende termer søgning
├── 📚 Juridisk kilde søgning
└── 📋 Prioritering og sortering
```

### **Ekspert Fokuserer På:**
```
👤 HUMAN EXPERTISE:
├── ⚖️ Juridisk korrekthed
├── 🎯 Kategorisering logik
├── 🔍 Kvalitetskontrol
├── 📝 Afvisningsårsager
├── 💡 Systemforbedringer
└── 🏛️ Juridisk standarder
```

## 📊 **MÅNEDSSTATISTIKKER**

### **Forventet Volume:**
```
📈 MÅNEDLIGE FORVENTNINGER:
├── 🔴 KRITISK: 10-20 termer (100% behandlingsrate)
├── 🟠 HØJ: 40-60 termer (90% behandlingsrate)
├── 🟡 MEDIUM: 80-120 termer (70% behandlingsrate)
├── 🟢 LAV: 150-200 termer (30% behandlingsrate)
└── ⏱️ DAGLIG TID: 5-10 minutter
```

### **Kvalitetsmål:**
```
🎯 SUCCESS CRITERIA:
├── ✅ >95% juridisk nøjagtighed
├── ⚡ <24h behandlingstid for KRITISK
├── 📊 >80% godkendelsesrate for HØJ prioritet
├── 🔄 <5% reversal rate (ændring af beslutninger)
└── 📈 Kontinuerlig systemforbedring
```

## 🚨 **ESKALERING & SUPPORT**

### **Når i Tvivl:**
```
❓ USIKKERHED HÅNDTERING:
├── 📞 Kontakt senior juridisk rådgiver
├── 📚 Konsultér juridiske kilder
├── ⏸️ Marker som "NEEDS_REVIEW"
├── 📝 Dokumentér tvivlspunkter
└── 🔄 Returner til senere gennemgang
```

### **Systemproblemer:**
```
🔧 TEKNISK SUPPORT:
├── 📧 Rapportér systemfejl
├── 💾 Backup af vigtige beslutninger
├── 📋 Dokumentér problemer
└── 🔄 Fortsæt med manuel proces
```

---

**🎯 DENNE WORKFLOW SIKRER:**
- ⚡ Effektiv daglig operation (5-10 min)
- 🏛️ Høj juridisk kvalitet
- 🤖 Optimal AI-human samarbejde
- 📈 Kontinuerlig systemforbedring
- ⚖️ Bevarelse af juridisk integritet 