# RAG SYSTEM IMPROVEMENT ANALYSIS
**Baseret på test: "Forskel mellem aktieindkomst og kapitalindkomst"**

---

## ❌ **IDENTIFICEREDE PROBLEMER**

### **1. Query Analyzer Fejl (KRITISK)**
```
⚠️ Query analysis failed: 'QueryAnalyzer' object has no attribute 'analyze_query'
```

**Problem:** Query analyzer interface er ikke korrekt implementeret
**Impact:** Fallback til simpel regelbaseret analyse
**Fix:** Implementer korrekt `analyze_query` metode i QueryAnalyzer

### **2. Suboptimal Document Retrieval**

**Hvad systemet fandt:**
- Ligningsloven § 16 A (udbytte) - **Ikke relevant**
- Aktieavancebeskatningsloven § 9 (gevinst) - **Delvist relevant**
- Statsskatteloven § 4 (generel) - **For bred**
- Kildeskatteloven § 24 A (ægtefæller) - **Ikke relevant**

**Hvad systemet BURDE finde:**
- **Personskatteloven § 4** - Definition af kapitalindkomst
- **Personskatteloven § 3** - Definition af aktieindkomst  
- **Ligningsloven** - Specifikke klassificeringsregler
- **Sammenlignende tekster** mellem de to indkomsttyper

### **3. LLM Answer Generation for Generisk**

**Problem:** Genereret svar undgår at give konkrete juridiske forskelle
**Impact:** Bruger får ikke præcis information
**Solution:** Forbedre prompt til at give specifikke juridiske forskelle

---

## 🎯 **FORBEDRINGSSTRATEGI**

### **Phase 1: Fix Query Analyzer (KRITISK)**

**Problem:** `'QueryAnalyzer' object has no attribute 'analyze_query'`

**Investigation needed:**
1. Check `core/analysis/query_analyzer.py` implementation
2. Verify method names and signatures
3. Ensure proper interface contract

### **Phase 2: Improve Search Strategy**

**Problem:** Semantic search finder ikke optimale juridiske definitioner

**Solutions:**
1. **Enhanced legal term detection** - Bedre genkendelse af "aktieindkomst" vs "kapitalindkomst"
2. **Definition-focused search** - Prioritere paragraffer med definitioner
3. **Cross-reference search** - Finde sammenlignende tekster

### **Phase 3: Better Document Ranking**

**Current ranking misser:**
- Relevance scoring for definitional content
- Legal concept importance weighting  
- Comparative content detection

**Improvements:**
1. **Definition bonus** - Højere score for definerende paragraffer
2. **Concept matching** - Bedre matching af specifikke juridiske termer
3. **Comparative content detection** - Finde tekster der sammenligner koncepter

### **Phase 4: Enhanced LLM Integration**

**Current LLM answer er for generisk:**
```
"For et præcist juridisk svar anbefales det at gennemgå de ovenstående dokumenter"
```

**Should provide specific differences:**
```
**Aktieindkomst:** Udbytte og visse gevinster fra aktier (Personskatteloven § 4a)
**Kapitalindkomst:** Renter, gevinster på obligationer, visse aktiegevinster (Personskatteloven § 4)
**Forskel:** Aktieindkomst beskattes som kapitalindkomst, men med særlige regler for...
```

---

## 🚀 **IMPLEMENTERINGSPLAN**

### **Øjeblikkelig Fix (30 min):**
1. **Debug query analyzer** - Identificer og fix `analyze_query` fejl
2. **Test på samme query** - Verificer at fejlen er løst

### **Kort sigt (2-3 timer):**
1. **Improve search weighting** - Bedre scoring for definitioner
2. **Enhanced legal term detection** - Specifik genkendelse af indkomsttyper
3. **Better LLM prompts** - Mere specifikke juridiske svar

### **Lang sigt (1-2 dage):**
1. **Implement definition search** - Dedikeret søgning efter juridiske definitioner
2. **Comparative content detection** - Find sammenlignende juridiske tekster
3. **Legal concept taxonomy** - Struktureret juridisk begrebshierarki

---

## 📊 **SUCCESS CRITERIA**

### **For query: "Forskel mellem aktieindkomst og kapitalindkomst"**

**Skal finde:**
- Personskatteloven § 4 (kapitalindkomst definition)
- Personskatteloven § 4a (aktieindkomst definition)  
- Sammenlignende tekster mellem begge

**Skal generere:**
- Konkrete definitioner af begge termer
- Specifikke forskelle i beskatning
- Relevante paragrafreferencer
- Praktiske eksempler

**Performance targets:**
- **Document Relevance:** >90% juridisk relevans
- **Answer Specificity:** Konkrete juridiske forskelle
- **Response Time:** <2 sekunder
- **Confidence:** >85% for definitionsspørgsmål

---

**🎯 KONKLUSION: Systemet virker, men har betydelige optimeringsbehov for juridiske definitionsspørgsmål!** 