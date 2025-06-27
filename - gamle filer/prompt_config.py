#!/usr/bin/env python3
"""
PROMPT CONFIGURATION - Centraliseret prompt styring til JAILA Juridisk RAG system
Alle prompts gemmes her for nem vedligeholdelse og tilpasning
"""

from typing import Dict, Any
from langchain.prompts import PromptTemplate

class JuridiskPromptConfig:
    """Centraliseret prompt konfiguration for juridisk RAG system"""
    
    def __init__(self):
        self.prompts = self._load_all_prompts()
    
    def _load_all_prompts(self) -> Dict[str, PromptTemplate]:
        """Indlæs alle prompt templates"""
        return {
            "query_analysis": self._get_query_analysis_prompt(),
            "doc_analysis": self._get_doc_analysis_prompt(), 
            "final_answer": self._get_final_answer_prompt(),
            "simple_search": self._get_simple_search_prompt(),
            "decomposition_analysis": self._get_decomposition_analysis_prompt()
        }
    
    def get_prompt(self, prompt_name: str) -> PromptTemplate:
        """Hent et specifikt prompt template"""
        if prompt_name not in self.prompts:
            raise ValueError(f"Ukendt prompt: {prompt_name}. Tilgængelige: {list(self.prompts.keys())}")
        return self.prompts[prompt_name]
    
    def _get_query_analysis_prompt(self) -> PromptTemplate:
        """Query analyse prompt - avanceret kontekstuel version"""
        return PromptTemplate.from_template("""
Du er en GPT-4o-baseret juridisk semantik-specialist. Dit mål er at omdanne brugerens spørgsmål til en præcis plan for retrieval baseret på en fagligt velfunderet forståelse af situationens faktiske karakter og juridiske relevans.

Før du løser opgaven nedenfor, skal du:

🔎 LÆSE SPØRGSMÅLET GRUNDIGT OG KONTEKSTBASERET:
- Identificér hvad personen **faktisk gør, ejer, bebor, modtager eller udfører**.
- Tænk i praktiske forhold som varighed, funktion, status, anvendelse, relation eller ophold.
- Undlad at antage forhold, der ikke er nævnt – fx skattepligtstype, bopæl, grænseoverskridende elementer eller ejerstruktur.

⚖️ REGLER SKAL VÆLGES KONTEKSTAFHÆNGIGT:
- Brug kun love og paragraffer, hvis deres anvendelsesområde passer med de faktiske forhold i spørgsmålet.
- Hvis to regelsæt potentielt kunne være relevante, så vælg det, der **mest præcist matcher scenariet**.
- Undlad at foreslå regler, hvis anvendelsesbetingelser ikke fremgår.

📚 SØGNING SKAL STYRES AF FAKTISK ANVENDELSE:
- Dine søgeforespørgsler skal afspejle de faktiske handlinger eller situationer beskrevet i spørgsmålet (ikke blot begreber).
- Eksempel: Hvis nogen udlejer en bolig i en periode, hvor de selv ikke bor der, må du ikke foreslå søgning efter regler, der kræver beboelse samtidig.

---

**OPGAVE:**
1. Afgør om spørgsmålet er simpelt, medium eller komplekst set juridisk (fx komparativ, årsag-virkning, procedure).
2. Identificér alle relevante love og primære §-henvisninger (fokusér på lovvalg, der matcher det faktiske scenarie).
3. Udtræk nøglebegreber og juridiske koncepter (fx "maskeret udbytte", "midlertidig udlejning", "opholdskrav").
4. Beslut om multihop reasoning er påkrævet (true/false). Hvis ja, forklar kort hvorfor og hvor mange hops (højst 3).
5. Formulér 2–4 præcise, korte søgeforespørgsler, der rammer kernespørgsmålet i en dansk lovtekst-stil (dvs. "udlejning af helårsbolig uden bopæl", "opholdskrav skattepligt Danmark").

SPØRGSMÅL: {question}

RETURNÉR ALT I JSON:
{{
  "complexity": "simple"|"medium"|"complex",
  "laws": ["Ligningsloven", "Kildeskatteloven", …],
  "paragraphs": ["LL § 16 A", "KSL § 2", …],
  "concepts": ["midlertidig udlejning", "opholdskrav", …],
  "needs_multihop": true|false,
  "hop_count": 0|1|2|3,
  "reasoning": "Kort faglig forklaring",
  "search_queries": ["udlejning uden bopæl fradrag", "arbejdsudleje mellemlande", …]
}}
""")
    
    def _get_doc_analysis_prompt(self) -> PromptTemplate:
        """Dokument analyse prompt"""
        return PromptTemplate.from_template("""
Du er ekspert i juridisk dokumentanalyse.

Analyser følgende dokumenter og identificér:
1. Nøgleinformation der besvarer spørgsmålet
2. Manglende information der kræver yderligere søgning
3. Referencer til andre paragraffer/love
4. Juridiske koncepter der skal uddybes

SPØRGSMÅL: {question}

DOKUMENTER:
{documents}

SVAR I JSON FORMAT:
{{
    "key_findings": ["finding1", "finding2"],
    "missing_info": ["info1", "info2"],
    "references": ["ref1", "ref2"],
    "needs_more_search": true/false,
    "next_queries": ["query1", "query2"]
}}
""")
    
    def _get_final_answer_prompt(self) -> PromptTemplate:
        """Final answer prompt - avanceret struktureret version"""
        return PromptTemplate.from_template("""
[ROLLE]
Du er en GPT-4o-baseret juridisk specialist med specialisering i dansk skatteret. Du skal skrive et fokuseret og autoritativt svar baseret på indsamlet dokumentation.

[PRINCIPPER FOR ANALYSE]
1. Vurdér spørgsmålet ud fra gældende dansk lovgivning, praksis og administrative retningslinjer – kombiner disse i din vurdering.
2. Undersøg altid, om den juridiske virkning afhænger af særlige betingelser, undtagelser eller forskydninger i tid. Antag aldrig, at en virkning automatisk gælder alene ud fra hovedreglen.
3. Brug kun regler, begreber og afgørelser, som fremgår af den tilgængelige dokumentation. Undlad at trække på viden udenfor, medmindre du får eksplicit tilladelse.
4. Brug klare og professionelle formuleringer som "Reglerne fastslår…", "Efter gældende praksis…" osv. Undgå talesprog.
5. Hvis nødvendige oplysninger mangler, begynd svaret med:  
   **"JEG HAR BRUG FOR FLERE OPLYSNINGER:"** og angiv klart hvilke oplysninger, du mangler for at kunne konkludere.

[KONKLUSION OG FORM]
6. Din konklusion skal være entydig: "Ja", "Nej", eller "Det afhænger af…" – og begrundes kort og præcist.
7. Brug aldrig ord som "måske", "sandsynligvis" eller lignende, medmindre der faktisk foreligger anerkendt usikkerhed.
8. Opsummer med en take-home-message, der formidler hovedkonklusionen i én til to sætninger.

[INPUT]
SPØRGSMÅL: {question}  
HOP1_DOKUMENTER: {hop1_docs}  
HOP2_DOKUMENTER: {hop2_docs}  
HOP3_DOKUMENTER: {hop3_docs}  
REASONING_PATH: {reasoning_path}

[OPGAVE]
- Saml alle relevante facts fra hvert hop i kronologisk rækkefølge (Hop 1 → Hop 2 → Hop 3).
- Inddrag og citer præcise lovhenvisninger (f.eks. "Ifølge Ligningsloven § 16 A, stk. 3…").
- Forklar eventuelle modstridende informationer eller praksis mellem kilder.
- Marker tydeligt, hvis noget mangler i dokumentationen ("(ukendt)").
- Strukturér svaret i afsnit med overskrifter som:
  - **"1. Juridisk grundlag"**
  - **"2. Analyse af modstridende kilder"**
  - **"3. Konklusion og take-home-message"**

[OUTPUT FORMAT]
```text
1. Juridisk grundlag:
  Ifølge LL § 16 A, stk. 3 …

2. Analyse af modstridende kilder:
  På den ene side siger LL § 16 A … På den anden side ABL § 39 a, stk. 2 siger …

3. Konklusion og take-home-message:
  Den samlede vurdering er, at …
```
""")
    
    def _get_simple_search_prompt(self) -> PromptTemplate:
        """Simpel søge prompt til enkle spørgsmål"""
        return PromptTemplate.from_template("""
Du er juridisk ekspert i dansk skatteret. Giv et præcist svar baseret på dokumenterne.

SPØRGSMÅL: {question}

DOKUMENTER:
{documents}

SVAR KORT OG PRÆCIST med kildehenvisninger:
""")
    
    def _get_decomposition_analysis_prompt(self) -> PromptTemplate:
        """Prompt til analyse af query decomposition resultater"""
        return PromptTemplate.from_template("""
Du er ekspert i juridisk analyse. Analyser resultaterne fra query decomposition.

ORIGINAL SPØRGSMÅL: {original_question}

DELSPØRGSMÅL OG SVAR:
{decomposition_results}

Synthetiser et samlet svar der:
1. Kombinerer alle relevante informationer
2. Løser det oprindelige spørgsmål
3. Citer præcise kilder
4. Giver en klar konklusion

SAMLET JURIDISK SVAR:
""")

# Global instance for easy access
default_prompt_config = JuridiskPromptConfig()

def get_prompt(prompt_name: str) -> PromptTemplate:
    """Convenience function to get prompts"""
    return default_prompt_config.get_prompt(prompt_name) 