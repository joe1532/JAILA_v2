# Sådan replikerer du Cursor’s "intelligens" med egne LLM API-kald

Denne guide forklarer trin for trin, hvordan du selv kan bygge et system, der matcher den oplevelse Cursor giver – hvor LLM'en føles "klogere" og mere kontekstforståelig end ved direkte API-kald.

---

## 🧩 1. Forstå hvorfor Cursor virker så godt

Cursor føles intelligent, fordi den gør følgende bag kulissen:

- Samler kontekst fra hele projektet (filstruktur, afhængigheder)
- Forbereder en god systemprompt
- Finder relaterede funktioner automatisk (retrieval)
- Sender det hele i et optimeret kald
- Giver modellen værktøjer til at handle

---

## 🛠 2. Din målarkitektur

Du skal selv implementere:

| Komponent           | Formål |
|---------------------|--------|
| Projekt-parser      | Finder relevante filer og kode |
| Prompt-builder      | Bygger system- og bruger-prompt |
| Retrieval-mekanisme | Udvælger de relevante chunks |
| API-kald            | Sender input til LLM |
| Evaluering/handling | Viser, gemmer eller anvender output |

---

## 🧶 3. Trin-for-trin implementering

### ✅ Trin 1: Byg kontekstparser

```python
from pathlib import Path

def get_project_context(root_dir: str) -> dict:
    context = {}
    for file in Path(root_dir).rglob("*.py"):
        with open(file, encoding="utf-8") as f:
            context[str(file)] = f.read()
    return context
```

### ✅ Trin 2: Ekstrahér relateret kode

```python
def extract_related_code(context: dict, focus_term: str, max_files=5) -> list:
    related = []
    for path, code in context.items():
        if focus_term in code:
            related.append(code)
        if len(related) >= max_files:
            break
    return related
```

### ✅ Trin 3: Byg systemprompt

```python
def build_prompt(related_chunks: list, user_query: str) -> str:
    base = "Du er en erfaren Python-udvikler. Hjælp med at besvare følgende:

"
    context = "\n\n".join(related_chunks)
    return f"{base}Kontekst:\n{context}\n\nSpørgsmål: {user_query}"
```

### ✅ Trin 4: Kald OpenAI API

```python
import openai
openai.api_key = "DIN_API_NØGLE"

def call_llm(prompt: str):
    response = openai.ChatCompletion.create(
        model="gpt-4",
        messages=[{"role": "system", "content": "Du er en hjælpsom kodeassistent."},
                  {"role": "user", "content": prompt}],
        temperature=0.3
    )
    return response["choices"][0]["message"]["content"]
```

### ✅ Trin 5: Vis eller anvend output

```python
def apply_output(output: str):
    print("Modelens svar:")
    print("-" * 40)
    print(output)
```

---

## 🧪 Eksempel: Samlet script

```python
project = get_project_context("min_kodebase/")
relevant = extract_related_code(project, "get_user_data")
prompt = build_prompt(relevant, "Hvordan kan denne funktion gøres asynkron?")
output = call_llm(prompt)
apply_output(output)
```

---

## 📦 Avancerede muligheder

- Brug [tiktoken](https://github.com/openai/tiktoken) til token-optimering
- Udskift `extract_related_code` med semantisk search (BM25, Weaviate, etc.)
- Cache API-svar med hash på prompt
- Integrér med værktøjer som Git eller linjenavigation

---

## ✅ Resultat

Ved at følge denne tilgang:
- får din LLM adgang til kontekst som Cursor
- styrer du hvad den ser og hvorfor
- opnår du *Cursor-lignende kvalitet*, men i din egen agent eller app
