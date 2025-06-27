# Automatisk Generering af Version Filtering Felter i LBK Chunker

## Oversigt

LBK Chunker (`gamle filer/Chunker/chunkerlbkg.py`) er nu opdateret med automatisk generering af version filtering felter, som gør det muligt at håndtere flere versioner af lovbekendtgørelser i Weaviate databasen.

## Nye Funktioner

### `generate_version_fields()`

Denne funktion genererer automatisk version filtering felter baseret på:
- **law_number**: Lovnummer (fx "LBK nr. 172 af 11. april 2025")
- **title**: Lovens titel
- **date**: Lovens dato
- **source_filename**: Kildefilens navn

### Automatisk Genererede Felter

Følgende felter tilføjes automatisk til alle chunks:

```json
{
  "document_class": "LigningslovenDocument",
  "version_priority": 20250411,
  "supersedes_versions": [],
  "is_current_version": true,
  "version_group": "ligningsloven",
  "effective_from": "2025-04-11",
  "effective_to": ""
}
```

## Understøttede Dokumenttyper

Funktionen genkender automatisk følgende lovtyper:

| Lovnavn | Document Class | Version Group |
|---------|---------------|---------------|
| Ligningsloven | `LigningslovenDocument` | `ligningsloven` |
| Kildeskatteloven | `KildeskattelovenDocument` | `kildeskatteloven` |
| Aktieavancebeskatningsloven | `AktieavancebeskatningslovenDocument` | `aktieavancebeskatningsloven` |
| Skatteforvaltningsloven | `SkatteforvaltningslovenDocument` | `skatteforvaltningsloven` |
| Statsskatteloven | `StatsskattelovenDocument` | `statsskatteloven` |
| Andre LBK dokumenter | `LegalBekendtgørelseDocument` | `lbk_general` |

## Automatisk Dato Parsing

Funktionen håndterer danske datoformater automatisk:
- **"11. april 2025"** → `2025-04-11`
- **"29. januar 2016"** → `2016-01-29`
- **"10. april 1922"** → `1922-04-10`

## Version Priority Beregning

`version_priority` beregnes som YYYYMMDD (integer):
- **2025-04-11** → `20250411`
- **2016-01-29** → `20160129`
- **1922-04-10** → `19220410`

Dette gør det muligt at sortere versioner kronologisk.

## Integration

Funktionen er automatisk integreret i:
- `build_metadata()` - Tilføjer version felter til alle chunks
- `process_chunk()` - Håndterer chunks med version information
- `process_file()` - Behandler hele filer med version tracking

## Eksempel på Brug

Når chunker behandler en fil som `Ligningsloven (11. april 2025 nr. 172).docx`, genereres automatisk:

```json
{
  "chunk_id": "uuid-here",
  "text": "§ 1. Skattepligten påhviler...",
  "law_number": "LBK nr. 172 af 11. april 2025",
  "title": "Ligningsloven",
  "date": "11. april 2025",
  "document_class": "LigningslovenDocument",
  "version_priority": 20250411,
  "supersedes_versions": [],
  "is_current_version": true,
  "version_group": "ligningsloven",
  "effective_from": "2025-04-11",
  "effective_to": ""
}
```

## Fordele

1. **Automatisk**: Ingen manuel konfiguration nødvendig
2. **Konsistent**: Samme format på tværs af alle dokumenter
3. **Temporal Søgning**: Muliggør søgning baseret på gyldighedsdato
4. **Version Management**: Håndterer flere versioner af samme lov
5. **Skalerbar**: Nem at udvide med nye lovtyper

## Fremtidige Udvidelser

Funktionen kan nemt udvides til at håndtere:
- SKM dokumenter
- Cirkulærer
- Juridiske vejledninger
- Andre dokumenttyper

## Kompatibilitet

Funktionen er bagudkompatibel og påvirker ikke eksisterende chunks eller funktionalitet. 