import json
from pathlib import Path

def prepend_metadata_chunk(input_file_path: Path, output_file_path: Path):
    """
    Kopierer specifikke metadata fra den første linje i en .jsonl fil for at skabe en
    ny metadata-chunk, der indsættes øverst. Håndterer omdøbning af nøgler.
    Alle originale data bevares uændret.
    
    OPDATERET FOR HYBRID DATABASE ARKITEKTUR:
    Inkluderer alle nødvendige temporal felter til tre-tier database systemet.
    """
    # --- OPDATERET LISTE FOR NØGLER (HYBRID DATABASE KOMPATIBEL) ---
    # 1. Definer nøgler, der skal kopieres direkte
    keys_to_copy = {
        # Eksisterende temporal felter
        "law_version",
        "effective_from", 
        "effective_to",
        "document_type",
        "title",  # ← KRITISK: Lovbekendtgørelsens navn (fx "Aktieavancebeskatningsloven")
        
        # Hybrid database felter (fra chunker output analyse)
        "document_class",
        "version_priority",
        "is_current_version",
        "supersedes_versions"
    }
    
    # 2. Definer hvilken nøgle der skal omdøbes
    key_to_rename_from = "version_group"
    new_key_name = "name"

    try:
        with open(input_file_path, 'r', encoding='utf-8') as infile:
            original_lines = infile.readlines()

        if not original_lines:
            print(f"INFO: Input-filen '{input_file_path.name}' er tom. Springes over.")
            return

        first_line = original_lines[0]
        try:
            first_chunk_data = json.loads(first_line)
        except json.JSONDecodeError:
            print(f"ADVARSEL: Kunne ikke læse JSON fra første linje i '{input_file_path.name}'. Filen kopieres uændret.")
            with open(output_file_path, 'w', encoding='utf-8') as outfile:
                outfile.writelines(original_lines)
            return

        # Byg den nye metadata-chunk med omdøbningslogik
        metadata_chunk = {}
        
        # Kopier eller omdøb nøgler
        for key, value in first_chunk_data.items():
            # Hvis nøglen er den, vi vil omdøbe, gem den med det nye navn
            if key == key_to_rename_from:
                metadata_chunk[new_key_name] = value
            # Ellers, hvis nøglen er på listen over dem, vi vil kopiere, kopier den
            elif key in keys_to_copy:
                metadata_chunk[key] = value

        # Tilføj eventuelle manglende felter med standardværdier (kun hvis de ikke allerede findes)
        if "document_class" not in metadata_chunk:
            # Afled document_class fra version_group/name hvis muligt
            name = metadata_chunk.get("name", "")
            if name:
                # Konverter til pascal case (fx "ligningsloven" -> "LigningslovenDocument")
                document_class = name.replace("_", "").title() + "Document"
                metadata_chunk["document_class"] = document_class
        
        if "version_priority" not in metadata_chunk:
            # Prøv at afled fra effective_from (fx "2025-04-11" -> 20250411)
            effective_from = metadata_chunk.get("effective_from", "")
            if effective_from:
                try:
                    # Fjern bindestreger og konverter til integer
                    priority = int(effective_from.replace("-", ""))
                    metadata_chunk["version_priority"] = priority
                except (ValueError, AttributeError):
                    metadata_chunk["version_priority"] = 20250101  # Default fallback
        
        if "is_current_version" not in metadata_chunk:
            metadata_chunk["is_current_version"] = True  # Default til True for nye uploads
        
        if "supersedes_versions" not in metadata_chunk:
            metadata_chunk["supersedes_versions"] = []  # Tomt array som default

        # Skriv den nye chunk og derefter alt det originale indhold
        with open(output_file_path, 'w', encoding='utf-8') as outfile:
            outfile.write(json.dumps(metadata_chunk, ensure_ascii=False) + '\n')
            outfile.writelines(original_lines)

        print(f"✅ Behandlet '{input_file_path.name}' med hybrid database felter")

    except Exception as e:
        print(f"FEJL: En uventet fejl opstod under behandling af filen '{input_file_path.name}': {e}")


def process_all_files_in_directory(input_dir_name: str, output_dir_name: str):
    """
    Finder og behandler alle .jsonl-filer i en input-mappe.
    OPDATERET FOR HYBRID DATABASE ARKITEKTUR.
    """
    input_dir = Path(input_dir_name)
    output_dir = Path(output_dir_name)

    if not input_dir.is_dir():
        print(f"FEJL: Input-mappen '{input_dir_name}' blev ikke fundet. Opret den og læg dine filer derind.")
        input_dir.mkdir(exist_ok=True)
        return

    output_dir.mkdir(exist_ok=True)
    print(f"📁 Output vil blive gemt i mappen: '{output_dir_name}'")
    print("🔧 OPDATERET FOR HYBRID DATABASE ARKITEKTUR")
    print("   Tilføjer nødvendige temporal felter:")
    print("   - document_class (automatisk afledt)")
    print("   - version_priority (fra effective_from)")
    print("   - is_current_version (default: True)")
    print("   - supersedes_versions (default: [])")
    print("-" * 50)

    jsonl_files = list(input_dir.glob('*.jsonl'))
    if not jsonl_files:
        print(f"INFO: Fandt ingen .jsonl-filer i mappen '{input_dir_name}'.")
        return

    print(f"📊 Fandt {len(jsonl_files)} .jsonl-fil(er) til behandling.")
    for input_file in jsonl_files:
        output_file = output_dir / input_file.name
        print(f"  🔄 Behandler '{input_file.name}'...")
        prepend_metadata_chunk(input_file, output_file)

    print(f"\n🎉 Alle filer er blevet behandlet med hybrid database support!")
    print("💡 Filerne er nu kompatible med tre-tier arkitekturen:")
    print("   ⚡ Current Tier (performance-first)")
    print("   📊 Complete Tier (temporal-first)")  
    print("   🔗 Graph Tier (relationship-first)")


# --- SÅDAN BRUGER DU SCRIPTET ---
if __name__ == "__main__":
    INPUT_DIRECTORY = "output"
    OUTPUT_DIRECTORY = "output temporal"

    process_all_files_in_directory(INPUT_DIRECTORY, OUTPUT_DIRECTORY)