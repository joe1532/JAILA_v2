#!/bin/bash
# MCP Chunker - One-Click Run Script
# Shell script til at køre MCP chunker med ét klik

# Gå til mappen hvor dette script ligger
cd "$(dirname "$0")"

echo "🚀 Starter MCP Chunker..."
echo "📍 Working directory: $(pwd)"
echo "📂 Input directory: input chunker"
echo "📂 Output directory: output"
echo ""

# Indlæs OpenAI API key
echo "🔑 Indlæser OpenAI API key..."
source ~/.zshrc
OPENAI_API_KEY=$(grep 'OPENAI_API_KEY=' ~/.zshrc | cut -d'=' -f2- | tr -d '"')

if [ -z "$OPENAI_API_KEY" ]; then
    echo "❌ FEJL: OpenAI API key ikke fundet i ~/.zshrc"
    echo "Tilføj følgende linje til ~/.zshrc:"
    echo "export OPENAI_API_KEY=\"din_api_key_her\""
    exit 1
fi

echo "✅ OpenAI API key indlæst (${OPENAI_API_KEY:0:20}...)"
echo ""

# Tjek om input directory eksisterer
if [ ! -d "input chunker" ]; then
    echo "❌ FEJL: Input directory 'input chunker' ikke fundet"
    echo "Opret mappen og læg .md filer i den"
    exit 1
fi

# Tjek om der er markdown filer
md_files=$(find "input chunker" -name "*.md" | wc -l)
if [ $md_files -eq 0 ]; then
    echo "❌ FEJL: Ingen .md filer fundet i 'input chunker'"
    echo "Læg markdown filer i 'input chunker' mappen"
    exit 1
fi

echo "📄 Fundet $md_files markdown fil(er) i input chunker"
echo ""

# Tjek om Python dependencies er installeret
echo "🔍 Tjekker Python dependencies..."
python3 -c "import openai, yaml, jsonschema, markdown; print('✅ Alle dependencies er installeret')" 2>/dev/null || {
    echo "❌ FEJL: Manglende Python dependencies"
    echo "Installer med: pip install -r requirements.txt"
    exit 1
}

# Opret output directory hvis det ikke eksisterer
mkdir -p output

# Kør MCP chunker
echo "🤖 Kører MCP chunker med OpenAI GPT-4..."
echo "⏰ Start tid: $(date)"
echo ""

export OPENAI_API_KEY="$OPENAI_API_KEY"
python3 mcp_chunker.py --input "input chunker" --output "output" --verbose

# Tjek resultat
if [ $? -eq 0 ]; then
    echo ""
    echo "🎉 MCP Chunker færdig!"
    echo "⏰ Slut tid: $(date)"
    echo ""
    echo "📊 Resultater:"
    echo "📂 Output directory: output/"
    
    # Vis antal chunks
    jsonl_files=$(find output -name "*.jsonl" | wc -l)
    echo "📄 Genererede $jsonl_files JSONL fil(er)"
    
    # Vis total antal chunks
    total_chunks=0
    for file in output/*.jsonl; do
        if [ -f "$file" ]; then
            chunks=$(wc -l < "$file")
            total_chunks=$((total_chunks + chunks))
            echo "   - $(basename "$file"): $chunks chunks"
        fi
    done
    
    echo "📈 Total chunks: $total_chunks"
    echo ""
    echo "🔍 For at se resultater:"
    echo "   - Åbn output/ mappen"
    echo "   - Læs *_chunks.jsonl filer"
    echo "   - Tjek *_metadata.json for statistik"
    echo ""
    echo "✅ Færdig! Tryk Enter for at lukke..."
    read -r
else
    echo ""
    echo "❌ MCP Chunker fejlede!"
    echo "Tjek fejlbeskederne ovenfor"
    echo ""
    echo "🔧 Almindelige problemer:"
    echo "   - OpenAI API key ugyldig"
    echo "   - Netværks problemer"
    echo "   - Ugyldig markdown format"
    echo ""
    echo "❌ Fejlet! Tryk Enter for at lukke..."
    read -r
    exit 1
fi
