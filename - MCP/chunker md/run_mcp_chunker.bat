@echo off
REM MCP Chunker - One-Click Run Script for Windows
REM Batch file til at køre MCP chunker med ét klik

echo 🚀 Starter MCP Chunker...
echo 📍 Working directory: %CD%
echo 📂 Input directory: input chunker
echo 📂 Output directory: output
echo.

REM Tjek om OpenAI API key er sat
if "%OPENAI_API_KEY%"=="" (
    echo ❌ FEJL: OpenAI API key ikke sat
    echo Sæt miljøvariabel OPENAI_API_KEY først
    echo Eksempel: set OPENAI_API_KEY=din_api_key_her
    pause
    exit /b 1
)

echo ✅ OpenAI API key fundet
echo.

REM Tjek om input directory eksisterer
if not exist "input chunker" (
    echo ❌ FEJL: Input directory 'input chunker' ikke fundet
    echo Opret mappen og læg .md filer i den
    pause
    exit /b 1
)

REM Tjek om der er markdown filer
dir /b "input chunker\*.md" >nul 2>&1
if errorlevel 1 (
    echo ❌ FEJL: Ingen .md filer fundet i 'input chunker'
    echo Læg markdown filer i 'input chunker' mappen
    pause
    exit /b 1
)

echo 📄 Fundet markdown filer i input chunker
echo.

REM Tjek om Python dependencies er installeret
echo 🔍 Tjekker Python dependencies...
python -c "import openai, yaml, jsonschema, markdown; print('✅ Alle dependencies er installeret')" >nul 2>&1
if errorlevel 1 (
    echo ❌ FEJL: Manglende Python dependencies
    echo Installer med: pip install -r requirements.txt
    pause
    exit /b 1
)

REM Opret output directory hvis det ikke eksisterer
if not exist "output" mkdir "output"

REM Kør MCP chunker
echo 🤖 Kører MCP chunker med OpenAI GPT-4...
echo ⏰ Start tid: %DATE% %TIME%
echo.

python mcp_chunker.py --input "input chunker" --output "output" --verbose

REM Tjek resultat
if errorlevel 1 (
    echo.
    echo ❌ MCP Chunker fejlede!
    echo Tjek fejlbeskederne ovenfor
    echo.
    echo 🔧 Almindelige problemer:
    echo    - OpenAI API key ugyldig
    echo    - Netværks problemer
    echo    - Ugyldig markdown format
    echo.
    echo ❌ Fejlet! Tryk en tast for at lukke...
    pause >nul
    exit /b 1
) else (
    echo.
    echo 🎉 MCP Chunker færdig!
    echo ⏰ Slut tid: %DATE% %TIME%
    echo.
    echo 📊 Resultater:
    echo 📂 Output directory: output\
    echo.
    echo 🔍 For at se resultater:
    echo    - Åbn output\ mappen
    echo    - Læs *_chunks.jsonl filer
    echo    - Tjek *_metadata.json for statistik
    echo.
    echo ✅ Færdig! Tryk en tast for at lukke...
    pause >nul
)
