@echo off
chcp 65001 >nul
title JURV2025 Chunker - DJV Batch Processor

echo.
echo ╔══════════════════════════════════════════════════════════════════════════════╗
echo ║                        🚀 JURV2025 CHUNKER STARTER                          ║
echo ║                    Behandler Den Juridiske Vejledning 2025-1                ║
echo ║                              DJV CHUNKER                                     ║
echo ╚══════════════════════════════════════════════════════════════════════════════╝
echo.

REM ═══════════════════════════════════════════════════════════════════════════════
REM                              PRE-FLIGHT CHECKS
REM ═══════════════════════════════════════════════════════════════════════════════

echo 🔍 PRE-FLIGHT CHECKS:
echo ═══════════════════════════════════════════════════════════════════════════════

REM Check Python installation
echo 🐍 Tjekker Python installation...
python --version >nul 2>&1
if errorlevel 1 (
    echo ❌ Python ikke fundet! Installer Python og prøv igen.
    pause
    exit /b 1
)

for /f "tokens=*" %%i in ('python --version 2^>^&1') do set PYTHON_VERSION=%%i
echo ✅ %PYTHON_VERSION% fundet

REM Check if chunker script exists
echo 📄 Tjekker chunker script...
if not exist "jurv2025_chunker.py" (
    echo ❌ jurv2025_chunker.py ikke fundet!
    echo 💡 Sørg for at køre denne batch-fil fra DJV chunker mappen.
    pause
    exit /b 1
)
echo ✅ jurv2025_chunker.py fundet

REM Check/create input directory
echo 📂 Tjekker input-mappe...
if not exist "input" (
    echo 📁 Opretter input-mappe...
    mkdir input
)
echo ✅ Input-mappe: %CD%\input

REM Check/create output directory  
echo 📂 Tjekker output-mappe...
if not exist "output" (
    echo 📁 Opretter output-mappe...
    mkdir output
)
echo ✅ Output-mappe: %CD%\output

REM Check for JURV files in input directory
echo 🔍 Søger efter JURV filer i input-mappen...
set JURV_FOUND=0
for %%f in ("input\*JURV*.docx" "input\*juridisk*vejledning*.docx" "input\*DJV*.docx") do (
    if exist "%%f" set JURV_FOUND=1
)

if %JURV_FOUND%==0 (
    echo ⚠️  Ingen JURV filer fundet i input-mappen!
    echo.
    echo 💡 INSTRUKTIONER:
    echo    1. Placer dine JURV .docx filer i input\ mappen
    echo    2. Forventede filnavne:
    echo       - *JURV*.docx
    echo       - *juridisk*vejledning*.docx  
    echo       - *DJV*.docx
    echo    3. Kør denne batch-fil igen
    echo.
    echo 📁 Input-mappe: %CD%\input
    echo.
    pause
    exit /b 1
)

echo ✅ JURV filer fundet i input-mappen

REM ═══════════════════════════════════════════════════════════════════════════════
REM                              SYSTEM INFORMATION
REM ═══════════════════════════════════════════════════════════════════════════════

echo.
echo 📊 SYSTEM INFORMATION:
echo ═══════════════════════════════════════════════════════════════════════════════
echo 🐍 Python: %PYTHON_VERSION%
echo 📁 Arbejdsmappe: %CD%
echo 📂 Input-mappe: %CD%\input
echo 📂 Output-mappe: %CD%\output
echo ⏰ Starttid: %DATE% %TIME%

REM ═══════════════════════════════════════════════════════════════════════════════
REM                              CHUNKER EXECUTION
REM ═══════════════════════════════════════════════════════════════════════════════

echo.
echo 🚀 STARTER JURV2025 CHUNKER:
echo ═══════════════════════════════════════════════════════════════════════════════

REM Record start time for performance measurement
set START_TIME=%TIME%

REM Run the chunker with input/output directories
echo 📄 Kører: python jurv2025_chunker.py --input-dir input --output-dir output
echo.

python jurv2025_chunker.py --input-dir input --output-dir output

REM Check if chunker ran successfully
if errorlevel 1 (
    echo.
    echo ❌ FEJL: Chunker fejlede!
    echo 💡 Tjek fejlmeddelelserne ovenfor for detaljer.
    pause
    exit /b 1
)

REM ═══════════════════════════════════════════════════════════════════════════════
REM                              POST-PROCESSING
REM ═══════════════════════════════════════════════════════════════════════════════

echo.
echo 📊 POST-PROCESSING STATISTIK:
echo ═══════════════════════════════════════════════════════════════════════════════

REM Count output files
set OUTPUT_COUNT=0
for %%f in ("output\*.jsonl") do set /a OUTPUT_COUNT+=1

echo 📦 Output filer oprettet: %OUTPUT_COUNT%

REM Show output files
if %OUTPUT_COUNT% gtr 0 (
    echo 📄 Output filer:
    for %%f in ("output\*.jsonl") do (
        echo    - %%~nxf
        for %%s in ("%%f") do echo      Størrelse: %%~zs bytes
    )
)

REM Calculate processing time
set END_TIME=%TIME%
echo ⏰ Sluttid: %END_TIME%

REM ═══════════════════════════════════════════════════════════════════════════════
REM                              SUCCESS CONFIRMATION
REM ═══════════════════════════════════════════════════════════════════════════════

echo.
echo ╔══════════════════════════════════════════════════════════════════════════════╗
echo ║                           ✅ CHUNKING FULDFØRT!                             ║
echo ╚══════════════════════════════════════════════════════════════════════════════╝
echo.
echo 🎉 JURV2025 chunking er gennemført med succes!
echo 📁 Find dine chunks i: %CD%\output
echo 📊 Antal output-filer: %OUTPUT_COUNT%
echo.

REM ═══════════════════════════════════════════════════════════════════════════════
REM                              USER OPTIONS
REM ═══════════════════════════════════════════════════════════════════════════════

echo 💡 NÆSTE TRIN:
echo    1. Tjek output-filerne i output\ mappen
echo    2. Upload til Weaviate database
echo    3. Test med JAILA RAG systemet
echo.

:choice
set /p choice="🔧 Vil du åbne output-mappen? (j/n): "
if /i "%choice%"=="j" (
    echo 📂 Åbner output-mappe...
    explorer "%CD%\output"
) else if /i "%choice%"=="n" (
    echo 👍 OK, output-mappen forbliver lukket.
) else (
    echo ❓ Ugyldigt valg. Indtast 'j' for ja eller 'n' for nej.
    goto choice
)

echo.
echo 🏁 Batch-proces fuldført. Tryk en tast for at afslutte...
pause >nul 