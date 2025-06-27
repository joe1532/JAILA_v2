@echo off
chcp 65001 >nul
title JURV Chunk Mapper - Kun Mapping

echo.
echo ╔══════════════════════════════════════════════════════════════════════════════╗
echo ║                        🗺️ JURV CHUNK MAPPER                                 ║
echo ║                    Map chunks til database format                           ║
echo ║               Forbereder til smart eller clean upload                       ║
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

REM Check required files
echo 📄 Tjekker nødvendige filer...
if not exist "chunk_mapper.py" (
    echo ❌ chunk_mapper.py ikke fundet!
    pause
    exit /b 1
)
echo ✅ chunk_mapper.py fundet

REM Check input directory
echo 📂 Tjekker input-mappe...
if not exist "input" (
    echo ❌ Input-mappe ikke fundet!
    echo 💡 Opret input\ mappen og placer dine .jsonl chunk-filer der.
    pause
    exit /b 1
)
echo ✅ Input-mappe: %CD%\input

REM Check for JSONL files in input
set JSONL_FOUND=0
for %%f in ("input\*.jsonl") do (
    if exist "%%f" set JSONL_FOUND=1
)

if %JSONL_FOUND%==0 (
    echo ⚠️  Ingen .jsonl filer fundet i input-mappen!
    echo.
    echo 💡 INSTRUKTIONER:
    echo    1. Placer dine JURV chunk .jsonl filer i input\ mappen
    echo    2. Kør denne batch-fil igen
    echo.
    pause
    exit /b 1
)

echo ✅ JSONL filer fundet i input-mappen

REM List input files for confirmation
echo.
echo 📋 FILER TIL MAPPING:
for %%f in ("input\*.jsonl") do (
    set /a FILE_SIZE=%%~zf/1024
    echo    • %%~nxf (%%FILE_SIZE%% KB)
)

REM ═══════════════════════════════════════════════════════════════════════════════
REM                              CHUNK MAPPING
REM ═══════════════════════════════════════════════════════════════════════════════

echo.
echo 🗺️ STARTER CHUNK MAPPING
echo ═══════════════════════════════════════════════════════════════════════════════

REM Create mapped directory
if not exist "mapped" (
    echo 📁 Opretter mapped-mappe...
    mkdir mapped
) else (
    echo 📁 Mapped-mappe findes allerede
)

REM Run chunk mapper
echo 📄 Kører chunk mapper...
echo.

python chunk_mapper.py

REM Check if mapping was successful
if errorlevel 1 (
    echo.
    echo ❌ FEJL: Chunk mapping fejlede!
    echo 💡 Tjek fejlmeddelelserne ovenfor for detaljer.
    pause
    exit /b 1
)

REM ═══════════════════════════════════════════════════════════════════════════════
REM                              SUCCESS CONFIRMATION
REM ═══════════════════════════════════════════════════════════════════════════════

echo.
echo ╔══════════════════════════════════════════════════════════════════════════════╗
echo ║                           ✅ MAPPING FULDFØRT!                              ║
echo ╚══════════════════════════════════════════════════════════════════════════════╝
echo.
echo 🎉 JURV chunk mapping er gennemført med succes!
echo 📁 Mapped filer: %CD%\mapped
echo 🎯 Format: *_MAPPED.jsonl (klar til database upload)
echo.

REM Count mapped files
set MAPPED_COUNT=0
for %%f in ("mapped\*_MAPPED.jsonl") do set /a MAPPED_COUNT+=1

echo 📊 STATISTIK:
echo    • Mapped filer: %MAPPED_COUNT%
echo    • Placering: mapped\ directory
echo    • Format: Database-klar JSONL
echo.

REM ═══════════════════════════════════════════════════════════════════════════════
REM                              NÆSTE TRIN GUIDE
REM ═══════════════════════════════════════════════════════════════════════════════

echo 💡 NÆSTE TRIN - VÆLG UPLOAD STRATEGI:
echo.
echo 🧠 SMART UPLOAD (Anbefalet):
echo    • Preserverer eksisterende data
echo    • Kun nye chunks tilføjes
echo    • Kommando: upload_jurv_smart.bat
echo.
echo ⚠️ CLEAN UPLOAD (Farlig):
echo    • SLETTER alt eksisterende JURV data
echo    • Starter forfra med tom database
echo    • Kommando: upload_jurv_clean.bat
echo.

:choice
set /p choice="🚀 Vil du køre Smart Upload nu? (j/n): "
if /i "%choice%"=="j" (
    echo.
    echo 🧠 Starter Smart Upload...
    call upload_jurv_smart.bat
    goto end
) else if /i "%choice%"=="n" (
    echo 👍 OK, mapped filer er klar til manuel upload senere.
    goto options
) else (
    echo ❓ Ugyldigt valg. Indtast 'j' for ja eller 'n' for nej.
    goto choice
)

:options
echo.
echo 📂 ANDRE MULIGHEDER:
set /p explorer_choice="Åbn mapped-mappen? (j/n): "
if /i "%explorer_choice%"=="j" (
    echo 📂 Åbner mapped-mappe...
    explorer "%CD%\mapped"
)

:end
echo.
echo 🏁 Chunk mapping fuldført. Tryk en tast for at afslutte...
pause >nul 