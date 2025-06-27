@echo off
echo ========================================
echo UPLOAD TIL HYBRID DATABASE
echo ========================================
echo.

REM Skift til script mappen
cd /d "%~dp0"

REM Check om input mappen eksisterer
if not exist "input" (
    echo ❌ Input mappen eksisterer ikke!
    echo 💡 Opretter input mappe...
    mkdir input
    echo ✅ Input mappe oprettet
    echo.
    echo 📄 Læg dine .jsonl filer i input mappen og kør scriptet igen
    echo.
    pause
    exit /b 1
)

REM Check om der er JSONL filer i input mappen
dir /b "input\*.jsonl" >nul 2>&1
if errorlevel 1 (
    echo ❌ Ingen .jsonl filer fundet i input mappen!
    echo 💡 Læg dine chunker output filer i input mappen
    echo.
    pause
    exit /b 1
)

REM Vis filer der vil blive uploadet
echo 📄 Filer der vil blive uploadet:
for %%f in (input\*.jsonl) do echo    - %%~nxf
echo.

REM Spørg om force-recreate
set /p recreate="🔧 Vil du genskabe database schema? (j/N): "
if /i "%recreate%"=="j" (
    set FORCE_RECREATE=--force-recreate
    echo ⚠️  Database schema vil blive genskabt!
) else (
    set FORCE_RECREATE=
    echo ℹ️  Bruger eksisterende schema
)
echo.

REM Start upload
echo 🚀 Starter upload til hybrid database...
echo.
python "upload_to_hybrid_db.py" %FORCE_RECREATE%

REM Check exit code
if errorlevel 1 (
    echo.
    echo ❌ Upload fejlede!
    echo 💡 Check fejlmeddelelser ovenfor
) else (
    echo.
    echo ✅ Upload gennemført succesfuldt!
)

echo.
echo 📊 Upload færdig - tryk en tast for at lukke...
pause >nul 