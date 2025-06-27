@echo off
chcp 65001 >nul
title 🧠 Smart JURV Upload - Intelligent Additive System

echo.
echo ╔═══════════════════════════════════════════════════════════════════════════════╗
echo ║                     🧠 SMART JURV UPLOAD                                      ║
echo ║                🛡️ PRESERVES existing data - never deletes                   ║
echo ║                      ✅ ONLY adds new content                                ║
echo ║                     🔍 Smart duplicate detection                             ║
echo ║                  ⚡ text-embedding-3-large (1024 dim)                       ║
echo ╚═══════════════════════════════════════════════════════════════════════════════╝
echo.

REM ═══════════════════════════════════════════════════════════════════════════════
REM                              PRE-FLIGHT CHECKS
REM ═══════════════════════════════════════════════════════════════════════════════

echo 🔍 PRE-FLIGHT CHECKS:
echo ═════════════════════════════════════════════════════════════════════════════

REM Check Python installation
echo 🐍 Checking Python installation...
python --version >nul 2>&1
if errorlevel 1 (
    echo ❌ Python not found - install Python first
    pause
    exit /b 1
)
echo ✅ Python OK

REM Check Weaviate connection
echo 🗄️ Checking Weaviate connection...
curl -s http://localhost:8080/v1/meta >nul 2>&1
if errorlevel 1 (
    echo ❌ Weaviate not running - start docker containers first:
    echo    docker-compose up -d
    pause
    exit /b 1
)
echo ✅ Weaviate OK

REM Check mapped directory
echo 📁 Checking mapped files...
if not exist "mapped\" (
    echo ❌ Mapped directory not found
    echo 💡 Run chunk_mapper.py first to create mapped files
    pause
    exit /b 1
)

dir /b mapped\*_MAPPED.jsonl >nul 2>&1
if errorlevel 1 (
    echo ❌ No *_MAPPED.jsonl files found in mapped directory
    echo 💡 Run chunk_mapper.py first to create mapped files
    pause
    exit /b 1
)
echo ✅ Mapped files found

echo.
echo ═══════════════════════════════════════════════════════════════════════════════
echo                           🚀 STARTING SMART UPLOAD
echo ═══════════════════════════════════════════════════════════════════════════════
echo.

REM Run the smart upload script
python upload_jurv_smart.py

REM Check if upload was successful
if errorlevel 1 (
    echo.
    echo ❌ Upload failed with errors
    echo 💡 Check the error messages above
    pause
    exit /b 1
)

echo.
echo ═══════════════════════════════════════════════════════════════════════════════
echo                           🎉 SMART UPLOAD COMPLETED
echo ═══════════════════════════════════════════════════════════════════════════════
echo.
echo ✅ Smart upload finished successfully!
echo 🛡️ All existing data preserved
echo ✨ New content intelligently added  
echo 🔍 Zero duplicates created
echo.
echo 💡 NEXT STEPS:
echo    • Test with JAILA RAG: python main.py
echo    • Check data: python -c "import weaviate; print(len(weaviate.Client('http://localhost:8080').query.get('JURVDocument', ['chunk_id']).do()['data']['Get']['JURVDocument']))"
echo.

set /p choice="🚀 Start JAILA RAG now? (y/n): "
if /i "%choice%"=="y" (
    echo.
    echo 🚀 Starting JAILA RAG...
    cd ..\..
    python main.py
)

echo.
echo 👋 Done!
pause 