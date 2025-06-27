@echo off
:: JAILA RAG - Juridisk AI Legal Assistant
:: Batch file for running the main program

echo.
echo ============================================================
echo    JAILA RAG - Juridisk AI Legal Assistant (SimpleRAG)
echo ============================================================
echo.

:: Check if Python is available
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ❌ Python er ikke installeret eller ikke i PATH
    echo Please install Python 3.8+ og tilføj til PATH
    pause
    exit /b 1
)

:: Navigate to script directory
cd /d "%~dp0"

:: Check if main.py exists
if not exist "main.py" (
    echo ❌ main.py ikke fundet i current directory
    pause
    exit /b 1
)

:: Run the SimpleRAG program
echo 🚀 Starter JAILA RAG med SimpleRAG...
echo.
python main.py %*

:: Keep window open if there was an error
if %errorlevel% neq 0 (
    echo.
    echo ❌ Program afsluttet med fejl (exit code: %errorlevel%)
    pause
)

:: For interactive mode, keep window open briefly
if "%1"=="" (
    echo.
    echo 👋 Program afsluttet. Vindue lukker om 3 sekunder...
    timeout /t 3 >nul
) 