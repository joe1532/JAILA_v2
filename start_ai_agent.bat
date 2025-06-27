@echo off
echo.
echo ========================================
echo   JAILA AI-Agent Terminal Starter
echo ========================================
echo.
echo 🤖 Starter AI-Agent Terminal...
echo 👁️  Overvåger: AI-agent input/
echo 💾 Output til: AI-agent output/
echo.
echo ⚖️  Med Legal Reasoning Engine aktiveret
echo 🧠 Phase 5B Decision Making Under Uncertainty
echo.
echo ⏹️  Tryk Ctrl+C for at stoppe
echo.

REM Change to the correct directory
cd /d "C:\Skatdata\Weaviate\JAILA RAG"

REM Check if Python is available
python --version >nul 2>&1
if errorlevel 1 (
    echo ❌ Python ikke fundet! Installer Python først.
    pause
    exit /b 1
)

REM Check if ai_agent_terminal.py exists
if not exist "ai_agent_terminal.py" (
    echo ❌ ai_agent_terminal.py ikke fundet!
    echo Sørg for at du er i den rigtige mappe.
    pause
    exit /b 1
)

REM Create input/output folders if they don't exist
if not exist "AI-agent input" mkdir "AI-agent input"
if not exist "AI-agent output" mkdir "AI-agent output"

REM Start the AI-Agent Terminal
python ai_agent_terminal.py

REM If the script exits, show a message
echo.
echo 🛑 AI-Agent Terminal stoppet
pause 