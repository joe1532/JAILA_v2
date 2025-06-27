@echo off
cls
echo.
echo JAILA Session Consolidator
echo ==========================
echo Konsoliderer multiple multihop sessions til en samlet rapport
echo.

REM Check if there are any agent output files
if not exist "AI-agent output\*.json" (
    echo FEJL: Ingen agent output filer fundet i 'AI-agent output' mappen.
    echo Koer foerst JAILA AI-Agent for at generere output.
    echo.
    pause
    exit /b
)

echo Seneste agent output filer:
echo.
dir "AI-agent output\*agent_analysis*.json" /b /o-d 2>nul | findstr /v "CONSOLIDATED"

echo.
set /p filename="Indtast filnavn (uden sti) eller tryk Enter for seneste: "

if "%filename%"=="" (
    REM Find seneste fil
    for /f "delims=" %%i in ('dir "AI-agent output\*agent_analysis*.json" /b /o-d 2^>nul ^| findstr /v "CONSOLIDATED" ^| findstr /n "^" ^| findstr "^1:"') do (
        for /f "tokens=2 delims=:" %%j in ("%%i") do set filename=%%j
    )
)

if "%filename%"=="" (
    echo FEJL: Ingen passende filer fundet.
    pause
    exit /b
)

echo.
echo Konsoliderer: %filename%
echo.

python consolidate_agent_sessions.py "AI-agent output\%filename%"

echo.
echo Konsolidering faerdig!
echo.
pause 