@echo off
title LBKG Temporal Fields Reorganizer
echo.
echo ==========================================
echo   LBKG Temporal Fields Reorganizer
echo ==========================================
echo.
echo Dette script flytter temporal felter til toppen af JSON chunks.
echo.
echo Input mappe: output
echo Output mappe: output temporal
echo.
pause

echo.
echo Kører temporal.py...
echo.

python temporal.py

echo.
echo ==========================================
echo Script færdigt!
echo.
echo Tjek "output temporal" mappen for resultater.
echo ==========================================
echo.
pause 