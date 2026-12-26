@echo off
setlocal
cd /d "%~dp0"
title SSPU - Expression Mark Summary
python -B -m tools.summarize_marks %*
echo.
pause
