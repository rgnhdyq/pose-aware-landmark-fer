@echo off
cd /d "%~dp0"
setlocal
set PYTHONDONTWRITEBYTECODE=1
title SSPU Expression - Five Expressions
python web_app.py --source 0 --backend mediapipe --v8-pout
if errorlevel 1 pause
