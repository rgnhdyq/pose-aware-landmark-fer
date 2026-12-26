@echo off
cd /d "%~dp0"
setlocal
set PYTHONDONTWRITEBYTECODE=1
title SSPU Expression - Still Images
python web_app.py --backend mediapipe --v8-pout --images
if errorlevel 1 pause
