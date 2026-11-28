@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" scripts\train_overnight.py
pause
