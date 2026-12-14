@echo off
rem DansGenerator: muzik/video sec, RV-7FL dansi uret (http://localhost:8770/)
cd /d "%~dp0"
set PYTHONIOENCODING=utf8
py -3.12 -W ignore app.py
pause
