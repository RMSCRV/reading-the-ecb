@echo off
rem Scores new ECB speeches and rebuilds the dashboard. Used by Windows Task Scheduler.
cd /d "%~dp0"
"%USERPROFILE%\.venvs\ecb-stance\Scripts\python.exe" src\pipeline.py update >> "%USERPROFILE%\.venvs\ecb-stance\update.log" 2>&1
