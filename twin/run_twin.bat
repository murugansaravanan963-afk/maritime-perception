@echo off
rem Maritime Perception Digital Twin launcher. Double-click to start with the default scenario.
rem Edit the line below to change the scenario or connect to the Raspberry Pi, e.g.:
rem   "%PY%" "%~dp0app.py" --scenario search_and_rescue --backend pi --pi-host <pi-ip>
rem Set PY to your Python, for example your virtual environment's python.exe.
set PY=python
cd /d "%~dp0.."
"%PY%" "%~dp0app.py" --scenario all_classes %*
pause
