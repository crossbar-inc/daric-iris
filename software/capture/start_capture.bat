@echo off
title IR Camera Capture
rem Starts the IR camera live view and capture script.
rem Close ImageView first - only one program can use the camera.
cd /d "%~dp0"
py ir_capture.py
if errorlevel 1 (
  echo.
  echo The capture script stopped with an error - see the messages above.
  pause
)
