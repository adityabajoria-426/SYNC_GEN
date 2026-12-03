@echo off
setlocal
cd /d "%~dp0"
if not exist ".desktop-env\Scripts\python.exe" (
  echo Preparing the generator for the first use...
  py -3 -m venv .desktop-env
  if errorlevel 1 goto failed
)
".desktop-env\Scripts\python.exe" -c "import numpy,onnxruntime,PIL.ImageTk" >nul 2>&1
if errorlevel 1 (
  echo Installing the Windows image runtime. This needs internet on first use.
  ".desktop-env\Scripts\python.exe" -m pip install -r desktop-requirements.txt
  if errorlevel 1 goto failed
)
".desktop-env\Scripts\python.exe" -m inference.desktop
if errorlevel 1 goto failed
exit /b 0
:failed
echo.
echo The generator could not start. See the message above.
pause
exit /b 1
