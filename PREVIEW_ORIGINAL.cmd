@echo off
setlocal
cd /d "%~dp0"
echo This opens the original generators using your full project ZIP.
echo The first run may download CPU PyTorch into a private preview environment.
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -c "import torch,numpy,PIL" >nul 2>&1
  if not errorlevel 1 goto projectenv
)
if exist ".preview-env\Scripts\python.exe" goto previewenv
py -c "import torch,numpy,PIL" >nul 2>&1
if not errorlevel 1 goto installed
py -m venv .preview-env
if errorlevel 1 goto failed
:previewenv
".preview-env\Scripts\python.exe" -c "import torch,numpy,PIL" >nul 2>&1
if not errorlevel 1 goto ready
".preview-env\Scripts\python.exe" -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1
if errorlevel 1 goto failed
".preview-env\Scripts\python.exe" -m pip install numpy==2.3.5 Pillow==12.0.0
if errorlevel 1 goto failed
:ready
".preview-env\Scripts\python.exe" preview_original.py
goto finished
:projectenv
".venv\Scripts\python.exe" preview_original.py
goto finished
:installed
py preview_original.py
:finished
if errorlevel 1 goto failed
exit /b 0
:failed
echo.
echo The preview could not finish. The error above identifies the step.
pause
exit /b 1
