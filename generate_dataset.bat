@echo off
setlocal
cd /d "%~dp0"

set "PYTHON=.venv\Scripts\python.exe"

if not exist "%PYTHON%" (
    echo [ERROR] Virtual environment not found at .venv\Scripts\python.exe
    pause
    exit /b 1
)

echo ==================================================
echo  GeoFoundry - One-Click Dataset Generator
echo ==================================================
echo  [1] Stage 01    - Single Point (2000 / 400 / 400)
echo  [2] Stage 01B.1 - Multiple Black Dots (3000 / 600 / 600)
echo ==================================================
set /p CHOICE="Select dataset [1/2] (default 2): "
if "%CHOICE%"=="" set "CHOICE=2"

if "%CHOICE%"=="1" (
    set "STAGE_NAME=Stage 01"
    set "CFG=configs\stage_01.yaml"
    set "DS_DIR=datasets\generated\stage_01"
) else (
    set "STAGE_NAME=Stage 01B.1"
    set "CFG=configs\stage_01b_1.yaml"
    set "DS_DIR=datasets\generated\stage_01b_1"
)

set /p LIMIT="Max samples per split (press Enter for full dataset): "

echo.
echo [1/2] Generating and validating %STAGE_NAME% dataset...
if "%LIMIT%"=="" (
    "%PYTHON%" scripts\generate_dataset.py --config "%CFG%"
) else (
    "%PYTHON%" scripts\generate_dataset.py --config "%CFG%" --limit "%LIMIT%"
)
if errorlevel 1 goto :failed

echo.
echo [2/2] Generating training contact sheet...
"%PYTHON%" scripts\visualize.py --dataset "%DS_DIR%\training" --output "%DS_DIR%\training_contact_sheet.png"
if errorlevel 1 goto :failed

echo.
echo ==================================================
echo  Dataset ready!
echo  Folder:        %DS_DIR%
echo  Contact sheet: %DS_DIR%\training_contact_sheet.png
echo ==================================================
pause
exit /b 0

:failed
echo.
echo [ERROR] Dataset generation failed (exit code %errorlevel%).
pause
exit /b %errorlevel%
