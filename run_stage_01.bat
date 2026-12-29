@echo off
setlocal
cd /d "%~dp0"

set "PYTHON=.venv\Scripts\python.exe"
set "PYTHONW=.venv\Scripts\pythonw.exe"
set "PYTEST=.venv\Scripts\pytest.exe"

if not exist "%PYTHON%" (
    echo [ERROR] Virtual environment not found at .venv\Scripts\python.exe
    pause
    exit /b 1
)

echo ==================================================
echo  GeoFoundry - One-Click Pipeline
echo ==================================================
echo  [1] Stage 01   - Single Point Detection
echo  [2] Stage 01B.1 - Multiple Black Dots (1-10 dots)
echo ==================================================
set /p CHOICE="Select stage [1/2] (default 2): "
if "%CHOICE%"=="" set "CHOICE=2"

if "%CHOICE%"=="1" (
    set "STAGE_NAME=Stage 01"
    set "CFG=configs\stage_01.yaml"
    set "DS_DIR=datasets\generated\stage_01"
    set "EXP_DIR=experiments\stage_01\single_point\experiment_001"
) else (
    set "STAGE_NAME=Stage 01B.1"
    set "CFG=configs\stage_01b_1.yaml"
    set "DS_DIR=datasets\generated\stage_01b_1"
    set "EXP_DIR=experiments\stage_01\multiple_dots\experiment_001"
)

echo.
echo Running %STAGE_NAME% using %CFG%...
echo.

echo [1/5] Running automated tests...
"%PYTEST%" -v
if errorlevel 1 goto :failed

echo.
echo [2/5] Generating %STAGE_NAME% dataset...
"%PYTHON%" scripts\generate_dataset.py --config "%CFG%"
if errorlevel 1 goto :failed

echo.
echo [3/5] Generating training contact sheet...
"%PYTHON%" scripts\visualize.py --dataset "%DS_DIR%\training" --output "%DS_DIR%\training_contact_sheet.png"
if errorlevel 1 goto :failed

echo.
echo [4/5] Training model (%EXP_DIR%)...
"%PYTHON%" scripts\train.py --config "%CFG%"
if errorlevel 1 goto :failed

echo.
echo [5/5] Evaluating on unseen testing split...
"%PYTHON%" scripts\evaluate.py --config "%CFG%" --experiment "%EXP_DIR%" --split testing
if errorlevel 1 goto :failed

echo.
echo ==================================================
echo  %STAGE_NAME% pipeline completed successfully!
echo  Results: %EXP_DIR%\eval_testing.json
echo  Visuals: %EXP_DIR%\predictions\testing\
echo ==================================================
echo.
set /p OPEN_MON="Open Native Desktop Training Monitor to inspect results? [Y/n]: "
if /i not "%OPEN_MON%"=="n" (
    start "" "%PYTHONW%" scripts\launch_monitor.py --config "%CFG%"
)
pause
exit /b 0

:failed
echo.
echo [ERROR] Pipeline stopped due to an error (exit code %errorlevel%).
pause
exit /b %errorlevel%
