@echo off
setlocal
cd /d "%~dp0"

set "PYTHON=.venv\Scripts\python.exe"
set "PYTEST=.venv\Scripts\pytest.exe"

if not exist "%PYTHON%" (
    echo [ERROR] Virtual environment not found at .venv\Scripts\python.exe
    pause
    exit /b 1
)

echo ==================================================
echo  GeoFoundry - Stage 01 One-Click Pipeline
echo ==================================================
echo.

echo [1/5] Running automated tests...
"%PYTEST%" -v
if errorlevel 1 goto :failed

echo.
echo [2/5] Generating Stage 01 dataset (2000 train / 400 val / 400 test)...
"%PYTHON%" scripts\generate_dataset.py --config configs\stage_01.yaml
if errorlevel 1 goto :failed

echo.
echo [3/5] Generating training contact sheet...
"%PYTHON%" scripts\visualize.py --dataset datasets\generated\stage_01\training --output datasets\generated\stage_01\training_contact_sheet.png
if errorlevel 1 goto :failed

echo.
echo [4/5] Training GeoMind Point-001 (experiment_001)...
"%PYTHON%" scripts\train.py --config configs\stage_01.yaml
if errorlevel 1 goto :failed

echo.
echo [5/5] Evaluating on unseen testing split...
"%PYTHON%" scripts\evaluate.py --config configs\stage_01.yaml --experiment experiments\stage_01\experiment_001 --split testing
if errorlevel 1 goto :failed

echo.
echo ==================================================
echo  Stage 01 pipeline completed successfully!
echo  Results: experiments\stage_01\experiment_001\eval_testing.json
echo  Visuals: experiments\stage_01\experiment_001\predictions\testing\
echo ==================================================
pause
exit /b 0

:failed
echo.
echo [ERROR] Pipeline stopped due to an error (exit code %errorlevel%).
pause
exit /b %errorlevel%
