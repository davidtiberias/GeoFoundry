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
echo  GeoFoundry - Unified Launcher (v2)
echo ==================================================
echo  [1] Open Training Monitor (GUI)      [default]
echo  [2] Generate v2 Dataset (D01-D10 single)
echo  [3] Generate v2 Dataset (ALL D01-D10)
echo  [4] Run Training Pipeline (tests + train + eval)
echo  [P] Pack v2 Datasets (create fast packed.pt)
echo  [R] Resume Interrupted D02 Training
echo ==================================================
set /p CHOICE="Select option [1/2/3/4/P/R] (default 1): "
if "%CHOICE%"=="" set "CHOICE=1"

if "%CHOICE%"=="1" goto :open_monitor
if "%CHOICE%"=="2" goto :gen_single
if "%CHOICE%"=="3" goto :gen_all
if "%CHOICE%"=="4" goto :run_pipeline
if /i "%CHOICE%"=="P" goto :pack_v2
if /i "%CHOICE%"=="R" goto :resume_d02
echo [ERROR] Invalid choice: %CHOICE%
pause
exit /b 1

:open_monitor
set "CFG=configs\v2\D02.yaml"
start "" "%PYTHONW%" scripts\launch_monitor.py --config "%CFG%"
exit /b 0

:gen_single
echo.
echo  D01: Single dot              D06: Multiple dots + single line
echo  D02: Multiple dots (1-20)    D07: Single dot + multiple lines
echo  D03: Single line             D08: Multiple dots + multiple lines
echo  D04: Multiple lines (2-10)   D09: Dot grid (straight/rotated)
echo  D05: Single dot + single ln  D10: Line grid (straight/rotated)
echo.
set /p DS_ID="Enter config ID [D01-D10] (default D02): "
if "%DS_ID%"=="" set "DS_ID=D02"
set "CFG=configs\v2\%DS_ID%.yaml"
if not exist "%CFG%" (
    echo [ERROR] Config not found: %CFG%
    pause
    exit /b 1
)
set /p LIMIT="Max samples per split (Enter = full dataset): "
echo.
echo Generating %DS_ID% (v2) with validation and contact sheet...
if "%LIMIT%"=="" (
    "%PYTHON%" scripts\generate_dataset_v2.py --config "%CFG%" --contact-sheet
) else (
    "%PYTHON%" scripts\generate_dataset_v2.py --config "%CFG%" --limit "%LIMIT%" --contact-sheet
)
if errorlevel 1 goto :failed
echo.
echo Dataset %DS_ID% ready: datasets\generated\geofoundry_v2_001\%DS_ID%
goto :ask_open_mon

:gen_all
set /p LIMIT="Max samples per split (Enter = full D01-D10 dataset): "
echo.
echo Generating ALL v2 configs (D01-D10) with validation and contact sheets...
if "%LIMIT%"=="" (
    "%PYTHON%" scripts\generate_dataset_v2.py --all --contact-sheet
) else (
    "%PYTHON%" scripts\generate_dataset_v2.py --all --limit "%LIMIT%" --contact-sheet
)
if errorlevel 1 goto :failed
echo.
echo All v2 datasets ready: datasets\generated\geofoundry_v2_001
set "CFG=configs\v2\D02.yaml"
goto :ask_open_mon

:run_pipeline
echo.
echo  [1] D01 - Single dot
echo  [2] D02 - Multiple dots (1-20)
set /p P_CHOICE="Select config [1/2] (default 2): "
if "%P_CHOICE%"=="1" (
    set "DS_ID=D01"
    set "CFG=configs\v2\D01.yaml"
) else (
    set "DS_ID=D02"
    set "CFG=configs\v2\D02.yaml"
)
set "EXP_DIR=experiments\v2\%DS_ID%\experiment_001"
echo.
echo [1/3] Running automated tests...
"%PYTEST%" -v
if errorlevel 1 goto :failed
echo.
echo [2/3] Training %DS_ID% (%EXP_DIR%)...
"%PYTHON%" scripts\train.py --config "%CFG%"
if errorlevel 1 goto :failed
echo.
echo [3/3] Evaluating on unseen testing split...
"%PYTHON%" scripts\evaluate.py --config "%CFG%" --experiment "%EXP_DIR%" --split testing
if errorlevel 1 goto :failed
goto :ask_open_mon

:pack_v2
echo.
echo Packing all generated v2 splits into packed.pt for faster loading...
"%PYTHON%" scripts\pack_dataset.py --all
if errorlevel 1 goto :failed
echo.
echo Packing complete! Training will auto-detect packed.pt.
set "CFG=configs\v2\ALL.yaml"
goto :ask_open_mon

:resume_d02
set "CFG=configs\v2\D02.yaml"
echo.
echo Resuming D02 from last_checkpoint.pt...
"%PYTHON%" scripts\train.py --config "%CFG%" --resume
if errorlevel 1 goto :failed
goto :ask_open_mon

:ask_open_mon
echo.
set /p OPEN_MON="Open Native Desktop Training Monitor? [Y/n]: "
if /i not "%OPEN_MON%"=="n" (
    start "" "%PYTHONW%" scripts\launch_monitor.py --config "%CFG%"
)
pause
exit /b 0

:failed
echo.
echo [ERROR] Operation failed (exit code %errorlevel%).
pause
exit /b %errorlevel%
