@echo off
setlocal

echo.
echo  ============================================================
echo   Crop Health Pattern Discovery -- Pipeline Runner
echo  ============================================================
echo.

REM Activate virtual environment
if not exist "venv\Scripts\activate.bat" (
    echo  [ERROR] Virtual environment not found.
    echo  Run this first:  python -m venv venv
    echo                   venv\Scripts\activate
    echo                   pip install -r requirements.txt
    pause
    exit /b 1
)

call venv\Scripts\activate.bat

REM Parse argument
set MODE=%1
if "%MODE%"=="" set MODE=pipeline

if "%MODE%"=="app" goto :run_app
if "%MODE%"=="report" goto :run_report
if "%MODE%"=="pipeline" goto :run_pipeline
if "%MODE%"=="all" goto :run_all

echo  Usage:  run.bat [pipeline^|app^|report^|all]
echo.
echo    pipeline  -- run scripts 01-06 (default)
echo    app       -- launch Streamlit web app
echo    report    -- generate HTML report
echo    all       -- pipeline + report, then launch app
echo.
pause
exit /b 0

:run_pipeline
echo  [1/6] Scene preview ...
python 01_preview.py
if errorlevel 1 goto :error

echo  [2/6] Computing spectral indices ...
python 02_indices.py
if errorlevel 1 goto :error

echo  [3/6] Building feature matrix + UMAP ...
python 03_features.py
if errorlevel 1 goto :error

echo  [4/6] Clustering (K-Means / HDBSCAN / GMM) ...
python 04_cluster.py
if errorlevel 1 goto :error

echo  [5/6] Evaluation + health labels ...
python 05_evaluate.py
if errorlevel 1 goto :error

echo  [6/6] Generating spatial health map ...
python 06_map.py
if errorlevel 1 goto :error

echo.
echo  Pipeline complete! Results saved to outputs\
echo.
goto :done

:run_report
echo  Generating HTML report ...
python 07_report.py
if errorlevel 1 goto :error
echo  Report saved to outputs\report.html
goto :done

:run_app
echo  Launching Streamlit web app ...
echo  Open http://localhost:8501 in your browser.
echo  Press Ctrl+C to stop.
echo.
python -m streamlit run app.py
goto :done

:run_all
call :run_pipeline
call :run_report
echo.
echo  Launching web app ...
python -m streamlit run app.py
goto :done

:error
echo.
echo  [ERROR] A step failed. Check the output above.
pause
exit /b 1

:done
endlocal
