@echo off
setlocal
cd /d "%~dp0" || goto failed
set "APP_PYTHON=venv\Scripts\python.exe"
if exist "%APP_PYTHON%" goto check
echo Creating the ResumeLens Python environment...
where py >nul 2>&1
if errorlevel 1 goto use_python
py -3 -m venv venv || goto failed
goto install
:use_python
python -m venv venv || goto failed
goto install
:check
"%APP_PYTHON%" -c "from importlib.util import find_spec; import sys; sys.exit(any(find_spec(name) is None for name in 'streamlit sklearn pandas numpy matplotlib pypdf torch sentence_transformers'.split()))"
if not errorlevel 1 goto launch
:install
echo Installing required packages. First-time setup needs internet access.
"%APP_PYTHON%" -m pip install -r requirements.txt || goto failed
:launch
echo Starting ResumeLens. Keep this window open while using the app.
"%APP_PYTHON%" -m streamlit run app.py --server.address=127.0.0.1 --server.headless=false
if errorlevel 1 goto failed
exit /b 0
:failed
echo ResumeLens could not start. Check the message above and that Python is installed.
pause
exit /b 1
