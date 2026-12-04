@echo off
REM PhishGuard AI - Streamlit App Launcher (Batch Script)

echo =====================================================================
echo           PhishGuard AI - Phishing URL Detection System
echo =====================================================================
echo.

REM Check if virtual environment exists
if not exist ".venv\" (
    echo [ERROR] Virtual environment not found!
    echo Please run: uv venv
    exit /b 1
)

echo [INFO] Starting PhishGuard AI...
echo.
echo The app will open in your default browser automatically.
echo If it doesn't, navigate to: http://localhost:8501
echo.
echo Press Ctrl+C to stop the server.
echo.

REM Run Streamlit app
.venv\Scripts\python.exe -m streamlit run app.py

if errorlevel 1 (
    echo.
    echo [ERROR] Failed to start Streamlit app!
    echo You may need to install Streamlit first: uv pip install streamlit plotly
    pause
    exit /b 1
)
