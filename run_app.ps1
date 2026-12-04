# PhishGuard AI - Streamlit App Launcher
# This script activates the virtual environment and runs the Streamlit app

Write-Host "=====================================================================" -ForegroundColor Cyan
Write-Host "          PhishGuard AI - Phishing URL Detection System" -ForegroundColor Cyan
Write-Host "=====================================================================" -ForegroundColor Cyan
Write-Host ""

# Check if virtual environment exists
if (!(Test-Path ".venv")) {
    Write-Host "[ERROR] Virtual environment not found!" -ForegroundColor Red
    Write-Host "Please run: uv venv" -ForegroundColor Yellow
    exit 1
}

# Check if streamlit is installed
Write-Host "[INFO] Checking dependencies..." -ForegroundColor Green

$streamlitCheck = & .\.venv\Scripts\python.exe -c "import streamlit" 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host "[INFO] Streamlit not found. Installing required packages..." -ForegroundColor Yellow
    Write-Host ""
    
    # Install streamlit and plotly
    uv pip install streamlit plotly
    
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[ERROR] Failed to install dependencies!" -ForegroundColor Red
        exit 1
    }
    
    Write-Host ""
    Write-Host "[SUCCESS] Dependencies installed successfully!" -ForegroundColor Green
} else {
    Write-Host "[SUCCESS] All dependencies found!" -ForegroundColor Green
}

Write-Host ""
Write-Host "=====================================================================" -ForegroundColor Cyan
Write-Host "                    Starting PhishGuard AI..." -ForegroundColor Cyan
Write-Host "=====================================================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "The app will open in your default browser automatically." -ForegroundColor Yellow
Write-Host "If it doesn't, navigate to: http://localhost:8501" -ForegroundColor Yellow
Write-Host ""
Write-Host "Press Ctrl+C to stop the server." -ForegroundColor Yellow
Write-Host ""

# Run Streamlit app
& .\.venv\Scripts\python.exe -m streamlit run app.py

if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Host "[ERROR] Failed to start Streamlit app!" -ForegroundColor Red
    exit 1
}
