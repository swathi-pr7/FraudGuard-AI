
@echo off
title FraudGuard AI V5
cd /d "%~dp0"

set "FRAUDGUARD_TESSERACT=C:\Program Files\Tesseract-OCR\tesseract.exe"
set "TESSDATA_PREFIX=D:\FraudGuard-OCR\tessdata"
set "FRAUDGUARD_TRANSLATION_HOME=D:\FraudGuard-Translation"

echo ========================================
echo        FRAUDGUARD AI V5
echo ========================================
echo Starting FraudGuard AI...
echo URL: http://localhost:8503

".venv\Scripts\python.exe" -m streamlit run app.py --server.address localhost --server.port 8503

pause
