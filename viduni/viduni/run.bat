@echo off
echo ============================================
echo  Confusion Level Detection System
echo ============================================
echo.
echo Installing / verifying dependencies...
pip install -r requirements.txt --quiet
echo.
echo Starting Streamlit app...
streamlit run app.py
pause
