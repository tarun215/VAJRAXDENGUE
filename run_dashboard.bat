@echo off
cd /d "%~dp0frontend"
echo Starting Karnataka Dengue Dashboard (XGBoost)...
echo Open http://localhost:8501 in your browser.
python -m streamlit run app.py --server.port 8501 --browser.gatherUsageStats false
pause
