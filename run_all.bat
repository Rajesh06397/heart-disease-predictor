@echo off
cd /d C:\projects\disease-predictor

echo Starting FastAPI...
start "FastAPI" cmd /k python -m uvicorn api.app:app --reload

timeout /t 3 > nul

echo Starting Streamlit UI...
start "Streamlit" cmd /k python -m streamlit run ui\app.py

echo Done.
echo API: http://127.0.0.1:8000/docs
echo UI : http://localhost:8501
