@echo off
echo Running full electricity prediction pipeline...
python main.py
echo.
echo Starting web interface...
start http://localhost:5000
python app.py