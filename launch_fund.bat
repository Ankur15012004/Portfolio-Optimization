@echo off
TITLE Eigen-Fund Auto-Pilot 🚀

echo ==================================================
echo      WAKING UP WALL STREET ROCKET SCIENTIST...
echo ==================================================

:: 1. Navigate to your project folder (Using /d ensures drive change if needed)
cd /d "C:\Users\ANKUR SHARMA\OneDrive - iitkgp.ac.in\Desktop\Bayesian-Portfolio"

:: 2. Activate the Virtual Environment
call .venv\Scripts\activate.bat

:: 3. Run the Pipeline
python run_pipeline.py

echo.
echo ==================================================
echo      DONE. DASHBOARD IS READY WHEN YOU ARE.
echo ==================================================
echo.

:: 4. Pause so you can read the output (remove 'pause' later if you want it to close auto)
timeout /t 10