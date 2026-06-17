@echo off
echo ========================================
echo  Food Detection System Startup
echo ========================================

echo.
echo [1/2] Starting backend server...
start "Food Detection Backend" cmd /k "python scripts/run_server.py --port 8000"
timeout /t 5 /nobreak >nul

echo.
echo [2/2] Starting frontend dev server...
cd frontend
call npm install
call npm run dev

echo.
echo System started!
echo Backend: http://localhost:8000
echo Frontend: http://localhost:3000
echo API Docs: http://localhost:8000/docs
pause
