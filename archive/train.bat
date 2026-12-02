@echo off
REM Training Manager Launcher for Windows
REM Usage: train.bat [start|stop|status|restart]

if "%1"=="" goto help
if "%1"=="start" goto start
if "%1"=="stop" goto stop
if "%1"=="status" goto status
if "%1"=="restart" goto restart
goto help

:start
echo Starting training...
venv\Scripts\python.exe train_manager.py start
goto end

:stop
echo Stopping training...
venv\Scripts\python.exe train_manager.py stop
goto end

:status
echo Checking training status...
venv\Scripts\python.exe train_manager.py status
goto end

:restart
echo Restarting training...
venv\Scripts\python.exe train_manager.py restart
goto end

:help
echo Training Manager
echo Usage: train.bat [command]
echo Commands:
echo   start   - Start or resume training
echo   stop    - Stop current training
echo   status  - Check training status
echo   restart - Stop and restart training

:end
