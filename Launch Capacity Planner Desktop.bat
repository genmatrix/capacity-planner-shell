@echo off
rem ---------------------------------------------------------------
rem Capacity Planner — DESKTOP app launcher (2026-11-25).
rem
rem The same shared plan as the browser app: the scenarios folder, the edit
rem locks and the team settings all stay HERE on the share. This opens a
rem desktop window on it instead of a browser tab.
rem
rem Run the normal "Launch Capacity Planner.bat" once first on a new PC (it
rem builds the Python environment), and again whenever this one says the
rem packages changed.
rem ---------------------------------------------------------------
setlocal
pushd "%~dp0" || (echo Cannot access the app folder. & pause & exit /b 1)
set "CP_TEAM_DIR=%CD%"

set "VENVROOT=%LOCALAPPDATA%\CapacityPlanner"
set "PYEXE=%VENVROOT%\venv\Scripts\python.exe"

if not exist "%PYEXE%" (
  echo The Python environment is not set up on this PC yet.
  echo Double-click "Launch Capacity Planner.bat" once, close it, then try again.
  pause & exit /b 1
)
fc /b requirements.txt "%VENVROOT%\requirements.installed" >nul 2>nul
if errorlevel 1 (
  echo The app's packages changed since this PC last set them up.
  echo Double-click "Launch Capacity Planner.bat" once, close it, then try again.
  pause & exit /b 1
)

rem The desktop window needs one extra package. Installed once per PC, and
rem again only when requirements-desktop.txt changes.
fc /b requirements-desktop.txt "%VENVROOT%\requirements-desktop.installed" >nul 2>nul
if errorlevel 1 (
  echo Setting up the desktop app ^(one time, a minute or two^)...
  "%PYEXE%" -m pip install -r requirements-desktop.txt
  if errorlevel 1 (
    echo Could not install the desktop packages. Use the normal launcher instead.
    pause & exit /b 1
  )
  copy /y requirements-desktop.txt "%VENVROOT%\requirements-desktop.installed" >nul
)

rem The working folder stays on the share (pushd above) and CP_TEAM_DIR names
rem it, so the plan, locks and settings are the shared ones.
"%PYEXE%" -m desktop
if errorlevel 1 pause
popd
