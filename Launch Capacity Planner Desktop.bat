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

rem Run the app's CODE from a copy on this PC. Measured 2026-12-01: started
rem from the share, the window took three minutes to open, two of them before
rem anything was read from the plan. Python looks in the folder it is started
rem from FIRST for every module it loads - about 300 lookups for this app and
rem its packages - and on the share each lookup is a network round trip.
rem
rem Only code is copied. CP_TEAM_DIR (set above) still names the share, so the
rem plan, the edit locks, drafts and settings are the shared ones.
rem robocopy skips unchanged files, so this costs nothing after an update has
rem been copied once. Exit codes 0-7 are success; 8 or more is a failure.
set "LOCALAPP=%VENVROOT%\desktop-app"
rem (No goto/labels below on purpose: this file has Unix line endings, and
rem cmd can fail to find a label in such a file.)
set COPYOK=1
robocopy "%CD%\." "%LOCALAPP%" engine.py collab.py sources.py palette.py leadership.py /NJH /NJS /NFL /NDL /NP >nul
if errorlevel 8 set COPYOK=
if defined COPYOK robocopy "%CD%\desktop" "%LOCALAPP%\desktop" *.py /MIR /XD __pycache__ /NJH /NJS /NFL /NDL /NP >nul
if defined COPYOK if errorlevel 8 set COPYOK=
if defined COPYOK (
  cd /d "%LOCALAPP%"
) else (
  echo Could not copy the app to this PC - starting it from the shared folder
  echo instead. It works the same but takes much longer to open.
)
"%PYEXE%" -m desktop
if errorlevel 1 pause
popd
