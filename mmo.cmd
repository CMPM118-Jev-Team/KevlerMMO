@echo off
rem Windows entry point: cmd and PowerShell cannot run the POSIX `mmo` script.
rem Run it as `.\mmo.cmd <task>`, or put this directory on PATH and use `mmo`.
rem The tasks are the same; `mmo.cmd --list` prints them.
setlocal
set "root=%~dp0"
if "%root:~-1%"=="\" set "root=%root:~0,-1%"
if not exist "%root%\.venv\Scripts\python.exe" (
	echo mmo: no .venv in %root%. Run: python scripts\dev_setup.py 1>&2
	exit /b 1
)
"%root%\.venv\Scripts\python.exe" "%root%\scripts\devcli.py" %*
exit /b %errorlevel%
