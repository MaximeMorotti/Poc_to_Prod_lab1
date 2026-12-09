@echo off
rem Starts the API (FastAPI) and the web app (Streamlit), and opens the web app in the default browser. Double-click this file.
rem Extra arguments go to "uv run": launcher\launcher.bat --no-sync keeps a CUDA build of torch.
title Stack Overflow Tag Suggestion
cd /d "%~dp0.."

where uv >nul 2>nul
if errorlevel 1 (
    if exist "%USERPROFILE%\.local\bin\uv.exe" (
        set "PATH=%USERPROFILE%\.local\bin;%PATH%"
    ) else (
        echo uv n'est pas installe. Installation...
        powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
        set "PATH=%USERPROFILE%\.local\bin;%PATH%"
    )
)

echo Demarrage de l'app web : le navigateur s'ouvrira sur http://127.0.0.1:8501
echo (premier lancement : installation des dependances, quelques minutes)
echo Fermez cette fenetre ou faites Ctrl+C pour arreter l'app.
echo.
uv run %* scripts\app.py --open
if errorlevel 1 pause
