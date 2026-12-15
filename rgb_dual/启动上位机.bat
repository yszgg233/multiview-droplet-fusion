@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo 正在启动多视觉融合系统上位机...
where pythonw >nul 2>nul
if %ERRORLEVEL% equ 0 (
    start "" pythonw "scripts\host_app.py"
) else (
    if exist "%LOCALAPPDATA%\Programs\Python\Python312\pythonw.exe" (
        start "" "%LOCALAPPDATA%\Programs\Python\Python312\pythonw.exe" "scripts\host_app.py"
    ) else (
        python "scripts\host_app.py"
    )
)
