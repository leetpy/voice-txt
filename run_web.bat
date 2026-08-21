@echo off
setlocal
chcp 65001 >nul

cd /d "%~dp0"

set "CUDA12_DLL_DIR=%~dp0cuda12-dll"
set "HF_HUB_DISABLE_SYMLINKS_WARNING=1"
set "HF_ENDPOINT=https://hf-mirror.com"

where uv >nul 2>&1
if errorlevel 1 (
    echo [ERROR] uv was not found. Install uv and make sure it is in PATH.
    goto :failed
)

if not exist "%CUDA12_DLL_DIR%\" (
    echo [ERROR] CUDA DLL directory was not found:
    echo         %CUDA12_DLL_DIR%
    goto :failed
)

for %%F in (
    cublas64_12.dll
    cublasLt64_12.dll
    cudnn64_9.dll
    cudnn_adv64_9.dll
    cudnn_cnn64_9.dll
    cudnn_engines_precompiled64_9.dll
    cudnn_engines_runtime_compiled64_9.dll
    cudnn_graph64_9.dll
    cudnn_heuristic64_9.dll
    cudnn_ops64_9.dll
) do (
    if not exist "%CUDA12_DLL_DIR%\%%F" (
        echo [ERROR] Missing CUDA DLL: %%F
        goto :failed
    )
)

set "PATH=%CUDA12_DLL_DIR%;%PATH%"

echo Starting voice-to-text web server...
echo Open this computer's LAN address on port 5000, for example:
echo http://192.168.1.10:5000
echo Press Ctrl+C to stop.
echo.

uv run python web.py
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" goto :failed
exit /b 0

:failed
echo.
echo Startup failed. Check the message above.
pause
exit /b 1
