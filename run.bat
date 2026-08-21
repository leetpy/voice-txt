@echo off
setlocal
chcp 65001 >nul

cd /d "%~dp0"

set "CUDA12_DLL_DIR=%~dp0cuda12-dll"
set "VOICE_TXT_DIR=%~dp0voicetxt"
set "VOICE_TXT_ZIP=%~dp0voicetxt.zip"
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

echo Checking CUDA 12 DLLs...
uv run python -c "import ctypes, os; dll_dir = r'%CUDA12_DLL_DIR%'; dll_handle = os.add_dll_directory(dll_dir); ctypes.WinDLL(os.path.join(dll_dir, 'cublasLt64_12.dll')); ctypes.WinDLL(os.path.join(dll_dir, 'cublas64_12.dll')); ctypes.WinDLL(os.path.join(dll_dir, 'cudnn64_9.dll')); ctypes.WinDLL(os.path.join(dll_dir, 'cudnn_ops64_9.dll')); print('CUDA 12 DLLs loaded successfully')"
if errorlevel 1 goto :failed

echo.
echo Removing previous output...
if exist "%VOICE_TXT_DIR%\" rmdir /s /q "%VOICE_TXT_DIR%"
if exist "%VOICE_TXT_ZIP%" del /f /q "%VOICE_TXT_ZIP%"

if exist "%VOICE_TXT_DIR%\" (
    echo [ERROR] Failed to remove: %VOICE_TXT_DIR%
    goto :failed
)

if exist "%VOICE_TXT_ZIP%" (
    echo [ERROR] Failed to remove: %VOICE_TXT_ZIP%
    goto :failed
)

echo.
echo Starting faster-whisper...
uv run python main.py
set "EXIT_CODE=%ERRORLEVEL%"

echo.
if not "%EXIT_CODE%"=="0" (
    echo [ERROR] main.py exited with code %EXIT_CODE%. Output was not compressed.
    pause
    exit /b %EXIT_CODE%
)

if not exist "%VOICE_TXT_DIR%\" (
    echo [ERROR] Output directory was not created: %VOICE_TXT_DIR%
    goto :failed
)

echo Compressing voicetxt.zip...
powershell -NoProfile -Command "$ErrorActionPreference = 'Stop'; Compress-Archive -Path (Join-Path $env:VOICE_TXT_DIR '*') -DestinationPath $env:VOICE_TXT_ZIP -Force"
if errorlevel 1 (
    echo [ERROR] Compression failed. The voicetxt directory was preserved.
    goto :failed
)

echo Archive created: %VOICE_TXT_ZIP%
pause
exit /b 0

:failed
echo.
echo Startup failed. Check the message above.
pause
exit /b 1
