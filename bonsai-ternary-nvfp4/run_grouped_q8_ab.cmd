@echo off
setlocal
cd /d "%~dp0"
if "%~1"=="" (
 echo Usage: run_grouped_q8_ab.cmd "DLL directory"
 exit /b 1
)
if not defined CUDA_HOME set "CUDA_HOME=%CUDA_PATH%"
if not defined CUDA_HOME exit /b 1
set "PATH=%~1;%CUDA_HOME%\bin;%CUDA_HOME%\extras\CUPTI\lib64;%PATH%"
set "GGML_CUDA_PTQ1_NVFP4=0"
set "GGML_CUDA_FWHT_NT="
echo === Default ===
grouped_q8_probe.exe "%~1" 17408 8 1 1
if errorlevel 1 exit /b 1
set "GGML_CUDA_FWHT_NT=256"
echo === Existing diagnostic override ===
grouped_q8_probe.exe "%~1" 17408 8 1 1
exit /b %ERRORLEVEL%
