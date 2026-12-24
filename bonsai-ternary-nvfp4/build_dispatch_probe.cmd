@echo off
setlocal
if not defined VSROOT exit /b 1
if not defined CUDA_HOME set "CUDA_HOME=%CUDA_PATH%"
if not defined CUDA_HOME exit /b 1
if not defined GGML_INCLUDE exit /b 1
call "%VSROOT%\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1
cd /d "%~dp0"
set "PATH=%CUDA_HOME%\bin;%CUDA_HOME%\extras\CUPTI\lib64;%PATH%"
"%CUDA_HOME%\bin\nvcc.exe" -std=c++17 -O2 -I"%CUDA_HOME%\extras\CUPTI\include" -I"%GGML_INCLUDE%" -L"%CUDA_HOME%\extras\CUPTI\lib64" -lcupti dispatch_probe.cpp -o ptq_dispatch_probe.exe
exit /b %ERRORLEVEL%
