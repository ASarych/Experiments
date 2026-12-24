@echo off
setlocal
if not defined VSROOT (
  echo Set VSROOT to Visual Studio BuildTools installation.
  exit /b 1
)
if not defined CUDA_HOME set "CUDA_HOME=%CUDA_PATH%"
if not defined CUDA_HOME (
  echo Set CUDA_HOME to CUDA Toolkit root.
  exit /b 1
)
call "%VSROOT%\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1
set "PATH=%CUDA_HOME%\bin;%PATH%"
cd /d "%~dp0"
set GGML_FLAGS=
if defined GGML_INCLUDE set GGML_FLAGS=-DPTQ_WITH_GGML -I"%GGML_INCLUDE%"
"%CUDA_HOME%\bin\nvcc.exe" -std=c++17 -O3 -gencode arch=compute_120a,code=sm_120a -Xptxas=-v %GGML_FLAGS% ram2_hw_bench.cu ptq_fp4_ram2_sm120.cu ptq_fp4_mmq_sm120.cu ptq_cooperative_sm120.cu ptq_residual_sm120.cu nvfp4_residual_quant.cu ptq_decode_variants.cu ptq_swar.cu nvfp4_quant.cu ptq_fp4_sm120.cu ptq_pipeline_sm120.cu native_nvfp4_sm120.cu -lcublas -o ptq_ram2_bench.exe
exit /b %ERRORLEVEL%
