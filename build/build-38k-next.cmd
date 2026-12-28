@echo off
setlocal
if "%~1"=="" exit /b 2
set "SOURCE_TREE=%~f1"
cd /d "%~dp0.." || exit /b 1
python -B src\38k-next\apply.py "%SOURCE_TREE%" --verify || exit /b 1
cmake -G Ninja -S "%SOURCE_TREE%" -B build-38k-next -DCMAKE_BUILD_TYPE=Release -DCMAKE_OBJECT_PATH_MAX=220 -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_AVX_VNNI=OFF -DGGML_OPENMP=ON -DGGML_CUDA=ON "-DCMAKE_CUDA_ARCHITECTURES=86-real" -DGGML_CUDA_FORCE_MMQ=ON -DGGML_CUDA_GRAPHS=ON "-DGGML_CUDA_FA_QUANTS=f16-f16;q8_0-q8_0;q4_0-q4_0" -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_NUMBER=13171 -DLLAMA_BUILD_COMMIT=88405c1af-Muse-38k-next -DGGML_RPC=OFF -DGGML_BACKEND_DL=OFF -DBUILD_SHARED_LIBS=ON || exit /b 1
if not defined CMAKE_BUILD_PARALLEL_LEVEL set CMAKE_BUILD_PARALLEL_LEVEL=3
cmake --build build-38k-next --target llama-server || exit /b 1
rem Stage the cuBLAS DLLs from the actual toolkit used to build ggml-cuda.
rem A normal PowerShell session may not inherit the developer prompt's PATH.
set "TOOLKIT_BIN="
for /f "tokens=1,* delims==" %%A in (build-38k-next\CMakeCache.txt) do if "%%A"=="CUDAToolkit_BIN_DIR:PATH" set "TOOLKIT_BIN=%%B"
if defined TOOLKIT_BIN (
    for %%D in ("%TOOLKIT_BIN%" "%TOOLKIT_BIN%\x64") do (
        for %%L in ("%%~D\cublas64_*.dll" "%%~D\cublasLt64_*.dll") do (
            if exist "%%~fL" cmake -E copy_if_different "%%~fL" "build-38k-next\bin" || exit /b 1
        )
    )
)
build-38k-next\bin\llama-server.exe --version || exit /b 1
