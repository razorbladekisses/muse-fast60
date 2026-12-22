@echo off
setlocal
if "%~1"=="" exit /b 2
set "SOURCE=%~f1"
set "CUDA_SRC=%SOURCE%\ggml\src\ggml-cuda"
if not exist "%CUDA_SRC%\muse-recent.cuh" exit /b 2
set "TMPBIN=%TEMP%\Muse-LC-%RANDOM%-%RANDOM%"
mkdir "%TMPBIN%" || exit /b 1
pushd "%TMPBIN%" || exit /b 1
python -B "%~dp0check_passes.py" || goto fail
python -B "%~dp0check_selector.py" || goto fail
python -B "%~dp0check_scoring.py" || goto fail
cl /nologo /EHsc /std:c++17 /O2 /I"%SOURCE%\src" "%~dp0test_terms.cpp" /Fe:test_terms.exe || goto fail
test_terms.exe || goto fail
cl /nologo /EHsc /std:c++17 /O2 /I"%SOURCE%\tools\server" "%~dp0test_question.cpp" /Fe:test_question.exe || goto fail
test_question.exe || goto fail
cl /nologo /EHsc /std:c++17 /O2 /arch:AVX2 /I"%CUDA_SRC%" "%~dp0cpu_test.cpp" /Fe:cpu_test.exe || goto fail
cpu_test.exe || goto fail
cl /nologo /EHsc /std:c++17 /O2 /I"%CUDA_SRC%" /I"%SOURCE%\ggml\include" "%~dp0test_recent.cpp" /Fe:test_recent.exe || goto fail
set "MUSE_LC_RECENT=512"
test_recent.exe || goto fail
popd
echo Tests passed. Build artifacts are in "%TMPBIN%".
exit /b 0
:fail
popd
exit /b 1
