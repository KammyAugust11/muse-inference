@echo off
rem Copyright (c) Meta Platforms, Inc. and affiliates.
rem SPDX-License-Identifier: Apache-2.0
rem
rem Build muse-inference from source on Windows (CUDA) and install it into the
rem active Python environment. Administrator rights are not needed.
rem
rem Before running:
rem   - Visual Studio 2022 with "Desktop development with C++"
rem   - CUDA Toolkit 13.2 (CUDA_PATH or CUDA_HOME names its folder)
rem   - Git, and Python 3.11 or newer (a virtual environment is recommended)
rem   - Clone the repository into a short path without spaces, e.g. C:\src\muse-inference
setlocal

cd /d "%~dp0.."
if errorlevel 1 goto :failed

rem The build scripts read and write UTF-8 sources.
set "PYTHONUTF8=1"

rem Keep the build tree short: Windows limits paths to 260 characters.
if not defined MUSE_INFERENCE_BUILD_CACHE set "MUSE_INFERENCE_BUILD_CACHE=C:\mi-build"

rem The build needs PyTorch 2.15.0 built for CUDA 13.2. PyPI only has the CPU build
rem for Windows, so pip also looks at PyTorch's own package index.
if not defined PIP_EXTRA_INDEX_URL set "PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cu132"

set "MUSE_PYTHON=python"
where python >nul 2>nul
if errorlevel 1 set "MUSE_PYTHON=py -3"

where git >nul 2>nul
if errorlevel 1 (
    echo [ERROR] git was not found. Install Git for Windows and open a new command prompt.
    goto :failed
)

%MUSE_PYTHON% --version >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python was not found. Install Python 3.11 or newer.
    goto :failed
)

if not defined CUDA_HOME if not defined CUDA_PATH (
    echo [ERROR] CUDA_PATH is not set. Install CUDA Toolkit 13.2 and open a new command prompt.
    goto :failed
)

echo Source folder : %CD%
echo Build folder  : %MUSE_INFERENCE_BUILD_CACHE%
set "MUSE_CUDA=%CUDA_PATH%"
if defined CUDA_HOME set "MUSE_CUDA=%CUDA_HOME%"
echo CUDA toolkit  : %MUSE_CUDA%
echo.
echo The first build downloads the ExecuTorch sources and can take a long time.
echo.

%MUSE_PYTHON% -m pip install -v .
if errorlevel 1 goto :failed

echo.
echo [OK] muse-inference was built and installed.
echo Start the server with:  %MUSE_PYTHON% -m muse_inference serve --model ^<path to a Windows .pte^>
endlocal
exit /b 0

:failed
echo.
echo [ERROR] The build did not finish. Read the messages above.
endlocal
exit /b 1
