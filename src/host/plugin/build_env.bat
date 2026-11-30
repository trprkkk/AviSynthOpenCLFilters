@echo off
rem build_env.bat - shared environment for build_host_*.bat.
rem Call this after `setlocal` from the plugin directory.
rem
rem Optional environment overrides:
rem   VCVARS=...\vcvars64.bat
rem   AVISYNTH_SDK=...   (dir containing avisynth.h or include\avisynth.h)
rem   OPENCL_SDK=...     (dir containing include\CL\cl.h and lib\x64\OpenCL.lib)
rem   OPENCL_INC=...     (dir containing CL\cl.h)
rem   OPENCL_LIB=...     (dir containing OpenCL.lib)
rem   SDKROOT=...        (legacy bundle: avisynth.h + opencl\include + opencl\lib\x64)
rem   PYTHON=...         (python.exe or a command such as py -3)
rem
rem If those are not set, this script searches the workspace sibling `sdk`
rem directory, the repo-local `sdk` directory, vswhere/Visual Studio, Python
rem launchers, and common CUDA/OpenCL SDK locations.

set "PLUGIN_DIR=%~dp0"
set "ROOT=%~dp0..\..\.."
for %%I in ("%ROOT%") do set "ROOT=%%~fI"
set "OUTDIR=%~dp0build_host"
cd /d "%~dp0"

rem ---------------------------------------------------------------------------
rem Visual Studio C++ x64 environment
rem ---------------------------------------------------------------------------
if defined VCVARS goto :vcvars

set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" set "VSWHERE=%ProgramFiles%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" goto :fallback_vs

for /f "usebackq tokens=*" %%I in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSINSTALL=%%I"
if not defined VSINSTALL goto :fallback_vs
set "VCVARS=%VSINSTALL%\VC\Auxiliary\Build\vcvars64.bat"
goto :vcvars

:fallback_vs
for %%D in (
  "%ProgramFiles%\Microsoft Visual Studio\18\Community"
  "%ProgramFiles%\Microsoft Visual Studio\18\Professional"
  "%ProgramFiles%\Microsoft Visual Studio\18\Enterprise"
  "%ProgramFiles%\Microsoft Visual Studio\17\Community"
  "%ProgramFiles%\Microsoft Visual Studio\17\Professional"
  "%ProgramFiles%\Microsoft Visual Studio\17\Enterprise"
  "%ProgramFiles%\Microsoft Visual Studio\16\Community"
  "%ProgramFiles%\Microsoft Visual Studio\16\Professional"
  "%ProgramFiles%\Microsoft Visual Studio\16\Enterprise"
  "%ProgramFiles(x86)%\Microsoft Visual Studio\2019\Community"
  "%ProgramFiles(x86)%\Microsoft Visual Studio\2019\Professional"
  "%ProgramFiles(x86)%\Microsoft Visual Studio\2019\Enterprise"
  "%ProgramFiles(x86)%\Microsoft Visual Studio\2019\BuildTools"
) do (
  if not defined VCVARS if exist "%%~D\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%%~D\VC\Auxiliary\Build\vcvars64.bat"
)
if not defined VCVARS (
  echo [build_env] Visual Studio C++ x64 toolchain not found.
  echo [build_env] Set VCVARS to the full path of vcvars64.bat.
  exit /b 1
)

:vcvars
if not exist "%VCVARS%" (
  echo [build_env] vcvars64.bat not found: "%VCVARS%"
  exit /b 1
)
call "%VCVARS%"
if errorlevel 1 (
  echo [build_env] vcvars64.bat failed: "%VCVARS%"
  exit /b 1
)
where cl >nul 2>nul
if errorlevel 1 (
  echo [build_env] cl.exe is not on PATH after vcvars64.bat.
  exit /b 1
)

rem ---------------------------------------------------------------------------
rem SDK discovery
rem ---------------------------------------------------------------------------
if not defined SDKROOT if exist "%ROOT%\..\sdk\avisynth.h" for %%I in ("%ROOT%\..\sdk") do set "SDKROOT=%%~fI"
if not defined SDKROOT if exist "%ROOT%\sdk\avisynth.h" for %%I in ("%ROOT%\sdk") do set "SDKROOT=%%~fI"

if not defined AVISYNTH_INC if defined AVISYNTH_SDK if exist "%AVISYNTH_SDK%\avisynth.h" set "AVISYNTH_INC=%AVISYNTH_SDK%"
if not defined AVISYNTH_INC if defined AVISYNTH_SDK if exist "%AVISYNTH_SDK%\include\avisynth.h" set "AVISYNTH_INC=%AVISYNTH_SDK%\include"
if not defined AVISYNTH_INC if defined SDKROOT if exist "%SDKROOT%\avisynth.h" set "AVISYNTH_INC=%SDKROOT%"
if not defined AVISYNTH_INC if defined SDKROOT if exist "%SDKROOT%\include\avisynth.h" set "AVISYNTH_INC=%SDKROOT%\include"
if not defined AVISYNTH_INC (
  echo [build_env] avisynth.h not found.
  echo [build_env] Set AVISYNTH_SDK, or place avisynth.h under a sibling `sdk` directory.
  exit /b 1
)
if not exist "%AVISYNTH_INC%\avs\config.h" (
  echo [build_env] AviSynth+ include tree incomplete: missing avs\config.h under "%AVISYNTH_INC%".
  echo [build_env] Point AVISYNTH_SDK at the directory containing both avisynth.h and avs\.
  exit /b 1
)

if not defined OPENCL_INC if defined OPENCL_SDK if exist "%OPENCL_SDK%\include\CL\cl.h" set "OPENCL_INC=%OPENCL_SDK%\include"
if not defined OPENCL_INC if defined OPENCL_SDK if exist "%OPENCL_SDK%\CL\cl.h" set "OPENCL_INC=%OPENCL_SDK%"
if not defined OPENCL_LIB if defined OPENCL_SDK if exist "%OPENCL_SDK%\lib\x64\OpenCL.lib" set "OPENCL_LIB=%OPENCL_SDK%\lib\x64"
if not defined OPENCL_LIB if defined OPENCL_SDK if exist "%OPENCL_SDK%\lib\OpenCL.lib" set "OPENCL_LIB=%OPENCL_SDK%\lib"

if not defined OPENCL_INC if defined SDKROOT if exist "%SDKROOT%\opencl\include\CL\cl.h" set "OPENCL_INC=%SDKROOT%\opencl\include"
if not defined OPENCL_LIB if defined SDKROOT if exist "%SDKROOT%\opencl\lib\x64\OpenCL.lib" set "OPENCL_LIB=%SDKROOT%\opencl\lib\x64"

if not defined OPENCL_INC if defined CUDA_PATH if exist "%CUDA_PATH%\include\CL\cl.h" set "OPENCL_INC=%CUDA_PATH%\include"
if not defined OPENCL_LIB if defined CUDA_PATH if exist "%CUDA_PATH%\lib\x64\OpenCL.lib" set "OPENCL_LIB=%CUDA_PATH%\lib\x64"
if not defined OPENCL_INC if defined OCL_ROOT if exist "%OCL_ROOT%\include\CL\cl.h" set "OPENCL_INC=%OCL_ROOT%\include"
if not defined OPENCL_LIB if defined OCL_ROOT if exist "%OCL_ROOT%\lib\x64\OpenCL.lib" set "OPENCL_LIB=%OCL_ROOT%\lib\x64"
if not defined OPENCL_INC if defined INTELOCLSDKROOT if exist "%INTELOCLSDKROOT%\include\CL\cl.h" set "OPENCL_INC=%INTELOCLSDKROOT%\include"
if not defined OPENCL_LIB if defined INTELOCLSDKROOT if exist "%INTELOCLSDKROOT%\lib\x64\OpenCL.lib" set "OPENCL_LIB=%INTELOCLSDKROOT%\lib\x64"
if not defined OPENCL_INC if defined AMDAPPSDKROOT if exist "%AMDAPPSDKROOT%\include\CL\cl.h" set "OPENCL_INC=%AMDAPPSDKROOT%\include"
if not defined OPENCL_LIB if defined AMDAPPSDKROOT if exist "%AMDAPPSDKROOT%\lib\x86_64\OpenCL.lib" set "OPENCL_LIB=%AMDAPPSDKROOT%\lib\x86_64"

if not defined OPENCL_INC (
  echo [build_env] CL/cl.h not found.
  echo [build_env] Set OPENCL_SDK or OPENCL_INC.
  exit /b 1
)
if not defined OPENCL_LIB (
  echo [build_env] OpenCL.lib not found.
  echo [build_env] Set OPENCL_SDK or OPENCL_LIB to the directory containing OpenCL.lib.
  exit /b 1
)

rem ---------------------------------------------------------------------------
rem Python 3
rem ---------------------------------------------------------------------------
if defined PYTHON (
  set "PYTHON_CMD=%PYTHON%"
  goto :python_ok
)
where py >nul 2>nul
if not errorlevel 1 (
  set "PYTHON_CMD=py -3"
  goto :python_ok
)
where python >nul 2>nul
if not errorlevel 1 (
  set "PYTHON_CMD=python"
  goto :python_ok
)
where python3 >nul 2>nul
if not errorlevel 1 (
  set "PYTHON_CMD=python3"
  goto :python_ok
)
echo [build_env] Python 3 not found. Set PYTHON=python.exe.
exit /b 1

:python_ok
echo [build_env] vcvars: %VCVARS%
echo [build_env] AviSynth include: %AVISYNTH_INC%
echo [build_env] OpenCL include:  %OPENCL_INC%
echo [build_env] OpenCL lib:      %OPENCL_LIB%
echo [build_env] Python:         %PYTHON_CMD%
exit /b 0
