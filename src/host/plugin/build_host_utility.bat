@echo off
rem build_host_utility.bat - plain cl.exe build of the eleventh host plugin
rem (KTGMC Kernel.cu utility filters: KRemoveGrainOCL, KRepairOCL, KMergeOCL,
rem KMergeLumaOCL, KMergeChromaOCL + the upstream-name aliases, all in ONE
rem AviSynth+ DLL) + its headless verification exe, using the verified MSVC
rem x64 recipe (same as build_host_edgelevel.bat / ... / build_host_super.bat).
rem Run from repo\src\host\plugin.
rem
rem Prereqs: Visual Studio C++ x64, AviSynth+ headers, OpenCL headers/lib.
rem Paths are auto-detected by build_env.bat; see docs/WINDOWS_BUILD.md.

setlocal enabledelayedexpansion

call "%~dp0build_env.bat"
if errorlevel 1 exit /b 1

if not exist "%OUTDIR%" mkdir "%OUTDIR%"

rem 1. embed the kernel source into the DLL (self-contained plugin; the same
rem    ktgmc_simple.cl the KTGMC motion plugins embed)
%PYTHON_CMD% "%~dp0embed_cl.py" "%ROOT%\src\opencl\ktgmc\kernels\ktgmc_simple.cl" "%OUTDIR%\ktgmc_simple_cl.h" ktgmc_simple_cl_src
if errorlevel 1 exit /b 1
copy /y "%OUTDIR%\ktgmc_simple_cl.h" "%~dp0ktgmc_simple_cl.h" >nul

rem 2. plugin DLL (autodetected by AviSynth+ via AvisynthPluginInit3)
cl /nologo /EHsc /MD /std:c++17 /W3 /LD ^
   ktgmc_utility_avs.cpp "%ROOT%\src\host\ocl_host.cpp" ^
   /I"%ROOT%\src\host" /I"%AVISYNTH_INC%" /I"%OPENCL_INC%" ^
   /Fe"%OUTDIR%\ktgmc_utility_avs.dll" ^
   /link /LIBPATH:"%OPENCL_LIB%" OpenCL.lib /OUT:"%OUTDIR%\ktgmc_utility_avs.dll"
if errorlevel 1 exit /b 1

rem 3. headless verification exe
cl /nologo /EHsc /MD /std:c++17 /W3 ^
   test_ktgmc_utility.cpp ^
   /I"%AVISYNTH_INC%" /I"%OPENCL_INC%" /I"%~dp0." ^
   /Fe"%OUTDIR%\test_ktgmc_utility.exe" ^
   /link /OUT:"%OUTDIR%\test_ktgmc_utility.exe"
if errorlevel 1 exit /b 1

echo.
echo build OK:
dir /b "%OUTDIR%\ktgmc_utility_avs.dll" "%OUTDIR%\test_ktgmc_utility.exe"
endlocal
