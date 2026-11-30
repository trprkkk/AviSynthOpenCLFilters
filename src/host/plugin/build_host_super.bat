@echo off
rem build_host_super.bat — plain cl.exe build of the eighth host plugin
rem (KMSuperOCL AviSynth+ DLL) + its headless verification exe.  Run from
rem repo\src\host\plugin.
rem
rem This plugin embeds TWO .cl units (ktgmc_simple.cl for the Wiener "sharp"
rem kernels, ktgmc_motion.cl for the copy_pad / fused RB2B reduce kernels), so
rem the embed step runs twice.
rem
rem Prereqs: Visual Studio C++ x64, AviSynth+ headers, OpenCL headers/lib.
rem Paths are auto-detected by build_env.bat; see docs/WINDOWS_BUILD.md.

setlocal enabledelayedexpansion

call "%~dp0build_env.bat"
if errorlevel 1 exit /b 1

if not exist "%OUTDIR%" mkdir "%OUTDIR%"

cd /d "%~dp0"

rem 1. embed the two kernel sources into the DLL
%PYTHON_CMD% "%~dp0embed_cl.py" "%ROOT%\src\opencl\ktgmc\kernels\ktgmc_simple.cl" "%OUTDIR%\ktgmc_simple_cl.h" ktgmc_simple_cl_src
if errorlevel 1 exit /b 1
%PYTHON_CMD% "%~dp0embed_cl.py" "%ROOT%\src\opencl\ktgmc\kernels\ktgmc_motion.cl" "%OUTDIR%\ktgmc_motion_cl.h" ktgmc_motion_cl_src
if errorlevel 1 exit /b 1
copy /y "%OUTDIR%\ktgmc_simple_cl.h" "%~dp0ktgmc_simple_cl.h" >nul
copy /y "%OUTDIR%\ktgmc_motion_cl.h" "%~dp0ktgmc_motion_cl.h" >nul

rem 2. plugin DLL
cl /nologo /EHsc /MD /std:c++17 /W3 /LD ^
   ktgmc_super_avs.cpp "%ROOT%\src\host\ocl_host.cpp" ^
   /I"%ROOT%\src\host" /I"%AVISYNTH_INC%" /I"%OPENCL_INC%" ^
   /Fe"%OUTDIR%\ktgmc_super_avs.dll" ^
   /link /LIBPATH:"%OPENCL_LIB%" OpenCL.lib /OUT:"%OUTDIR%\ktgmc_super_avs.dll"
if errorlevel 1 exit /b 1

rem 3. headless verification exe
cl /nologo /EHsc /MD /std:c++17 /W3 ^
   test_ktgmc_super.cpp ^
   /I"%AVISYNTH_INC%" /I"%OPENCL_INC%" ^
   /Fe"%OUTDIR%\test_ktgmc_super.exe" ^
   /link /OUT:"%OUTDIR%\test_ktgmc_super.exe"
if errorlevel 1 exit /b 1

echo.
echo build OK:
dir /b "%OUTDIR%\ktgmc_super_avs.dll" "%OUTDIR%\test_ktgmc_super.exe"
endlocal
