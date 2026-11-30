@echo off
rem build_host_analyse.bat — plain cl.exe build of the NINTH host plugin
rem (KMAnalyseOCL AviSynth+ DLL) + its headless verification exe.  Run from
rem repo\src\host\plugin.
rem
rem This plugin embeds TWO .cl units (ktgmc_motion.cl: prepare/global-MV/interp/
rem calc_all_sad kernels; ktgmc_search.cl: the ordered-column block-search
rem kernel), so the embed step runs twice.  NOTE: build_host_analyze.bat (no
rem "se") is the SEVENTH plugin (KFM analyze) — different file.
rem
rem Prereqs: Visual Studio C++ x64, AviSynth+ headers, OpenCL headers/lib.
rem Paths are auto-detected by build_env.bat; see docs/WINDOWS_BUILD.md.

setlocal enabledelayedexpansion

call "%~dp0build_env.bat"
if errorlevel 1 exit /b 1

if not exist "%OUTDIR%" mkdir "%OUTDIR%"

cd /d "%~dp0"

rem 1. embed the two kernel sources into the DLL
%PYTHON_CMD% "%~dp0embed_cl.py" "%ROOT%\src\opencl\ktgmc\kernels\ktgmc_motion.cl" "%OUTDIR%\ktgmc_motion_cl.h" ktgmc_motion_cl_src
if errorlevel 1 exit /b 1
%PYTHON_CMD% "%~dp0embed_cl.py" "%ROOT%\src\opencl\ktgmc\kernels\ktgmc_search.cl" "%OUTDIR%\ktgmc_search_cl.h" ktgmc_search_cl_src
if errorlevel 1 exit /b 1
copy /y "%OUTDIR%\ktgmc_motion_cl.h" "%~dp0ktgmc_motion_cl.h" >nul
copy /y "%OUTDIR%\ktgmc_search_cl.h" "%~dp0ktgmc_search_cl.h" >nul

rem 2. the KMAnalyseOCL plugin DLL
cl /nologo /EHsc /MD /std:c++17 /W3 /LD ^
   ktgmc_analyse_avs.cpp "%ROOT%\src\host\ocl_host.cpp" ^
   /I"%ROOT%\src\host" /I"%AVISYNTH_INC%" /I"%OPENCL_INC%" ^
   /Fe"%OUTDIR%\ktgmc_analyse_avs.dll" ^
   /link /LIBPATH:"%OPENCL_LIB%" OpenCL.lib /OUT:"%OUTDIR%\ktgmc_analyse_avs.dll"
if errorlevel 1 exit /b 1

rem 3. headless verification exe
cl /nologo /EHsc /MD /std:c++17 /W3 ^
   test_ktgmc_analyse.cpp ^
   /I"%AVISYNTH_INC%" /I"%OPENCL_INC%" ^
   /Fe"%OUTDIR%\test_ktgmc_analyse.exe" ^
   /link /OUT:"%OUTDIR%\test_ktgmc_analyse.exe"
if errorlevel 1 exit /b 1

echo.
echo build OK:
dir /b "%OUTDIR%\ktgmc_analyse_avs.dll" "%OUTDIR%\test_ktgmc_analyse.exe"
endlocal
