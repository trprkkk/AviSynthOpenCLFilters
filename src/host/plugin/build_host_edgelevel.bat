@echo off
rem build_host_edgelevel.bat — plain cl.exe build of the first host plugin
rem (KEdgeLevelOCL AviSynth+ DLL) + its headless verification exe, using the
rem verified MSVC x64 recipe. Run from repo\src\host\plugin.
rem
rem Prereqs: Visual Studio C++ x64, AviSynth+ headers, OpenCL headers/lib.
rem Paths are auto-detected by build_env.bat; see docs/WINDOWS_BUILD.md.

setlocal enabledelayedexpansion

call "%~dp0build_env.bat"
if errorlevel 1 exit /b 1

if not exist "%OUTDIR%" mkdir "%OUTDIR%"

rem 1. embed the kernel source into the DLL (self-contained plugin)
%PYTHON_CMD% "%~dp0embed_cl.py" "%ROOT%\src\opencl\kfm\kernels\kfm_edgelevel.cl" "%OUTDIR%\kfm_edgelevel_cl.h" kfm_edgelevel_cl_src
if errorlevel 1 exit /b 1
copy /y "%OUTDIR%\kfm_edgelevel_cl.h" "%~dp0kfm_edgelevel_cl.h" >nul

rem 2. plugin DLL (autodetected by AviSynth+ via AvisynthPluginInit3)
cl /nologo /EHsc /MD /std:c++17 /W3 /LD ^
   kfm_edgelevel_avs.cpp "%ROOT%\src\host\ocl_host.cpp" ^
   /I"%ROOT%\src\host" /I"%AVISYNTH_INC%" /I"%OPENCL_INC%" ^
   /Fe"%OUTDIR%\kfm_edgelevel_avs.dll" ^
   /link /LIBPATH:"%OPENCL_LIB%" OpenCL.lib /OUT:"%OUTDIR%\kfm_edgelevel_avs.dll"
if errorlevel 1 exit /b 1

rem 3. headless verification exe
cl /nologo /EHsc /MD /std:c++17 /W3 ^
   test_kfm_edgelevel.cpp ^
   /I"%AVISYNTH_INC%" /I"%OPENCL_INC%" ^
   /Fe"%OUTDIR%\test_kfm_edgelevel.exe" ^
   /link /OUT:"%OUTDIR%\test_kfm_edgelevel.exe"
if errorlevel 1 exit /b 1

echo.
echo build OK:
dir /b "%OUTDIR%\kfm_edgelevel_avs.dll" "%OUTDIR%\test_kfm_edgelevel.exe"
endlocal
