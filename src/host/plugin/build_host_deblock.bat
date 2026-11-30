@echo off
rem build_host_deblock.bat — plain cl.exe build of the sixth host plugin
rem (KDeblockOCL AviSynth+ DLL, KFM/Deblock.cu port) + its headless
rem verification exe, using the verified MSVC x64 recipe (same as
rem build_host_edgelevel.bat / build_host_temporalnr.bat / build_host_deband.bat /
rem build_host_mergestatic.bat / build_host_noiseclip.bat). Run from
rem repo\src\host\plugin.
rem
rem Prereqs: Visual Studio C++ x64, AviSynth+ headers, OpenCL headers/lib.
rem Paths are auto-detected by build_env.bat; see docs/WINDOWS_BUILD.md.

setlocal enabledelayedexpansion

call "%~dp0build_env.bat"
if errorlevel 1 exit /b 1

if not exist "%OUTDIR%" mkdir "%OUTDIR%"

rem 1. embed the kernel source into the DLL (self-contained plugin)
%PYTHON_CMD% "%~dp0embed_cl.py" "%ROOT%\src\opencl\kfm\kernels\kfm_deblock.cl" "%OUTDIR%\kfm_deblock_cl.h" kfm_deblock_cl_src
if errorlevel 1 exit /b 1
copy /y "%OUTDIR%\kfm_deblock_cl.h" "%~dp0kfm_deblock_cl.h" >nul

rem 2. plugin DLL (autodetected by AviSynth+ via AvisynthPluginInit3)
cl /nologo /EHsc /MD /std:c++17 /W3 /LD ^
   kfm_deblock_avs.cpp "%ROOT%\src\host\ocl_host.cpp" ^
   /I"%ROOT%\src\host" /I"%AVISYNTH_INC%" /I"%OPENCL_INC%" ^
   /Fe"%OUTDIR%\kfm_deblock_avs.dll" ^
   /link /LIBPATH:"%OPENCL_LIB%" OpenCL.lib /OUT:"%OUTDIR%\kfm_deblock_avs.dll"
if errorlevel 1 exit /b 1

rem 3. headless verification exe
cl /nologo /EHsc /MD /std:c++17 /W3 ^
   test_kfm_deblock.cpp ^
   /I"%AVISYNTH_INC%" /I"%OPENCL_INC%" /I"%~dp0." ^
   /Fe"%OUTDIR%\test_kfm_deblock.exe" ^
   /link /OUT:"%OUTDIR%\test_kfm_deblock.exe"
if errorlevel 1 exit /b 1

echo.
echo build OK:
dir /b "%OUTDIR%\kfm_deblock_avs.dll" "%OUTDIR%\test_kfm_deblock.exe"
endlocal
