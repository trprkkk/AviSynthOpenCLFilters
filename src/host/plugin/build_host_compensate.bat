@echo off
rem build_host_compensate.bat — plain cl.exe build of the TENTH host plugin
rem (KMCompensateOCL / KMDegrain1OCL / KMDegrain2OCL AviSynth+ DLLs) + its
rem headless verification exe.  Run from repo\src\host\plugin.
rem
rem This plugin embeds ONE .cl unit (ktgmc_motion.cl: load_mv_batch,
rem prepare_degrain/compensate, degrain_patch, overlap_out, scene_change
rem kernels).
rem
rem Prereqs: Visual Studio C++ x64, AviSynth+ headers, OpenCL headers/lib.
rem Paths are auto-detected by build_env.bat; see docs/WINDOWS_BUILD.md.

setlocal enabledelayedexpansion

call "%~dp0build_env.bat"
if errorlevel 1 exit /b 1

if not exist "%OUTDIR%" mkdir "%OUTDIR%"

cd /d "%~dp0"

rem 1. embed the kernel source into the DLL
%PYTHON_CMD% "%~dp0embed_cl.py" "%ROOT%\src\opencl\ktgmc\kernels\ktgmc_motion.cl" "%OUTDIR%\ktgmc_motion_cl.h" ktgmc_motion_cl_src
if errorlevel 1 exit /b 1
copy /y "%OUTDIR%\ktgmc_motion_cl.h" "%~dp0ktgmc_motion_cl.h" >nul

rem 2. rebuild the super plugin (KMAnalyseOCL consumes its SUPER_FRAME)
cl /nologo /EHsc /MD /std:c++17 /W3 /LD ^
   ktgmc_super_avs.cpp "%ROOT%\src\host\ocl_host.cpp" ^
   /I"%ROOT%\src\host" /I"%AVISYNTH_INC%" /I"%OPENCL_INC%" ^
   /Fe"%OUTDIR%\ktgmc_super_avs.dll" ^
   /link /LIBPATH:"%OPENCL_LIB%" OpenCL.lib /OUT:"%OUTDIR%\ktgmc_super_avs.dll"
if errorlevel 1 exit /b 1

rem 3. rebuild the analyse plugin (KMCompensateOCL consumes its MV_FRAME)
cl /nologo /EHsc /MD /std:c++17 /W3 /LD ^
   ktgmc_analyse_avs.cpp "%ROOT%\src\host\ocl_host.cpp" ^
   /I"%ROOT%\src\host" /I"%AVISYNTH_INC%" /I"%OPENCL_INC%" ^
   /Fe"%OUTDIR%\ktgmc_analyse_avs.dll" ^
   /link /LIBPATH:"%OPENCL_LIB%" OpenCL.lib /OUT:"%OUTDIR%\ktgmc_analyse_avs.dll"
if errorlevel 1 exit /b 1

rem 4. the compensate/degrain plugin DLL
cl /nologo /EHsc /MD /std:c++17 /W3 /LD ^
   ktgmc_compensate_avs.cpp "%ROOT%\src\host\ocl_host.cpp" ^
   /I"%ROOT%\src\host" /I"%AVISYNTH_INC%" /I"%OPENCL_INC%" ^
   /Fe"%OUTDIR%\ktgmc_compensate_avs.dll" ^
   /link /LIBPATH:"%OPENCL_LIB%" OpenCL.lib /OUT:"%OUTDIR%\ktgmc_compensate_avs.dll"
if errorlevel 1 exit /b 1

rem 5. headless verification exe
cl /nologo /EHsc /MD /std:c++17 /W3 ^
   test_ktgmc_compensate.cpp ^
   /I"%AVISYNTH_INC%" /I"%OPENCL_INC%" ^
   /Fe"%OUTDIR%\test_ktgmc_compensate.exe" ^
   /link /OUT:"%OUTDIR%\test_ktgmc_compensate.exe"
if errorlevel 1 exit /b 1

echo.
echo build OK:
dir /b "%OUTDIR%\ktgmc_compensate_avs.dll" "%OUTDIR%\test_ktgmc_compensate.exe"
endlocal
