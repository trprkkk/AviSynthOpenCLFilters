# Windows host-plugin builds

The files `src/host/plugin/build_host_*.bat` build the AviSynth+ plugin DLLs and
their headless verification executables. They are Windows-only because the
plugins load AviSynth+ and use the MSVC/OpenCL toolchain.

## Prerequisites

- Windows 10/11 x64
- Visual Studio 2019, 2022 or 2026 with the **Desktop development with C++**
  workload and the x64 toolchain
- AviSynth+ headers (`avisynth.h`)
- OpenCL headers (`CL/cl.h`) and an x64 import library (`OpenCL.lib`)
- Python 3 (the scripts use `py -3`, `python`, or `python3`)

The scripts call `build_env.bat`, which finds Visual Studio with
`vswhere.exe` and initializes the x64 compiler environment through
`vcvars64.bat`. The Visual Studio installation directory is not hard-coded.

## SDK discovery

`build_env.bat` checks these locations in order:

1. Explicit environment variables:
   - `AVISYNTH_SDK` (contains `avisynth.h` or `include\avisynth.h`)
   - `AVISYNTH_INC` (directory containing `avisynth.h` directly)
   - `OPENCL_SDK` (contains `include\CL\cl.h` and `lib\x64\OpenCL.lib`)
   - `OPENCL_INC` / `OPENCL_LIB` (individual include/lib directories)
   - `SDKROOT` (legacy combined bundle)
2. A sibling `sdk` directory next to the repository, e.g.
   `Q:\work\AviSynthOpenCLFilters\sdk`
3. A repo-local `sdk` directory
4. Common CUDA / OpenCL SDK locations:
   `CUDA_PATH`, `OCL_ROOT`, `INTELOCLSDKROOT`, `AMDAPPSDKROOT`

The combined SDK layout expected by the scripts is:

```text
sdk/
  avisynth.h
  avs/
    config.h
    ...
  opencl/
    include/
      CL/
        cl.h
    lib/
      x64/
        OpenCL.lib
```

If your AviSynth+ headers live in a different tree, set `AVISYNTH_SDK` to the
directory containing `avisynth.h` (or its `include` directory). If your OpenCL
SDK has a different layout, set `OPENCL_INC` and `OPENCL_LIB` explicitly.

## Build

From any working directory:

```bat
cd path\to\repo\src\host\plugin
build_host_edgelevel.bat
build_host_deblock.bat
...
```

`build_env.bat` changes the working directory to the plugin directory, so the
scripts can also be invoked by absolute path from another directory.

To use a custom compiler environment:

```bat
set VCVARS=C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat
```

To use custom SDK locations:

```bat
set AVISYNTH_SDK=C:\SDKs\AviSynthPlus\include
set OPENCL_SDK=C:\SDKs\OpenCL
```

To use a specific Python:

```bat
set PYTHON=C:\Python313\python.exe
```

## Verification

Each script writes its plugin and test executable to
`src\host\plugin\build_host\`. Run the `test_*.exe` produced by the script to
execute the headless verification.

## Notes

- The `.bat` scripts are Windows/MSVC-specific. Linux builds should use the
  CMake targets where available; CMake currently covers the first five KFM host
  plugins, not the newer KTGMC/KDeblock/Analyze plugins.
- The scripts do not download or vendor the AviSynth+ or OpenCL SDKs. They must
  be installed separately or provided through the environment variables above.
- If `OpenCL.lib` is missing, set `OPENCL_LIB` to the directory containing it;
  the script reports the missing path instead of failing with a raw linker error.
