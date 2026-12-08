# AviSynthOpenCLFilters

[![CI](https://github.com/trprkkk/AviSynthOpenCLFilters/actions/workflows/ci.yml/badge.svg)](https://github.com/trprkkk/AviSynthOpenCLFilters/actions/workflows/ci.yml)

[日本語版 README](README.ja.md)

Vendor-agnostic **OpenCL** re-implementations of video filters originally written
for **NVIDIA CUDA** in
[`rigaya/AviSynthCUDAFilters`](https://github.com/rigaya/AviSynthCUDAFilters)
(AviSynthNeo CUDA filters). The goal is to run the same algorithms on AMD,
Intel, Apple and CPU OpenCL devices, without requiring an NVIDIA GPU.

The porting style follows the OpenCL filters in
[`rigaya/QSVEnc`](https://github.com/rigaya/QSVEnc): one `.cl` kernel set per
stage plus a small host wrapper, with a scalar CPU mirror and an independent
Python golden for validation.

## Current status

- **172 OpenCL kernels** across five families.
- **33 verification runners** and **33 CPU mirrors**, wired into `make test`.
- `make test` passes in the current tree; `lint` reports **44 checks / 0 failures**
  and the inventory audit reports `audit: OK`.
- **11 Windows AviSynth+ host plugin DLLs** (7 KFM, 4 KTGMC).
- `ALG-VERIFIED` means a CPU mirror plus an independent Python golden agree;
  it is not by itself a claim that a kernel was executed on a device.
- Device evidence is external to this checkout (`rig/` next to the repository;
  see `docs/RIG_HANDOFF_BRINGUP.md` section 9).

| Family | Kernels | Status | Remaining caveats |
|---|---:|---|---|
| **KTGMC** | 51 | Core motion pipeline complete; KMSuper/KMAnalyse/KMCompensate/KMDegrain host plugins shipped | 16-bit KMDegrain is covered by the full P16 seam sweep; 20 of the 25 `Kernel.cu` utility filters and the diagnostic helpers are not host-wrapped (`docs/HOST_COVERAGE.md`) |
| **KFM** | 66 | KDeband, KEdgeLevel, KTemporalNR, MergeStatic, KNoiseClip, KDeblock and CombingAnalyze/DecombeUCF host plugins shipped | Host-only filters are listed with reasons in `docs/HOST_COVERAGE.md`; the 64-bit-accumulator kernels have a per-group-partials fallback for devices without 64-bit atomics |
| **KNNEDI3** | 6 | All 6 device kernels ported and ALG-VERIFIED | Integer pixels and float bits are compared exactly; only NaN payload bits are exempt |
| **AvsCUDA** | 43 | 18/18 device-kernel templates ported; 2 float Conditional reductions are RIG-COMPARED only | Sandbox goldens are bit-exact; the two device-side float reductions remain tolerance-based by design |
| **masktools** | 6 | 5/5 CUDA templates ported; the 16-bit LUT collapse is transcribed and pinned | The 16-bit multi-input paths are unreachable in the shipped upstream filter; the 14-bit documentation had a stale statement |
| **GRunT** | - | Vendored verbatim under `third_party/grunt/` | CPU-only AviSynth plugin; no CUDA equivalent |

`docs/RIG_HANDOFF_BRINGUP.md` is the detailed handoff document. The family
specifications (`docs/*_PORT_SPEC.md`) contain the per-kernel status and
verification records.

## What is implemented

### KTGMC

- 26 per-plane kernels in `src/opencl/ktgmc/kernels/ktgmc_simple.cl`.
- 24 motion/super-sampling kernels in `ktgmc_motion.cl`.
- The ordered block-search kernel in `ktgmc_search.cl`.
- Host plugins: `KMSuperOCL`, `KMAnalyseOCL`, `KMCompensateOCL`,
  `KMDegrain1OCL`, `KMDegrain2OCL`, plus the Kernel.cu utility wrappers
  `KRemoveGrainOCL`, `KRepairOCL`, `KMergeOCL`, `KMergeLumaOCL`,
  `KMergeChromaOCL` (upstream-name aliases included).

`KMDegrain` supports delta 1 and 2, matching the upstream shipped
instantiations. `batch > 1` and `partial` input are rejected explicitly.
`limit`/`limitC` follow the upstream CUDA behavior: they are parsed but not
applied. The 16-bit path is exercised by the verifier's full P16 sweep: the
zero-motion / zero-weight known answers plus every 8-bit host seam (invalid
MV, scene change, static pRef0, thSAD=1 zero-weight degrain, unusable far
slice), compared against an independent overlap model (upstream's unrounded
16-bit `>>11` tail included).

Five of the 25 utility filters in `upstream/KTGMC/Kernel.cu` ship as host
wrappers (`KRemoveGrain`, `KRepair`, `KMerge`, `KMergeLuma`, `KMergeChroma`
in `ktgmc_utility_avs.dll`). The remaining 20 (for example `KGaussResize`,
`KCopy`) have ported per-plane kernels in `ktgmc_simple.cl` but no AviSynth+
host wrappers. See `docs/HOST_COVERAGE.md`.

### KFM

Implemented kernels cover KDeband, KEdgeLevel, KTemporalNR, MergeStatic,
KNoiseClip, KDeblock, CombingAnalyze and the DecombeUCF reductions. The
KDeblock host pipeline includes the QP table, deblock accumulator, Bayer merge,
DrawText font and sharpen tail. The overlapping-tile accumulator race inherited
from upstream CUDA is resolved deterministically in the host by splitting the
dispatch; the kernel itself still assumes that ordered host dispatch.

Some upstream host-only functionality is deliberately not ported. The full
registration matrix and the reason for every exclusion are in
`docs/HOST_COVERAGE.md`; the plugin headers carry the implementation-level
notes.

### KNNEDI3

Six device kernels: pad/copy, prescreener and the predictor network. The
predictor kernel uses one runtime-parameterised kernel instead of 70 CUDA
template instantiations and reproduces the order-significant butterfly
reduction and `dev_expf` bit-twiddle.

### AvsCUDA

Merge, invert, bit-depth conversion, Conditional metrics and resizers. The two
float Conditional reductions are ported but deliberately remain
`RIG-COMPARED`, not `ALG-VERIFIED`, because their cross-work-group atomic
arrival order is undefined upstream too.

### masktools

Fill/copy and the LUT kernels. The port intentionally preserves an upstream
CUDA 16-bit indexing defect and pins it with dedicated tests; do not "fix" it
silently without closing the upstream-compatibility decision.

## Build and test

### CPU-only validation

No GPU or OpenCL ICD is required:

```sh
make test
```

This runs the 33 Python runners, the structural `.cl` lint and the inventory
audit. It requires `g++` and Python 3. Python 3.6 through 3.13 is supported by
the runners; 3.13 is recommended.

The test target uses LF shell scripts and CRLF `.bat` files (enforced by
`.gitattributes`). `make test` passes on Linux/WSL and in Git Bash when `make`
is available.

### Windows host plugins

The 10 plugin builds use `src/host/plugin/build_host_*.bat`. The shared
`src/host/plugin/build_env.bat` detects:

- Visual Studio 2019/2022/2026 through `vswhere.exe` and calls `vcvars64.bat`
- AviSynth+ headers via `AVISYNTH_SDK`, `AVISYNTH_INC`, a sibling `sdk`, or a
  repo-local `sdk`
- OpenCL headers and `OpenCL.lib` via `OPENCL_SDK`, `OPENCL_INC`,
  `OPENCL_LIB`, `SDKROOT`, `CUDA_PATH`, `OCL_ROOT`, `INTELOCLSDKROOT` or
  `AMDAPPSDKROOT`
- Python 3 via `PYTHON`, `py -3`, `python` or `python3`

See `docs/WINDOWS_BUILD.md` for the expected SDK layout and environment
variables. The scripts work from any current directory and do not contain
machine-specific paths.

### CMake and CTest

CMake covers the optional OpenCL harnesses, GRunT (Windows only), all 11 host
plugins (KEdgeLevel, KTemporalNR, KDeband, MergeStatic, KNoiseClip, KDeblock,
Analyze, KTGMC Super/Analyse/Compensate) and their headless verification
exes, plus the Python test suite. CTest registers the 33 runners, the
inventory audit, the optional OpenCL smoke test and (on POSIX) the bash-based
`.cl` lint. Host targets are device-required at run time, so they are built
but not registered as CTest cases. On Windows, run the lint through WSL/Git
Bash or `make test` rather than CTest.

### CI

`.github/workflows/ci.yml` runs both verification entry points on every push
to `main` and on pull requests:

- **Linux job**: `make test` (33 runners + lint + audit), then a CMake build
  with `pocl-opencl-icd` so CTest also runs the 34 Python tests, the audit,
  the lint and the `ktgmc_cl_smoke` OpenCL compile check on a second,
  unrelated OpenCL implementation.
- **Windows job**: full CMake build of all 11 host plugin DLLs and their
  verification exes against the AviSynth+ 3.7.3 headers and the Khronos
  OpenCL-SDK loader, then CTest. The runners expose no OpenCL platform, so
  the smoke test skips itself (exit 77, `SKIP_RETURN_CODE`); the host
  verification exes are built but not executed — device execution remains
  the rig's job (`docs/RIG_HANDOFF_BRINGUP.md`).

The embedded kernel headers are emitted as several adjacent raw-string
literals so the VS2022 19.44 toolset (16 KB single-literal limit) can build
the same plugins as VS2026; the batch scripts and CMake share
`src/host/plugin/embed_cl.py`.

## Layout

```text
docs/PORT_PLAN.md                 port strategy and kernel roadmap
docs/RIG_HANDOFF_BRINGUP.md       repo-wide bring-up handoff and device records
docs/HOST_CONTRACT.md             on-rig host runner contract
docs/MV_PORT_SPEC.md              KTGMC motion-engine model
docs/BLOCKSEARCH_MODEL.md         block-search host model
docs/KFM_PORT_SPEC.md             KFM family map
docs/HOST_COVERAGE.md             shipped vs out-of-scope host registrations
docs/AVSCUDA_PORT_SPEC.md         AvsCUDA family map
docs/MASKTOOLS_PORT_SPEC.md       masktools map and 16-bit LUT defect
docs/NNEDI3_PORT_SPEC.md          NNEDI3 map
docs/WINDOWS_BUILD.md             Windows Visual Studio/SDK build guide
src/opencl/*/kernels/             OpenCL kernel sources
src/host/plugin/                  AviSynth+ host plugins and build scripts
third_party/grunt/                vendored GRunT
sim/                              scalar CPU mirrors
python/                           independent Python goldens and runners
lint/                             structural OpenCL lint and inventory audit
```

## How validation works

`make test` runs two independent CPU implementations for each covered area:
a scalar C++ mirror in `sim/` and a Python golden in `python/`. The OpenCL
kernel is a transliteration of the CPU mirror. This catches arithmetic,
ordering, boundary and ABI mistakes without requiring a device.

For device validation, the repository provides host harnesses
(`src/host/run_opencl.cpp`, `src/host/run_avscuda_rig.cpp`) and the external
`rig/dev_*.py` scripts. The documented device runs used an NVIDIA RTX 2060
SUPER with OpenCL 3.0 reporting `-cl-std=CL1.2`; `cl_compile_all.py` reports
44/44 builds on that machine. A different device/driver still needs its own
compile and numeric verification.

## Known limitations

- **KTGMC diagnostic/convert filters**: `KMSuperCheck`, `KMAnalyzeCheck`,
  `KMAnalyzeCheck2`, `KMVReplaceWithMV`, `MVReplaceWithKMV` and
  `KMPartialSuper` are not ported; `partial` input is rejected.
- **KTGMC `Kernel.cu` utility filters**: `KRemoveGrain`/`KRepair`/`KMerge*`
  ship as host wrappers; the other 20 registrations such as
  `KVerticalCleaner`/`KGaussResize`/`KMakeDiff`/`KLogic`/`KCopy` have ported
  per-plane kernels but no host wrappers; use upstream CUDA KTGMC for them.
- **KFM host gaps**: the complete shipped/out-of-scope matrix is
  `docs/HOST_COVERAGE.md`. In short, `KAnalyzeStatic`, `KSwitchFlag`,
  `KFMSuperShow`, `KTelecine*`, `KDecombUCF*`, `KPatchCombe`/`KFMSwitch`,
  `KFMPad`, `KFMDecimate`/`AssumeDevice`, `ShowQP` and the
  `KFM.cpp` debug/analysis family are intentionally not registered.
- **64-bit atomics**: the three 64-bit-accumulator kernels of
  `kfm_decombeucf.cl` run as verbatim ulong-atomic kernels on devices with
  `cl_khr_int64_base_atomics` or OpenCL >= 2.0, and as per-group-partials
  fallbacks (host-side sum) elsewhere; the verifier requires bit-identical
  outputs from both paths, and `KFMOCL_U64_FORCE_FALLBACK=1` forces the
  fallback for that sweep.
- **KDeblock coverage**: the core golden covers `quality 0/1/2`; the default
  `quality=3` is not in the core golden, host-level sweeps cover 0/1/2/6, and
  merge covers 1..6. The QP constant mode is covered by the rig, not by the
  Python runner. The host now rejects `quality` outside 0..6.
- **masktools**: the 16-bit collapse is a faithful upstream bug; 16-bit
  multi-input LUTs are unreachable in the shipped filter, and the 14-bit wording
  in one historical note was imprecise.
- **`kt_plane_sad`**: the port uses all columns and integer atomic accumulation,
  while upstream uses `width >> 2` and float reduction. It is not currently
  wired into a production host.
- **kf_deblock race**: the kernel's overlapping accumulator stores are
  deterministic only with the host's split dispatch; a naive single launch can
  race, as in upstream CUDA.
- **Windows builds**: the plugins require Windows, MSVC, AviSynth+ headers,
  an OpenCL SDK/import library and Python 3. The build scripts do not download
  SDKs.

## Licensing

This repository is distributed as a whole under **GPL-2.0-or-later**; see
[`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).

- KTGMC, KNNEDI3, AvsCUDA and GRunT are GPL-2.0-or-later.
- KFM and masktools-derived code is MIT; the original MIT notice is retained in
  [`LICENSES/MIT.txt`](LICENSES/MIT.txt).
- `third_party/grunt` is vendored verbatim under GPL-2.0-or-later.
- The combined distribution is GPL-2.0-or-later. The MIT notices are retained
  for the MIT-derived portions.

The upstream `README.md` describes the GPL components as "GPL" without a
version. This repository uses GPL-2.0-or-later because the explicit GPL headers
in AvsCUDA, GRunT and the NNEDI3 source specify "version 2 of the License, or
(at your option) any later version". Redistributors must preserve the upstream
notices and comply with the GPL.
