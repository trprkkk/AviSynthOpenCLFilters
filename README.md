# AviSynthOpenCLFilters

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

- **169 OpenCL kernels** across five families.
- **33 verification runners** and **33 CPU mirrors**, wired into `make test`.
- `make test` passes in the current tree; `lint` reports **44 checks / 0 failures**
  and the inventory audit reports `audit: OK`.
- **10 Windows AviSynth+ host plugin DLLs** (7 KFM, 3 KTGMC).
- `ALG-VERIFIED` means a CPU mirror plus an independent Python golden agree;
  it is not by itself a claim that a kernel was executed on a device.
- Device evidence is external to this checkout (`rig/` next to the repository;
  see `docs/RIG_HANDOFF_BRINGUP.md` section 9).

| Family | Kernels | Status | Remaining caveats |
|---|---:|---|---|
| **KTGMC** | 51 | Core motion pipeline complete; KMSuper/KMAnalyse/KMCompensate/KMDegrain host plugins shipped | 16-bit KMDegrain is implemented but not covered by the headless verifier; diagnostic/convert helpers such as `KMSuperCheck` are not ported |
| **KFM** | 63 | KDeband, KEdgeLevel, KTemporalNR, MergeStatic, KNoiseClip, KDeblock and CombingAnalyze/DecombeUCF host plugins shipped | Some host-only filters (`KAnalyzeStatic`, `KSwitchFlag`, `KFMSuperShow`, `KTelecine*`, `KDecombUCF*`, `QPClip`/`ShowQP`/`FrameType`) are intentionally not assembled/registered |
| **KNNEDI3** | 6 | All 6 device kernels ported and ALG-VERIFIED | The compute runner's integer-pixel comparison is weaker than its float-bit comparison; see Known limitations |
| **AvsCUDA** | 43 | 18/18 device-kernel templates ported; 2 float Conditional reductions are RIG-COMPARED only | Some float goldens use tolerances rather than bit-exact comparison; see Known limitations |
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
  `KMDegrain1OCL`, `KMDegrain2OCL`.

`KMDegrain` supports delta 1 and 2, matching the upstream shipped
instantiations. `batch > 1` and `partial` input are rejected explicitly.
`limit`/`limitC` follow the upstream CUDA behavior: they are parsed but not
applied. The 16-bit path is implemented; the verifier is 8-bit only.

### KFM

Implemented kernels cover KDeband, KEdgeLevel, KTemporalNR, MergeStatic,
KNoiseClip, KDeblock, CombingAnalyze and the DecombeUCF reductions. The
KDeblock host pipeline includes the QP table, deblock accumulator, Bayer merge,
DrawText font and sharpen tail. The overlapping-tile accumulator race inherited
from upstream CUDA is resolved deterministically in the host by splitting the
dispatch; the kernel itself still assumes that ordered host dispatch.

Some upstream host-only functionality is deliberately not ported. The reasons
are documented in the plugin headers and `docs/KFM_PORT_SPEC.md`.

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

CMake covers the optional OpenCL harnesses, GRunT (Windows only), the first
five KFM host plugins (KEdgeLevel, KTemporalNR, KDeband, MergeStatic,
KNoiseClip), and the Python test suite. CTest registers the 33 runners, the
inventory audit, the lint test and the optional OpenCL smoke test. It does not
currently build the KDeblock, Analyze or KTGMC host plugins; use the batch
scripts for those.

## Layout

```text
docs/PORT_PLAN.md                 port strategy and kernel roadmap
docs/RIG_HANDOFF_BRINGUP.md       repo-wide bring-up handoff and device records
docs/HOST_CONTRACT.md             on-rig host runner contract
docs/MV_PORT_SPEC.md              KTGMC motion-engine model
docs/BLOCKSEARCH_MODEL.md         block-search host model
docs/KFM_PORT_SPEC.md             KFM family map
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

- **KMDegrain 16-bit**: implemented in the kernels, but the headless verifier
  only exercises 8-bit (`NI3` in the plugin header).
- **KTGMC diagnostic/convert filters**: `KMSuperCheck`, `KMAnalyzeCheck`,
  `KMAnalyzeCheck2`, `KMVReplaceWithMV`, `MVReplaceWithKMV` and
  `KMPartialSuper` are not ported; `partial` input is rejected.
- **KFM host gaps**: `KAnalyzeStatic`, `KSwitchFlag`, `KFMSuperShow`,
  `KTelecine*`, `KDecombUCF*` and `QPClip`/`ShowQP`/`FrameType` are not
  registered; see the plugin headers.
- **KDeblock coverage**: the core golden covers `quality 0/1/2`; the default
  `quality=3` is not in the core golden, host-level sweeps cover 0/1/2/6, and
  merge covers 1..6. The QP constant mode is covered by the rig, not by the
  Python runner. The host now rejects `quality` outside 0..6.
- **NNEDI3 test strength**: `run_nnedi3_compute.py` compares integer pixel
  values as float bit patterns, so those particular comparisons are effectively
  vacuous; the pre-rounding float check remains, but uses a relative tolerance.
- **AvsCUDA float claims**: some float paths use tolerances (for example
  merge 1e-6, resample 1e-4, `from_float` +/-1) while the specs sometimes call
  them bit-exact. Integer paths remain exact.
- **masktools**: the 16-bit collapse is a faithful upstream bug; 16-bit
  multi-input LUTs are unreachable in the shipped filter, and the 14-bit wording
  in one historical note was imprecise.
- **KTGMC int3 ABI**: the host uses 16-byte `int3` staging plus repacking, not
  the packed 12-byte layout described by the older `HOST_CONTRACT.md` section
  6.1. `kt_calc_all_sad` is the packed exception.
- **`kt_plane_sad`**: the port uses all columns and integer atomic accumulation,
  while upstream uses `width >> 2` and float reduction. It is not currently
  wired into a production host.
- **kf_deblock race**: the kernel's overlapping accumulator stores are
  deterministic only with the host's split dispatch; a naive single launch can
  race, as in upstream CUDA.
- **CMake coverage**: only the first five KFM plugins and GRunT are CMake
  targets; the other host plugins use the Windows batch scripts.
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
