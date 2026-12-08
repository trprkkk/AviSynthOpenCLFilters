# Host plugin coverage

This page records which upstream AviSynth+ registrations are shipped by the
OpenCL port and which are intentionally out of scope. Kernel coverage is
separate: `docs/KFM_PORT_SPEC.md` and `docs/MV_PORT_SPEC.md` list the device
kernels, and the inventory audit counts them. `ALG-VERIFIED` never implies a
host filter exists; it only means the mirror and golden agree.

The rule used here: a missing host filter is acceptable when its pipeline is
debug-only, depends on an upstream data format this repository does not port,
is a convenience pass-through that production scripts do not need, or belongs
to a standalone upstream filter family outside the shipped host surface.
The last case is a deliberate scope decision, not a claim that the kernels
are missing: the `Kernel.cu` utility family is kernel-ported, five of its
members ship as host wrappers, and the rest are listed below. None of the
exclusions hides an unported kernel that the shipped plugins could call.

## KTGMC (`upstream/KTGMC/MV.cpp`, `AddFuncMV`)

| Upstream function | Status | Notes |
|---|---|---|
| `KMSuper` | Shipped | `KMSuperOCL` + upstream-name alias |
| `KMAnalyse` | Shipped | `KMAnalyseOCL` + alias |
| `KMCompensate` | Shipped | `KMCompensateOCL` + alias |
| `KMDegrain1`, `KMDegrain2` | Shipped | `KMDegrain1OCL`/`KMDegrain2OCL` + aliases |
| `KMPartialSuper` | Out of scope | Needs the upstream `partial` super-frame contract; `KMAnalyse` rejects `partial` input explicitly |
| `KMSuperCheck`, `KMAnalyzeCheck`, `KMAnalyzeCheck2` | Out of scope | Diagnostic visualisers; they do no production pixel work and have no device kernels of their own |
| `KMVReplaceWithMV`, `MVReplaceWithKMV` | Out of scope | MV-clip remapping helpers; the shipped motion pipeline does not consume their magic-key wrapper |

## KTGMC (`upstream/KTGMC/Kernel.cu`, 25 utility filters)

`ktgmc_simple.cl` contains the per-plane kernels behind these registrations
and they are ALG-VERIFIED. The eleventh host plugin (`ktgmc_utility_avs.dll`)
ships five of them with their upstream signatures verbatim:
`KRemoveGrain`, `KRepair`, `KMerge`, `KMergeLuma`, `KMergeChroma`.

The remaining 20 are out of scope as host wrappers:

| Group | Upstream functions | Status |
|---|---|---|
| Bob / temporal | `KTGMC_Bob`, `KBinomialTemporalSoften` | Out of scope (kernels ported) |
| Spatial | `KVerticalCleaner`, `KGaussResize`, `KInpandVerticalX2`, `KExpandVerticalX2` | Out of scope (kernels ported) |
| Masktools-style | `KMakeDiff`, `KAddDiff`, `KLogic` | Out of scope (kernels ported) |
| KTGMC helpers | `KTGMC_BobShimmerFixesMerge`, `KTGMC_VResharpen`, `KTGMC_Resharpen`, `KTGMC_LimitOverSharpen`, `KTGMC_ToFullRange`, `KTGMC_TweakSearchClip`, `KTGMC_LosslessProc`, `KTGMC_ErrorAdjust` | Out of scope (kernels ported) |
| Weave / copy | `KDoubleWeave`, `KWeave`, `KCopy` | Out of scope (kernels ported) |

These are standalone utility filters, not stages of the shipped motion
chain. Their kernels are ready for a future host wrapper; no unported kernel
is hidden here.

## KFM (`upstream/KFM/*.cu`, per-file `AddFunc*`)

| Upstream function | Status | Notes |
|---|---|---|
| `KTemporalNR`, `KDeband`, `KEdgeLevel` | Shipped | `*OCL` + upstream-name aliases; `sample` is the upstream KDeband name |
| `KDeblock` | Shipped | `KDeblockOCL` + alias; core golden covers `quality` 0/1/2, host sweeps 0/1/2/6 |
| `QPClip` | Shipped | Host-only 2x2 `MAGIC_KEY` Y8 carrier by `kfm_deblock_avs.dll` (props copied verbatim, `QPClipInfo` in VideoInfo); no device work. `KDeblock` reads the QP frame props directly |
| `ShowQP` | Out of scope | Debug QP-table viewer; `kf_scale_qp` exists but the filter is frame assembly + DrawText fallbacks |
| `FrameType` | Shipped | Run-time environment function by `kfm_deblock_avs.dll` (`current_frame` + `FrameType` prop), not a clip filter |
| `KTemporalDiff`, `KMergeStatic` | Shipped | `*OCL` + aliases |
| `KAnalyzeStatic` | Out of scope | Kernels are ported; five of seven host stages are shifted-buffer halo writers whose assembly is deferred (see the MergeStatic plugin header) |
| `KFMSuper`, `KCleanSuper`, `KPreCycleAnalyze`, `KPreCycleAnalyzeShow` | Shipped | `*OCL` + aliases |
| `KContainsCombe`, `KCombeMask`, `KRemoveCombe` | Shipped | `*OCL` + aliases |
| `KFMSuperShow` | Out of scope | Debug visualiser; its only device work is the shared `kf_max_extend_blocks_h/v` |
| `KTelecine`, `KTelecineSuper` | Out of scope | Require the unported `KFMKernel.cu` `fmclip` result-record format plus CycleAnalyzeInfo plumbing |
| `KSwitchFlag` | Out of scope | Upstream host dims bug makes the flag's lower half undefined and reads past the combe plane (documented in the Analyze plugin header) |
| `KCFieldDiff`, `KCFrameDiffDup`, `KNoiseClip`, `KAnalyzeNoise` | Shipped | `*OCL` + aliases |
| `KDecombUCFParam`, `KDecombUCF`, `KDecombUCF24`, `KDecombUCF60Flag`, `KDecombUCF60` | Out of scope | Pure multi-clip decision machinery over `NoiseResult` frames and magic-key VideoInfo; zero device kernels; `KDecombUCF24` additionally needs `fmclip` |
| `KPatchCombe`, `KFMSwitch` | Out of scope | Consume `KFMKernel.cu` `KFMResult` `fmclip` records; `KPatchCombe` also needs the 24/30/60-fps clip matrix |
| `KFMPad` | Out of scope | Whole-frame mirror pad; its kernels are ported and verified, but the only shipped consumer would be the out-of-scope `KAnalyzeStatic` `[pad]` input, so no shipped filter needs it |
| `KFMDecimate`, `AssumeDevice` | Out of scope | Frame-index remapping by props / device tagging; no pixels touched |
| `KShowStatic`, `KFMCycleAnalyze`, `Print`, `KFMDumpFM` | Out of scope | KFM.cpp debug/analysis family; `KFMCycleAnalyze`/`KFMDumpFM` consume the same unported `fmclip` format |

## Consequences for scripts

- Scripts that only use the shipped production chain (KFM deblock/deband/
  edge/temporal/merge/combing/decombe analysis, or the KTGMC
  super/analyse/compensate/degrain chain) run without changes under the
  upstream names.
- Scripts that call a listed debug/utility filter must keep using upstream
  CUDA KFM for that filter. There is no silent fallback.
- `partial` MV input, KFM `fmclip` producers, and `KDecombUCF*` sequencing are
  explicit stop points; they are not "not yet tested" features.

## Verification

The shipped host DLLs have headless verification exes built by
`src/host/plugin/build_host_*.bat` and by the CMake targets. The exes check
registration, aliases, frame readability and the known-answer host seams.
Device execution is tracked outside the repository under `rig/`; see
`docs/RIG_HANDOFF_BRINGUP.md` section 9.
