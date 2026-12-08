# AviSynthOpenCLFilters

[![CI](https://github.com/trprkkk/AviSynthOpenCLFilters/actions/workflows/ci.yml/badge.svg)](https://github.com/trprkkk/AviSynthOpenCLFilters/actions/workflows/ci.yml)

[English README](README.md)

NVIDIA CUDA 向けに書かれた
[`rigaya/AviSynthCUDAFilters`](https://github.com/rigaya/AviSynthCUDAFilters)
（AviSynthNeo 用 CUDA フィルタ）を、AMD / Intel / Apple / CPU の OpenCL でも
動かせるように移植したリポジトリです。NVIDIA GPU は必須ではありません。

移植方針は [`rigaya/QSVEnc`](https://github.com/rigaya/QSVEnc) の OpenCL
フィルタと同じで、ステージごとの `.cl` カーネルと小さなホストラッパー、
CPU ミラー、独立した Python golden で構成しています。

## 現在の状態

- OpenCL カーネル **169 個**（5ファミリ）
- 検証ランナー **33 本**、CPU ミラー **33 本**。`make test` に接続済み
- `make test` は現行ツリーで成功。lint は **44 checks / 0 failures**、
  inventory audit は `audit: OK`
- Windows AviSynth+ ホストプラグイン DLL **11 個**（KFM 7、KTGMC 4）
- `ALG-VERIFIED` は「CPU ミラーと独立 Python golden が一致した」という意味で、
  それ自体は実機で実行済みという証明ではありません
- 実機検証の証拠はこのリポジトリの外（隣接する `rig/`）にあります。
  `docs/RIG_HANDOFF_BRINGUP.md` の §9 を参照してください

| ファミリ | カーネル数 | 状態 | 残っている注意点 |
|---|---:|---|---|
| **KTGMC** | 51 | コア motion パイプライン完成。KMSuper/KMAnalyse/KMCompensate/KMDegrain ホストプラグインを同梱 | 16-bit KMDegrain は P16 フル seam sweep で検証済み。`Kernel.cu` のユーティリティ 25 個のうち 20 個と診断ヘルパはホスト未登録（`docs/HOST_COVERAGE.md`） |
| **KFM** | 66 | KDeband, KEdgeLevel, KTemporalNR, MergeStatic, KNoiseClip, KDeblock, CombingAnalyze/DecombeUCF のホストプラグインを同梱 | 未登録ホストの完全な一覧と理由は `docs/HOST_COVERAGE.md`。64-bit 累積カーネルには 64-bit atomic 非対応デバイス向けフォールバックあり |
| **KNNEDI3** | 6 | 6/6 カーネルを移植し ALG-VERIFIED | 整数ピクセルと float bit を厳密比較（NaN payload のみ除外） |
| **AvsCUDA** | 43 | 18/18 テンプレートを移植。2 個の float Conditional は RIG-COMPARED のみ | sandbox golden は bit-exact。実機側の float reduction 2 個のみ設計上許容誤差 |
| **masktools** | 6 | 5/5 CUDA テンプレートを移植。16-bit LUT collapse を意図的に再現 | 16-bit 多入力 LUT は上流の出荷フィルタでは到達不能。14-bit の古い記述に誤りがあった |
| **GRunT** | - | `third_party/grunt/` に verbatim で同梱 | CPU 専用 AviSynth プラグイン。CUDA 版は存在しない |

詳細な引き継ぎは `docs/RIG_HANDOFF_BRINGUP.md`、ファミリ別の仕様は
`docs/*_PORT_SPEC.md` を参照してください。

## 実装状況

### KTGMC

- `ktgmc_simple.cl`: 26 個の per-plane カーネル
- `ktgmc_motion.cl`: 24 個の motion / super-sampling カーネル
- `ktgmc_search.cl`: 順序付きブロックサーチカーネル
- ホストプラグイン: `KMSuperOCL`, `KMAnalyseOCL`, `KMCompensateOCL`,
  `KMDegrain1OCL`, `KMDegrain2OCL`、および Kernel.cu ユーティリティの
  `KRemoveGrainOCL`, `KRepairOCL`, `KMergeOCL`, `KMergeLumaOCL`,
  `KMergeChromaOCL`（上流名エイリアス付き）

`KMDegrain` は上流の出荷実装に合わせて delta 1/2 のみ対応します。
`batch > 1` と `partial` 入力は明示的に拒否します。`limit` / `limitC` は
上流 CUDA と同じく解析のみで適用しません。16-bit 経路は、検証器の P16
フル sweep（zero-motion / zero-weight の既知解に加え、8-bit の全ホスト
シーム: 無効 MV、scene change、static pRef0、thSAD=1 の zero-weight
degrain、使用不能な far スライス）で、上流の丸めなし 16-bit `>>11` tail
まで含む独立オーバーラップモデルと比較しています。

`upstream/KTGMC/Kernel.cu` の 25 個のユーティリティフィルタのうち、
`KRemoveGrain`、`KRepair`、`KMerge`、`KMergeLuma`、`KMergeChroma` は
`ktgmc_utility_avs.dll` として同梱しています。残り 20 個
（`KGaussResize`、`KCopy` など）は per-plane カーネル移植済みですが
AviSynth+ ホストラッパー未同梱です。`docs/HOST_COVERAGE.md` を参照。

### KFM

KDeband、KEdgeLevel、KTemporalNR、MergeStatic、KNoiseClip、KDeblock、
CombingAnalyze、DecombeUCF の低減カーネルを実装しています。KDeblock の
ホスト側は QP テーブル、deblock accumulator、Bayer merge、DrawText フォント、
sharpen tail まで含みます。上流 CUDA 由来のオーバーラップタイル競合は、
ホスト側の分割 dispatch で決定的にしています。カーネル単体を単一 launch で
使うと競合し得ます。

一部の上流ホスト専用フィルタは意図的に未移植です。全登録の一覧と除外理由は
`docs/HOST_COVERAGE.md` に、実装レベルの詳細はプラグインヘッダに記載しています。

### KNNEDI3

pad/copy、prescreener、predictor network の 6 カーネル。predictor は 70 個の
CUDA テンプレートを 1 個の実行時パラメータカーネルにまとめ、順序依存の
butterfly reduction と `dev_expf` の bit-twiddle を再現しています。

### AvsCUDA

Merge、Invert、Bit-depth conversion、Conditional metrics、Resizer。
2 個の float Conditional reduction は、work-group 間の atomic 到着順が上流でも
未定義であるため、意図的に `RIG-COMPARED` のままにしています。

### masktools

Fill/copy と LUT カーネル。上流 CUDA の 16-bit インデックス不具合を意図的に
保持し、専用テストで固定しています。上流互換性の判断を閉じる前に、勝手に
「修正」しないでください。

## ビルドとテスト

### CPU のみの検証

GPU / OpenCL ICD は不要です。

```sh
make test
```

33 本の Python ランナー、`.cl` の構造 lint、inventory audit を実行します。
`g++` と Python 3 が必要です。Python 3.6〜3.13 で動作確認しており、
3.13 を推奨します。

`.gitattributes` により、シェルスクリプトは LF、Windows バッチは CRLF に
固定しています。Linux/WSL と Git Bash の両方で `make test` が通る状態です。

### Windows ホストプラグイン

11 個のプラグインビルドは `src/host/plugin/build_host_*.bat` を使います。
共通の `src/host/plugin/build_env.bat` が以下を自動検出します。

- Visual Studio 2019/2022/2026 を `vswhere.exe` で検出し、`vcvars64.bat` を実行
- AviSynth+ ヘッダを `AVISYNTH_SDK`、`AVISYNTH_INC`、隣接 `sdk`、
  リポジトリ内 `sdk` から検出
- OpenCL ヘッダと `OpenCL.lib` を `OPENCL_SDK`、`OPENCL_INC`、`OPENCL_LIB`、
  `SDKROOT`、`CUDA_PATH`、`OCL_ROOT`、`INTELOCLSDKROOT`、`AMDAPPSDKROOT`
  から検出
- Python 3 を `PYTHON`、`py -3`、`python`、`python3` から検出

SDK の期待レイアウトと環境変数は `docs/WINDOWS_BUILD.md` を参照してください。
スクリプトはどのカレントディレクトリからでも実行でき、作者環境の絶対パスは
含みません。

### CMake / CTest

CMake は OpenCL ホストハーネス、GRunT（Windows のみ）、全 11 ホストプラグイン
（KEdgeLevel、KTemporalNR、KDeband、MergeStatic、KNoiseClip、KDeblock、
Analyze、KTGMC Super/Analyse/Compensate）と各検証 exe、Python テストを
対象にしています。CTest には 33 ランナー、inventory audit、任意の OpenCL
smoke test、POSIX では bash ベースの `.cl` lint が登録されます。ホスト
プラグインは実行時にデバイスが必要なため、ビルドのみで CTest には登録しません。
Windows では lint を CTest ではなく WSL/Git Bash か `make test` で実行して
ください。

### CI

`.github/workflows/ci.yml` が `main` への push と pull request のたびに、
両方の検証入口を実行します。

- **Linux ジョブ**: `make test`（33 ランナー + lint + audit）の後、
  `pocl-opencl-icd` で CMake ビルドを行い、CTest で 34 個の Python テスト、
  audit、lint に加え、`ktgmc_cl_smoke` の OpenCL コンパイル確認を別系統の
  OpenCL 実装（PoCL）で実行します。
- **Windows ジョブ**: AviSynth+ 3.7.3 ヘッダと Khronos OpenCL-SDK の
  ローダーを使って全 11 ホストプラグイン DLL と検証 exe をフルビルドし、
  CTest を実行します。ランナーには OpenCL プラットフォームが無いため
  smoke test は自己スキップ（終了コード 77、`SKIP_RETURN_CODE`）し、ホスト
  検証 exe はビルドのみ実行しません。デバイス実行は従来どおり rig の役割
  です（`docs/RIG_HANDOFF_BRINGUP.md`）。

埋め込みカーネルヘッダは複数の隣接 raw string literal に分割され、VS2022
19.44 ツールセット（単一リテラル 16 KB 制限）でも VS2026 と同じプラグインを
ビルドできます。バッチと CMake は `src/host/plugin/embed_cl.py` を共有します。

## 構成

```text
docs/PORT_PLAN.md                 移植方針とカーネルロードマップ
docs/RIG_HANDOFF_BRINGUP.md       実機検証を含む引き継ぎ
docs/HOST_CONTRACT.md             実機ホストランナーの契約
docs/MV_PORT_SPEC.md              KTGMC motion engine のモデル
docs/BLOCKSEARCH_MODEL.md         ブロックサーチのホストモデル
docs/KFM_PORT_SPEC.md             KFM ファミリの仕様
docs/HOST_COVERAGE.md             同梱済み／対象外ホスト登録の一覧
docs/AVSCUDA_PORT_SPEC.md         AvsCUDA ファミリの仕様
docs/MASKTOOLS_PORT_SPEC.md       masktools と 16-bit LUT 不具合
docs/NNEDI3_PORT_SPEC.md          NNEDI3 の仕様
docs/WINDOWS_BUILD.md             Windows の VS/SDK ビルド手順
src/opencl/*/kernels/             OpenCL カーネル
src/host/plugin/                  AviSynth+ ホストプラグインとビルドスクリプト
third_party/grunt/                同梱 GRunT
sim/                              C++ CPU ミラー
python/                           独立 Python golden とランナー
lint/                             OpenCL 構造 lint と inventory audit
```

## 検証の仕組み

`make test` は、対象領域ごとに 2 つの独立した CPU 実装を実行します。
`sim/` のスカラー C++ ミラーと `python/` の Python golden です。OpenCL
カーネルは CPU ミラーを忠実に移したものです。これにより、GPU なしで演算、
順序、境界、ABI の誤りを検出します。

実機検証用には `src/host/run_opencl.cpp`、`src/host/run_avscuda_rig.cpp` と、
外部の `rig/dev_*.py` があります。記録されている実機実行は NVIDIA RTX 2060
SUPER、OpenCL 3.0 報告・`-cl-std=CL1.2` で、`cl_compile_all.py` は 44/44
ビルド成功でした。別のデバイス/ドライバでは、その環境での再コンパイルと
数値検証が必要です。

## 既知の制約

- **KTGMC 診断・変換系**: `KMSuperCheck`、`KMAnalyzeCheck`、
  `KMAnalyzeCheck2`、`KMVReplaceWithMV`、`MVReplaceWithKMV`、
  `KMPartialSuper` は未移植。`partial` 入力は拒否。
- **KTGMC `Kernel.cu` ユーティリティ**: `KRemoveGrain`/`KRepair`/
  `KGaussResize`/`KCopy` など 20 個は per-plane カーネル移植済み
  だがホストラッパー未同梱（`KRemoveGrain`/`KRepair`/`KMerge*` は同梱済み）。
  上流 CUDA KTGMC を使用。
- **KFM ホスト側の未実装**: 完全な一覧は `docs/HOST_COVERAGE.md`。
  `KAnalyzeStatic`、`KSwitchFlag`、`KFMSuperShow`、`KTelecine*`、
  `KDecombUCF*`、`KPatchCombe`/`KFMSwitch`、`KFMPad`、
  `KFMDecimate`/`AssumeDevice`、`ShowQP`、
  `KFM.cpp` のデバッグ／解析系は意図的に未登録。
- **64-bit atomic**: `kfm_decombeucf.cl` の 64-bit 累積 3 カーネルは、
  `cl_khr_int64_base_atomics` または OpenCL 2.0 以上のデバイスでは上流そのままの
  ulong atomic カーネルで動作し、それ以外では work-group ごとの部分和＋ホスト側
  合計のフォールバックで動作します。検証器は両経路の出力が bit 一致することを
  要求し、`KFMOCL_U64_FORCE_FALLBACK=1` で対応デバイスでもフォールバックを
  強制できます。
- **KDeblock の検証範囲**: core golden は `quality 0/1/2`。デフォルトの
  `quality=3` は core golden に含まれず、ホスト側 sweep は 0/1/2/6、merge は
  1..6。QP 定数モードは rig のみ。ホストは `quality` が 0..6 の外なら拒否する。
- **masktools**: 16-bit collapse は上流の不具合を忠実に再現。16-bit 多入力 LUT は
  出荷フィルタでは到達不能。14-bit の記述は過去のものが不正確。
- **`kt_plane_sad`**: 移植版は全列と整数 atomic 加算。上流は `width >> 2` と
  float reduction。現在の本番ホストには未接続。
- **`kf_deblock` 競合**: カーネルのオーバーラップ accumulator store は、
  ホストの分割 dispatch でのみ決定的。単純な単一 launch は上流 CUDA と同様に
  競合し得る。
- **Windows ビルド**: Windows、MSVC、AviSynth+ ヘッダ、OpenCL SDK/import lib、
  Python 3 が必要。SDK の自動ダウンロードは行わない。

## ライセンス

このリポジトリ全体は **GPL-2.0-or-later** で配布します。
[`LICENSE`](LICENSE) と [`NOTICE`](NOTICE) を参照してください。

- KTGMC、KNNEDI3、AvsCUDA、GRunT は GPL-2.0-or-later
- KFM と masktools 由来のコードは MIT。MIT 表示は
  [`LICENSES/MIT.txt`](LICENSES/MIT.txt) に保持
- `third_party/grunt` は GPL-2.0-or-later で verbatim 同梱
- 結合配布物全体は GPL-2.0-or-later。MIT 部分の表示は保持

上流 `README.md` は GPL のバージョンを明記していません。このリポジトリは、
AvsCUDA、GRunT、NNEDI3 のソースヘッダに明示された「version 2 or later」に
合わせて GPL-2.0-or-later を採用しています。再配布時は上流の著作権表示と
GPL の条件を保持してください。
