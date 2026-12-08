// ktgmc_utility_avs.cpp — AviSynth+ host plugin for the OpenCL port of the
// KTGMC Kernel.cu utility filters (upstream: rigaya/AviSynthCUDAFilters
// KTGMC/Kernel.cu, GPL).
//
// This DLL wraps the per-plane utility kernels that already live in
// src/opencl/ktgmc/kernels/ktgmc_simple.cl (ALG-VERIFIED via
// python/run_validation.py) for five of the 25 upstream registrations:
//
//   KRemoveGrain / KRepair / KMerge / KMergeLuma / KMergeChroma
//
// The remaining Kernel.cu registrations (bob/temporal/spatial helpers, weave
// and copy family) stay out of scope; see docs/HOST_COVERAGE.md.
//
// Upstream contracts (Kernel.cu AddFuncKernel + the per-filter classes):
//
//   KRemoveGrain "c[mode]i[modeU]i[modeV]i"   defaults mode=2, modeU=mode,
//                modeV=modeU; accepted per plane: -1 (plane left untouched),
//                0 (copy), 1..4 (clamp(s, a[n-1], a[8-n]) over the sorted 8
//                neighbours), 11/12 ([1 2 1] horizontal then vertical
//                (a+b*2+c+8)>>4), 20 (9-pixel average (sum+4)/9).  Interior
//                pixels only; border pixels are copied unchanged for 1..20.
//   KRepair     "cc[mode]i[modeU]i[modeV]i"   same defaults; accepted per
//                plane: -1, 0 (copies the SRC plane), 1..4 (clamp over the
//                sorted 9-element set built from the reference 3x3 with the
//                centre replaced by the source pixel).  Borders from src.
//   KMerge/KMergeLuma/KMergeChroma "cc[weight]f"  weight default 0.5;
//                plane triples (3,3,3)/(3,1,1)/(1,3,3): mode 3 = merge
//                dst = (a*invweight + b*weight + 16384) >> 15 with
//                weight = (int)(weight*32767.0f), invweight = 32767-weight,
//                mode 1 = plane left untouched.
//   Pixel formats: 8/16-bit integer only (upstream throws for anything
//   else); no frame props are copied; output planes the upstream leaves
//   untouched (-1 / merge mode 1) stay uninitialised here too.
//
// Documented deviations from the upstream host code (none change any pixel
// for the supported parameter space):
//   1. An explicit same-geometry check for KRepair/KMerge (upstream indexes
//      the second clip with the first clip's dims and would read out of
//      bounds on mismatched inputs).
//   2. Upstream launches U+V together when both chroma modes are processed
//      and the chroma pitches match (uvSameProc); the port dispatches each
//      plane separately — same pixels, more launches.
//   3. Planar YUV input is required (the upstream kernels would break on
//      packed formats the same way; the family is YUV-only in practice).
//
// The plugin is a plain DLL exporting AvisynthPluginInit3 (no import lib);
// it validates autoload + registration in test_ktgmc_utility.cpp.
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "avisynth.h"
#include "../ocl_host.h"
#include "ktgmc_simple_cl.h"  // GENERATED from src/opencl/ktgmc/kernels/ktgmc_simple.cl

namespace {

using oclhost::Buffer;
using oclhost::Context;
using oclhost::Program;

// One plain plane: a w*h device image, pitch == width (host plugin plane
// discipline shared with the KNoiseClipOCL precedent).
struct Plane {
    Buffer buf;
    int w = 0, h = 0, px = 1;
    size_t bytes() const { return (size_t)w * h * px; }
    void alloc(Context& ctx, int w_, int h_, int px_) {
        w = w_; h = h_; px = px_;
        buf = Buffer(ctx, bytes(), /*zero=*/false);
    }
    cl_mem mem() const { return buf.mem(); }
};

void copyFromFrame(const uint8_t* srcp, int srcPitch, int rowsize, int height, uint8_t* dst) {
    for (int y = 0; y < height; ++y)
        memcpy(dst + (size_t)y * rowsize, srcp + (size_t)y * srcPitch, rowsize);
}

void copyToFrame(const uint8_t* srcp, int srcPitch, int rowsize, int height, uint8_t* dstp,
                 int dstPitch) {
    for (int y = 0; y < height; ++y)
        memcpy(dstp + (size_t)y * dstPitch, srcp + (size_t)y * srcPitch, rowsize);
}

Context& sharedContext() {
    static Context ctx;  // thread-safe magic static; one device/queue per process
    return ctx;
}

std::mutex& queueMutex() {
    static std::mutex mtx;  // one shared in-order queue for the whole DLL
    return mtx;
}

// ---------------------------------------------------------------------------
// KRemoveGrain + KRepair: one class, per-plane mode dispatch.  repair=false
// selects the RemoveGrain neighbourhoods (src-only 3x3, modes 1..4/11/12/20),
// repair=true the reference-clip 3x3 with the source centre (modes 1..4).
// ---------------------------------------------------------------------------
class KRgRepairOCL : public GenericVideoFilter {
public:
    PClip clip2_;                    // reference clip (KRepair only)
    int modeY_, modeU_, modeV_;
    int logUVx_, logUVy_;
    bool repair_;
    const char* tag_;                // "[KRemoveGrain]" / "[KRepair]"

    // device planes (per-call scratch; the filter is stateless)
    Plane srcY_, srcU_, srcV_;
    Plane refY_, refU_, refV_;
    Plane dstY_, dstU_, dstV_;
    std::vector<uint8_t> stageY_, stageUV_;

    Program& program() {
        return oclhost::ProgramRegistry::instance().get(
            sharedContext(), "ktgmc_simple", ktgmc_simple_cl_src,
            vi.ComponentSize());
    }

    static void validateMode(int m, bool repair, const char* tag,
                             IScriptEnvironment* env) {
        bool ok;
        if (repair)
            ok = (m == -1 || m == 0 || (m >= 1 && m <= 4));
        else
            ok = (m == -1 || m == 0 || (m >= 1 && m <= 4) ||
                  m == 11 || m == 12 || m == 20);
        if (!ok)
            env->ThrowError("%s Unsupported mode %d", tag, m);
    }

    KRgRepairOCL(PClip src, PClip ref, int mode, int modeU, int modeV,
                 bool repair, const char* tag, IScriptEnvironment* env_)
        : GenericVideoFilter(src), clip2_(ref), modeY_(mode), modeU_(modeU),
          modeV_(modeV), logUVx_(vi.GetPlaneWidthSubsampling(PLANAR_U)),
          logUVy_(vi.GetPlaneHeightSubsampling(PLANAR_U)), repair_(repair),
          tag_(tag) {
        if (!vi.IsPlanar() || !vi.IsYUV() || vi.IsYUVA())
            env_->ThrowError("%s: planar YUV input required", tag_);
        validateMode(modeY_, repair_, tag_, env_);
        validateMode(modeU_, repair_, tag_, env_);
        validateMode(modeV_, repair_, tag_, env_);
        if (vi.ComponentSize() != 1 && vi.ComponentSize() != 2)
            env_->ThrowError("%s Unsupported pixel format", tag_);
        if (clip2_) {
            const VideoInfo vi2 = clip2_->GetVideoInfo();
            if (vi.width != vi2.width || vi.height != vi2.height ||
                vi.pixel_type != vi2.pixel_type)
                env_->ThrowError("%s: src and reference clip must match "
                                 "(upstream reads the reference with the "
                                 "source geometry)", tag_);
        }

        try {
            Context& ctx = sharedContext();
            const int w = vi.width, h = vi.height;
            const int wUV = w >> logUVx_, hUV = h >> logUVy_;
            const int px = vi.ComponentSize();
            srcY_.alloc(ctx, w, h, px);
            dstY_.alloc(ctx, w, h, px);
            srcU_.alloc(ctx, wUV, hUV, px);
            dstU_.alloc(ctx, wUV, hUV, px);
            srcV_.alloc(ctx, wUV, hUV, px);
            dstV_.alloc(ctx, wUV, hUV, px);
            if (repair_) {
                refY_.alloc(ctx, w, h, px);
                refU_.alloc(ctx, wUV, hUV, px);
                refV_.alloc(ctx, wUV, hUV, px);
            }
            stageY_.resize((size_t)w * h * px);
            stageUV_.resize((size_t)wUV * hUV * px);
            program();  // build the instantiation up front (HOST_CONTRACT §1)
        } catch (const std::exception& e) {
            env_->ThrowError("%s OpenCL init failed: %s", tag_, e.what());
        }
    }

    PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment* env_) {
        try {
            return GetFrameT(n, env_);
        } catch (const std::exception& e) {
            env_->ThrowError("%s %s", tag_, e.what());
        }
        return PVideoFrame();
    }

    int __stdcall SetCacheHints(int cachehints, int frame_range) {
        if (cachehints == CACHE_GET_MTMODE) return MT_NICE_FILTER;
        return 0;
    }

private:
    PVideoFrame GetFrameT(int n, IScriptEnvironment* env_) {
        const int w = vi.width, h = vi.height;
        const int wUV = w >> logUVx_, hUV = h >> logUVy_;
        const int px = vi.ComponentSize();
        const int rowsizeY = w * px, rowsizeUV = wUV * px;

        std::lock_guard<std::mutex> lock(queueMutex());
        Context& ctx = sharedContext();
        Program& prog = program();

        PVideoFrame srcFrame = child->GetFrame(n, env_);
        PVideoFrame refFrame = repair_ ? clip2_->GetFrame(n, env_) : nullptr;
        PVideoFrame dstFrame = env_->NewVideoFrame(vi);

        struct PlaneJob {
            int plane;            // PLANAR_Y/U/V
            int mode;
            Plane* src; Plane* ref; Plane* dst;
            int pw, ph, rowsize;
            std::vector<uint8_t>* stage;
        };
        PlaneJob jobs[3] = {
            { PLANAR_Y, modeY_, &srcY_, &refY_, &dstY_, w, h, rowsizeY, &stageY_ },
            { PLANAR_U, modeU_, &srcU_, &refU_, &dstU_, wUV, hUV, rowsizeUV, &stageUV_ },
            { PLANAR_V, modeV_, &srcV_, &refV_, &dstV_, wUV, hUV, rowsizeUV, &stageUV_ },
        };

        for (PlaneJob& j : jobs) {
            if (j.mode == -1) continue;         // plane left untouched
            if (j.mode == 0) {                   // plain copy of the src plane
                copyToFrame(srcFrame->GetReadPtr(j.plane),
                            srcFrame->GetPitch(j.plane), j.rowsize, j.ph,
                            dstFrame->GetWritePtr(j.plane),
                            dstFrame->GetPitch(j.plane));
                continue;
            }
            // ---- device path: stage src (+ref), dispatch, download ----
            copyFromFrame(srcFrame->GetReadPtr(j.plane),
                          srcFrame->GetPitch(j.plane), j.rowsize, j.ph,
                          j.stage->data());
            j.src->buf.write(j.stage->data(), 0, j.src->bytes());
            if (repair_) {
                const uint8_t* rp = refFrame->GetReadPtr(j.plane);
                copyFromFrame(rp, refFrame->GetPitch(j.plane), j.rowsize, j.ph,
                              j.stage->data());
                j.ref->buf.write(j.stage->data(), 0, j.ref->bytes());
            }

            cl_kernel k;
            if (repair_) {
                k = prog.kernel("kt_repair_clip");
                int a = 0;
                oclhost::set_arg(k, a++, j.src->mem());
                oclhost::set_arg(k, a++, j.pw);            // src pitch
                oclhost::set_arg(k, a++, j.ref->mem());
                oclhost::set_arg(k, a++, j.pw);            // ref pitch
                oclhost::set_arg(k, a++, j.dst->mem());
                oclhost::set_arg(k, a++, j.pw);            // dst pitch
                oclhost::set_arg(k, a++, j.pw);
                oclhost::set_arg(k, a++, j.ph);
                oclhost::set_arg(k, a++, j.mode);          // 1..4
                oclhost::dispatch2D(ctx, k, j.pw, j.ph);
            } else if (j.mode <= 4) {
                k = prog.kernel("kt_removegrain_clip");
                int a = 0;
                oclhost::set_arg(k, a++, j.src->mem());
                oclhost::set_arg(k, a++, j.pw);            // pitch
                oclhost::set_arg(k, a++, j.dst->mem());
                oclhost::set_arg(k, a++, j.pw);            // pitcho
                oclhost::set_arg(k, a++, j.pw);
                oclhost::set_arg(k, a++, j.ph);
                oclhost::set_arg(k, a++, j.mode);          // 1..4
                oclhost::dispatch2D(ctx, k, j.pw, j.ph);
            } else {                                       // 11 / 12 / 20
                k = prog.kernel("kt_rg_box3x3");
                int a = 0;
                oclhost::set_arg(k, a++, j.src->mem());
                oclhost::set_arg(k, a++, j.pw);            // pitch
                oclhost::set_arg(k, a++, j.dst->mem());
                oclhost::set_arg(k, a++, j.pw);            // pitcho
                oclhost::set_arg(k, a++, j.pw);
                oclhost::set_arg(k, a++, j.ph);
                oclhost::set_arg(k, a++, j.mode == 20 ? 20 : 11);
                oclhost::dispatch2D(ctx, k, j.pw, j.ph);
            }

            j.dst->buf.read(j.stage->data(), 0, j.dst->bytes());
            copyToFrame(j.stage->data(), j.rowsize, j.rowsize, j.ph,
                        dstFrame->GetWritePtr(j.plane),
                        dstFrame->GetPitch(j.plane));
        }

        ctx.finish();
        return dstFrame;
    }
};

// ---------------------------------------------------------------------------
// KMerge / KMergeLuma / KMergeChroma: weight in [0,1] as upstream's Q15
// fixed point; proc_[3] selects the merged planes ((3,3,3)/(3,1,1)/(1,3,3)).
// ---------------------------------------------------------------------------
class KMergeOCL : public GenericVideoFilter {
public:
    PClip clip2_;
    int weight_;                     // (int)(weight*32767.0f)
    bool proc_[3];                   // Y,U,V processed?
    int logUVx_, logUVy_;

    Plane aY_, aU_, aV_, bY_, bU_, bV_, dstY_, dstU_, dstV_;
    std::vector<uint8_t> stageY_, stageUV_;

    Program& program() {
        return oclhost::ProgramRegistry::instance().get(
            sharedContext(), "ktgmc_simple", ktgmc_simple_cl_src,
            vi.ComponentSize());
    }

    KMergeOCL(PClip a, PClip b, float weight, bool procY, bool procU,
              bool procV, IScriptEnvironment* env_)
        : GenericVideoFilter(a), clip2_(b),
          weight_((int)(weight * 32767.0f)),
          proc_{ procY, procU, procV },
          logUVx_(vi.GetPlaneWidthSubsampling(PLANAR_U)),
          logUVy_(vi.GetPlaneHeightSubsampling(PLANAR_U)) {
        if (!vi.IsPlanar() || !vi.IsYUV() || vi.IsYUVA())
            env_->ThrowError("[KMasktoolFilterBase]: planar YUV input required");
        if (vi.ComponentSize() != 1 && vi.ComponentSize() != 2)
            env_->ThrowError("[KMasktoolFilterBase] Unsupported pixel format");
        const VideoInfo vi2 = clip2_->GetVideoInfo();
        if (vi.width != vi2.width || vi.height != vi2.height ||
            vi.pixel_type != vi2.pixel_type)
            env_->ThrowError("[KMasktoolFilterBase]: the two clips must match "
                             "(upstream reads the second clip with the first "
                             "clip's geometry)");

        try {
            Context& ctx = sharedContext();
            const int w = vi.width, h = vi.height;
            const int wUV = w >> logUVx_, hUV = h >> logUVy_;
            const int px = vi.ComponentSize();
            aY_.alloc(ctx, w, h, px);   bY_.alloc(ctx, w, h, px);
            dstY_.alloc(ctx, w, h, px);
            aU_.alloc(ctx, wUV, hUV, px); bU_.alloc(ctx, wUV, hUV, px);
            dstU_.alloc(ctx, wUV, hUV, px);
            aV_.alloc(ctx, wUV, hUV, px); bV_.alloc(ctx, wUV, hUV, px);
            dstV_.alloc(ctx, wUV, hUV, px);
            stageY_.resize((size_t)w * h * px);
            stageUV_.resize((size_t)wUV * hUV * px);
            program();
        } catch (const std::exception& e) {
            env_->ThrowError("[KMasktoolFilterBase] OpenCL init failed: %s", e.what());
        }
    }

    PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment* env_) {
        try {
            return GetFrameT(n, env_);
        } catch (const std::exception& e) {
            env_->ThrowError("[KMasktoolFilterBase] %s", e.what());
        }
        return PVideoFrame();
    }

    int __stdcall SetCacheHints(int cachehints, int frame_range) {
        if (cachehints == CACHE_GET_MTMODE) return MT_NICE_FILTER;
        return 0;
    }

private:
    PVideoFrame GetFrameT(int n, IScriptEnvironment* env_) {
        const int w = vi.width, h = vi.height;
        const int wUV = w >> logUVx_, hUV = h >> logUVy_;
        const int px = vi.ComponentSize();
        const int rowsizeY = w * px, rowsizeUV = wUV * px;

        std::lock_guard<std::mutex> lock(queueMutex());
        Context& ctx = sharedContext();
        Program& prog = program();

        PVideoFrame fa = child->GetFrame(n, env_);
        PVideoFrame fb = clip2_->GetFrame(n, env_);
        PVideoFrame dstFrame = env_->NewVideoFrame(vi);

        struct MergeJob {
            int plane; bool proc;
            Plane* a; Plane* b; Plane* dst;
            int pw, ph, rowsize;
            std::vector<uint8_t>* stage;
        };
        MergeJob jobs[3] = {
            { PLANAR_Y, proc_[0], &aY_, &bY_, &dstY_, w, h, rowsizeY, &stageY_ },
            { PLANAR_U, proc_[1], &aU_, &bU_, &dstU_, wUV, hUV, rowsizeUV, &stageUV_ },
            { PLANAR_V, proc_[2], &aV_, &bV_, &dstV_, wUV, hUV, rowsizeUV, &stageUV_ },
        };

        for (MergeJob& j : jobs) {
            if (!j.proc) continue;              // plane left untouched
            copyFromFrame(fa->GetReadPtr(j.plane), fa->GetPitch(j.plane),
                          j.rowsize, j.ph, j.stage->data());
            j.a->buf.write(j.stage->data(), 0, j.a->bytes());
            copyFromFrame(fb->GetReadPtr(j.plane), fb->GetPitch(j.plane),
                          j.rowsize, j.ph, j.stage->data());
            j.b->buf.write(j.stage->data(), 0, j.b->bytes());

            cl_kernel k = prog.kernel("kt_merge");
            int a = 0;
            oclhost::set_arg(k, a++, j.a->mem());
            oclhost::set_arg(k, a++, j.pw);            // a pitch
            oclhost::set_arg(k, a++, j.b->mem());
            oclhost::set_arg(k, a++, j.pw);            // b pitch
            oclhost::set_arg(k, a++, j.dst->mem());
            oclhost::set_arg(k, a++, j.pw);            // dst pitch
            oclhost::set_arg(k, a++, j.pw);
            oclhost::set_arg(k, a++, j.ph);
            oclhost::set_arg(k, a++, weight_);
            oclhost::dispatch2D(ctx, k, j.pw, j.ph);

            j.dst->buf.read(j.stage->data(), 0, j.dst->bytes());
            copyToFrame(j.stage->data(), j.rowsize, j.rowsize, j.ph,
                        dstFrame->GetWritePtr(j.plane),
                        dstFrame->GetPitch(j.plane));
        }

        ctx.finish();
        return dstFrame;
    }
};

AVSValue __cdecl CreateKRemoveGrainOCL(AVSValue args, void*, IScriptEnvironment* env) {
    try {
        int mode = args[1].AsInt(2);
        int modeU = args[2].AsInt(mode);
        int modeV = args[3].AsInt(modeU);
        return new KRgRepairOCL(args[0].AsClip(), nullptr,
                                mode, modeU, modeV, false,
                                "[KRemoveGrain]", env);
    } catch (const std::exception& e) {
        env->ThrowError("[KRemoveGrain] %s", e.what());
    }
    return AVSValue();
}

AVSValue __cdecl CreateKRepairOCL(AVSValue args, void*, IScriptEnvironment* env) {
    try {
        int mode = args[2].AsInt(2);
        int modeU = args[3].AsInt(mode);
        int modeV = args[4].AsInt(modeU);
        return new KRgRepairOCL(args[0].AsClip(), args[1].AsClip(),
                                mode, modeU, modeV, true,
                                "[KRepair]", env);
    } catch (const std::exception& e) {
        env->ThrowError("[KRepair] %s", e.what());
    }
    return AVSValue();
}

AVSValue __cdecl CreateKMergeOCL(AVSValue args, void*, IScriptEnvironment* env) {
    try {
        float weight = (float)args[2].AsFloat(0.5);
        return new KMergeOCL(args[0].AsClip(), args[1].AsClip(), weight,
                             true, true, true, env);
    } catch (const std::exception& e) {
        env->ThrowError("[KMasktoolFilterBase] %s", e.what());
    }
    return AVSValue();
}

AVSValue __cdecl CreateKMergeLumaOCL(AVSValue args, void*, IScriptEnvironment* env) {
    try {
        float weight = (float)args[2].AsFloat(0.5);
        return new KMergeOCL(args[0].AsClip(), args[1].AsClip(), weight,
                             true, false, false, env);
    } catch (const std::exception& e) {
        env->ThrowError("[KMasktoolFilterBase] %s", e.what());
    }
    return AVSValue();
}

AVSValue __cdecl CreateKMergeChromaOCL(AVSValue args, void*, IScriptEnvironment* env) {
    try {
        float weight = (float)args[2].AsFloat(0.5);
        return new KMergeOCL(args[0].AsClip(), args[1].AsClip(), weight,
                             false, true, true, env);
    } catch (const std::exception& e) {
        env->ThrowError("[KMasktoolFilterBase] %s", e.what());
    }
    return AVSValue();
}

}  // namespace

// AviSynth+ linkage: the core passes the function-table pointer as the 2nd
// argument of AvisynthPluginInit3 (no avisynth.lib import needed).
const AVS_Linkage* AVS_linkage{ nullptr };

extern "C" __declspec(dllexport) const char* __stdcall
AvisynthPluginInit3(IScriptEnvironment* env, const AVS_Linkage* const vectors) {
    AVS_linkage = vectors;
    try {
        // exact upstream signatures from Kernel.cu AddFuncKernel
        env->AddFunction("KRemoveGrainOCL", "c[mode]i[modeU]i[modeV]i",
                         CreateKRemoveGrainOCL, 0);
        env->AddFunction("KRemoveGrain", "c[mode]i[modeU]i[modeV]i",
                         CreateKRemoveGrainOCL, 0);
        env->AddFunction("KRepairOCL", "cc[mode]i[modeU]i[modeV]i",
                         CreateKRepairOCL, 0);
        env->AddFunction("KRepair", "cc[mode]i[modeU]i[modeV]i",
                         CreateKRepairOCL, 0);
        env->AddFunction("KMergeOCL", "cc[weight]f", CreateKMergeOCL, 0);
        env->AddFunction("KMerge", "cc[weight]f", CreateKMergeOCL, 0);
        env->AddFunction("KMergeLumaOCL", "cc[weight]f", CreateKMergeLumaOCL, 0);
        env->AddFunction("KMergeLuma", "cc[weight]f", CreateKMergeLumaOCL, 0);
        env->AddFunction("KMergeChromaOCL", "cc[weight]f", CreateKMergeChromaOCL, 0);
        env->AddFunction("KMergeChroma", "cc[weight]f", CreateKMergeChromaOCL, 0);
    } catch (const std::exception& e) {
        return e.what();
    }
    return "KTGMC Kernel.cu utility filters (OpenCL port of KRemoveGrain/KRepair/KMerge*, GPL; eleventh host plugin of the OpenCL port)";
}
