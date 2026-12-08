// test_ktgmc_utility.cpp — headless verification of the KTGMC Kernel.cu
// utility plugin (eleventh host plugin): KRemoveGrainOCL, KRepairOCL,
// KMergeOCL, KMergeLumaOCL, KMergeChromaOCL + the upstream-name aliases.
//
// Every processed plane is compared against an independent CPU model of the
// upstream kernels:
//   RemoveGrain 1..4  clamp(s, a[n-1], a[8-n]) over the fully sorted 8
//                     neighbours (the Batcher network sorts completely, so
//                     any full sort is value-identical)
//   RemoveGrain 11/12 [1 2 1] horizontal then vertical (a+b*2+c+8)>>4
//   RemoveGrain 20    (h0+h1+h2+4)/9
//   borders unchanged (interior-only kernels)
//   Repair 1..4       clamp(s, a[n-1], a[9-n]) over the sorted 9-element set
//                     built from the reference 3x3 with the centre replaced
//                     by the source pixel; borders from src
//   Merge             (a*invw + b*w + 16384) >> 15, w = (int)(f*32767.0f)
//
// Skipped planes (mode -1 / merge mode 1) stay uninitialised upstream and
// here; the verifier checks they are NOT silently the source instead.
//
// Build: see build_host_utility.bat.  Usage:
//   test_ktgmc_utility.exe [dll]
#define NOMINMAX
#include <windows.h>

#include "avisynth.h"
#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

typedef IScriptEnvironment* (__stdcall* CSE_t)(int);
const AVS_Linkage* AVS_linkage = nullptr;

static int g_failures = 0;
static int g_cases = 0;

static void check(bool cond, const char* msg) {
    g_cases++;
    if (!cond) {
        g_failures++;
        fprintf(stderr, "FAIL case %d: %s\n", g_cases, msg);
        fflush(stderr);
    }
}

static bool load_plugin_init(IScriptEnvironment* env, const char* path,
                             const char* name) {
    HMODULE h = LoadLibraryA(path);
    fprintf(stderr, "LoadLibrary %s h=%p gle=%lu\n", name, (void*)h,
            GetLastError());
    if (!h) { g_failures++; return false; }
    typedef const char* (__stdcall* Init3)(IScriptEnvironment*,
                                           const AVS_Linkage*);
    Init3 init3 = (Init3)GetProcAddress(h, "AvisynthPluginInit3");
    if (!init3) { g_failures++; return false; }
    const char* res = nullptr;
    __try { res = init3(env, AVS_linkage); }
    __except (EXCEPTION_EXECUTE_HANDLER) {
        fprintf(stderr, "%s: init3 SEH exception\n", name);
        g_failures++; return false;
    }
    fprintf(stderr, "%s init3 -> %s\n", name, res ? res : "(null)");
    return true;
}

static PClip runClipFn(IScriptEnvironment* env, const char* fnName,
                       AVSValue* args, int nArgs) {
    try {
        AVSValue ret = env->Invoke(fnName, AVSValue(args, nArgs));
        if (!ret.IsClip()) {
            fprintf(stderr, "%s: Invoke did not return a clip\n", fnName);
            ++g_failures; ++g_cases;
            return nullptr;
        }
        return ret.AsClip();
    } catch (const AvisynthError& e) {
        fprintf(stderr, "%s: Invoke threw: %s\n", fnName, e.msg);
        ++g_failures; ++g_cases;
        return nullptr;
    }
}

// deterministic source clip (gradient + small per-pixel jitter)
class RandSource : public IClip {
    VideoInfo vi_;
    uint32_t salt_;
    int px_;
public:
    RandSource(VideoInfo vi, uint32_t salt) : vi_(vi), salt_(salt),
        px_(vi.ComponentSize()) {}
    PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment* env) {
        PVideoFrame f = env->NewVideoFrame(vi_);
        const int w = vi_.width, h = vi_.height;
        const int wUV = w >> vi_.GetPlaneWidthSubsampling(PLANAR_U);
        const int hUV = h >> vi_.GetPlaneHeightSubsampling(PLANAR_U);
        const int maxv = (px_ == 1) ? 255 : 65535;
        uint32_t s = salt_ + (uint32_t)n * 7919u;
        auto fill = [&](int pl, int pw, int ph, uint32_t salt2) {
            uint8_t* dst = f->GetWritePtr(pl);
            int pitch = f->GetPitch(pl);
            for (int y = 0; y < ph; ++y) {
                uint16_t* row16 = (uint16_t*)(dst + (size_t)y * pitch);
                uint8_t* row8 = dst + (size_t)y * pitch;
                for (int x = 0; x < pw; ++x) {
                    int v = (int)(((int64_t)x * (maxv - 40)) / (pw > 1 ? pw - 1 : 1)
                                  + ((int64_t)y * (maxv - 40)) / (ph > 1 ? ph - 1 : 1)
                                  + 20);
                    v += (int)(salt2 % 9u) - 4;
                    salt2 = salt2 * 1103515245u + 12345u;
                    if (v < 0) v = 0;
                    if (v > maxv) v = maxv;
                    if (px_ == 1) row8[x] = (uint8_t)v;
                    else          row16[x] = (uint16_t)v;
                }
            }
        };
        fill(PLANAR_Y, w, h, s);
        fill(PLANAR_U, wUV, hUV, s + 11u);
        fill(PLANAR_V, wUV, hUV, s + 23u);
        return f;
    }
    bool __stdcall GetParity(int) { return false; }
    void __stdcall GetAudio(void*, int64_t, int64_t, IScriptEnvironment*) {}
    int __stdcall SetCacheHints(int, int) { return 0; }
    const VideoInfo& __stdcall GetVideoInfo() { return vi_; }
};

static VideoInfo viFor(IScriptEnvironment* env, const char* pt) {
    char script[128];
    sprintf_s(script, "BlankClip(width=64, height=48, pixel_type=\"%s\", length=2)", pt);
    return env->Invoke("Eval", AVSValue(script)).AsClip()->GetVideoInfo();
}

static PVideoFrame getFrameSafe(PClip clip, int n, IScriptEnvironment* env,
                                const char* tag) {
    if (!clip) return PVideoFrame();
    try {
        return clip->GetFrame(n, env);
    } catch (const AvisynthError& e) {
        fprintf(stderr, "%s: GetFrame(%d) threw: %s\n", tag, n, e.msg);
        ++g_failures; ++g_cases;
        return PVideoFrame();
    }
}

// ---------------------------------------------------------------------------
// CPU models (per plane, 8/16-bit)
// ---------------------------------------------------------------------------
static int pxOf(const VideoInfo& vi) { return vi.ComponentSize(); }
static int maxvOf(const VideoInfo& vi) { return vi.ComponentSize() == 1 ? 255 : 65535; }

static int rd(const PVideoFrame& f, int plane, int pitch, int x, int y, int px) {
    const uint8_t* p = f->GetReadPtr(plane) + (size_t)y * pitch;
    if (px == 1) return p[x];
    return ((const uint16_t*)p)[x];
}

static int modelRG(int s, const int nb[8], int mode, int maxv) {
    int a[8];
    memcpy(a, nb, sizeof(a));
    std::sort(a, a + 8);
    int v = s;
    if (mode >= 1 && mode <= 4)
        v = s < a[mode - 1] ? a[mode - 1] : (s > a[8 - mode] ? a[8 - mode] : s);
    else if (mode == 11 || mode == 12)
        v = 0;   // handled by the box model, never called here
    return v < 0 ? 0 : (v > maxv ? maxv : v);
}

static int modelRGBox(int ul, int uc, int ur, int ml, int mc, int mr,
                      int ll, int lc, int lr, int mode, int maxv) {
    int v;
    if (mode == 20) {
        int h0 = ul + uc + ur, h1 = ml + mc + mr, h2 = ll + lc + lr;
        v = (h0 + h1 + h2 + 4) / 9;
    } else {  // 11 / 12
        int h0 = ul + 2 * uc + ur, h1 = ml + 2 * mc + mr, h2 = ll + 2 * lc + lr;
        v = (h0 + 2 * h1 + h2 + 8) >> 4;
    }
    return v < 0 ? 0 : (v > maxv ? maxv : v);
}

static int modelRepair(int s, const int ref9[9], int n, int maxv) {
    int a[9];
    memcpy(a, ref9, sizeof(a));
    std::sort(a, a + 9);
    int v = s < a[n - 1] ? a[n - 1] : (s > a[9 - n] ? a[9 - n] : s);
    return v < 0 ? 0 : (v > maxv ? maxv : v);
}

static int modelMerge(int a, int b, int w, int maxv) {
    int invw = 32767 - w;
    int v = (a * invw + b * w + 16384) >> 15;
    return v < 0 ? 0 : (v > maxv ? maxv : v);
}

// full-plane compare against a per-pixel expected function
template <typename F>
static int planeMaxDiff(const PVideoFrame& got, const PVideoFrame& ref,
                        int plane, int pw, int ph, int px, F&& expected) {
    int maxd = 0;
    const int gpitch = got->GetPitch(plane), rpitch = ref->GetPitch(plane);
    for (int y = 0; y < ph; ++y)
        for (int x = 0; x < pw; ++x) {
            int g = rd(got, plane, gpitch, x, y, px);
            int e = expected(x, y);
            int d = g - e;
            if (d < 0) d = -d;
            if (d > maxd) maxd = d;
        }
    return maxd;
}

int main(int argc, char** argv) {
    setvbuf(stderr, nullptr, _IONBF, 0);
    const char* dll = argc > 1 ? argv[1]
        : "Q:\\Downloads\\openclfilter\\repo\\src\\host\\plugin\\build_host\\ktgmc_utility_avs.dll";

    HMODULE hdll = LoadLibraryA("AviSynth.dll");
    if (!hdll) { fprintf(stderr, "cannot load AviSynth.dll (%lu)\n", GetLastError()); return 1; }
    FARPROC pv = GetProcAddress(hdll, "?AVS_linkage@@3QEBUAVS_Linkage@@EB");
    if (!pv) { fprintf(stderr, "AVS_linkage export not found\n"); return 1; }
    AVS_linkage = *(const AVS_Linkage**)pv;
    CSE_t cse = (CSE_t)GetProcAddress(hdll, "CreateScriptEnvironment");
    if (!cse) { fprintf(stderr, "CreateScriptEnvironment not exported\n"); return 1; }
    IScriptEnvironment* env = cse(AVISYNTH_INTERFACE_VERSION);
    if (!env) { fprintf(stderr, "env creation failed\n"); return 1; }

    if (!load_plugin_init(env, dll, "ktgmc_utility_avs")) return 1;

    const char* names[] = { "KRemoveGrainOCL", "KRemoveGrain", "KRepairOCL",
                            "KRepair", "KMergeOCL", "KMerge", "KMergeLumaOCL",
                            "KMergeLuma", "KMergeChromaOCL", "KMergeChroma" };
    for (const char* nm : names)
        check(env->FunctionExists(nm), nm);

    // ---- 8-bit sweep: RemoveGrain modes 1..4 / 11 / 12 / 20 ----
    {
        VideoInfo vi = viFor(env, "YV12");
        PClip srcClip(new RandSource(vi, 0x5EEDu));
        const int px = pxOf(vi), maxv = maxvOf(vi);
        const int w = vi.width, h = vi.height;
        const int wUV = w >> vi.GetPlaneWidthSubsampling(PLANAR_U);
        const int hUV = h >> vi.GetPlaneHeightSubsampling(PLANAR_U);
        const int modes[] = { 1, 2, 3, 4, 11, 12, 20 };
        for (int mode : modes) {
            AVSValue args[4] = { AVSValue(srcClip), mode, AVSValue(), AVSValue() };
            char tag[64];
            sprintf_s(tag, "YV12 KRemoveGrainOCL mode %d", mode);
            PClip out = runClipFn(env, "KRemoveGrainOCL", args, 2);
            check(out != nullptr, tag);
            if (!out) continue;
            PVideoFrame got = getFrameSafe(out, 0, env, tag);
            PVideoFrame ref = getFrameSafe(srcClip, 0, env, tag);
            if (!got || !ref) continue;
            for (int p = 0; p < 3; ++p) {
                const int pl = 1 << p;
                const int pw = p ? wUV : w, ph = p ? hUV : h;
                int d = planeMaxDiff(got, ref, pl, pw, ph, px,
                                     [&](int x, int y) -> int {
                    int s = rd(ref, pl, ref->GetPitch(pl), x, y, px);
                    if (x < 1 || x >= pw - 1 || y < 1 || y >= ph - 1) return s;
                    int nb[8] = {
                        rd(ref, pl, ref->GetPitch(pl), x-1, y-1, px),
                        rd(ref, pl, ref->GetPitch(pl), x,   y-1, px),
                        rd(ref, pl, ref->GetPitch(pl), x+1, y-1, px),
                        rd(ref, pl, ref->GetPitch(pl), x-1, y,   px),
                        rd(ref, pl, ref->GetPitch(pl), x+1, y,   px),
                        rd(ref, pl, ref->GetPitch(pl), x-1, y+1, px),
                        rd(ref, pl, ref->GetPitch(pl), x,   y+1, px),
                        rd(ref, pl, ref->GetPitch(pl), x+1, y+1, px) };
                    if (mode <= 4) return modelRG(s, nb, mode, maxv);
                    return modelRGBox(nb[0], nb[1], nb[2], nb[3], s, nb[4],
                                      nb[5], nb[6], nb[7], mode, maxv);
                });
                sprintf_s(tag, "YV12 RG mode %d plane %d matches model", mode, p);
                check(d == 0, tag);
            }
        }
    }

    // ---- 8-bit: per-plane mode overrides + -1 / 0 + invalid + alias ----
    {
        VideoInfo vi = viFor(env, "YV12");
        PClip srcClip(new RandSource(vi, 0xABCDu));
        const int px = pxOf(vi), maxv = maxvOf(vi);
        const int w = vi.width, h = vi.height;
        const int wUV = w >> vi.GetPlaneWidthSubsampling(PLANAR_U);
        const int hUV = h >> vi.GetPlaneHeightSubsampling(PLANAR_U);

        // modeU/modeV overrides: Y=1, U=11, V=20
        {
            AVSValue args[4] = { AVSValue(srcClip), 1, 11, 20 };
            PClip out = runClipFn(env, "KRemoveGrainOCL", args, 4);
            check(out != nullptr, "YV12 RG per-plane modes");
            PVideoFrame got = getFrameSafe(out, 0, env, "RG per-plane");
            PVideoFrame ref = getFrameSafe(srcClip, 0, env, "RG per-plane");
            if (got && ref) {
                int dY = planeMaxDiff(got, ref, PLANAR_Y, w, h, px,
                                      [&](int x, int y) -> int {
                    int s = rd(ref, PLANAR_Y, ref->GetPitch(PLANAR_Y), x, y, px);
                    if (x < 1 || x >= w - 1 || y < 1 || y >= h - 1) return s;
                    int nb[8] = {
                        rd(ref, PLANAR_Y, ref->GetPitch(PLANAR_Y), x-1, y-1, px),
                        rd(ref, PLANAR_Y, ref->GetPitch(PLANAR_Y), x,   y-1, px),
                        rd(ref, PLANAR_Y, ref->GetPitch(PLANAR_Y), x+1, y-1, px),
                        rd(ref, PLANAR_Y, ref->GetPitch(PLANAR_Y), x-1, y,   px),
                        rd(ref, PLANAR_Y, ref->GetPitch(PLANAR_Y), x+1, y,   px),
                        rd(ref, PLANAR_Y, ref->GetPitch(PLANAR_Y), x-1, y+1, px),
                        rd(ref, PLANAR_Y, ref->GetPitch(PLANAR_Y), x,   y+1, px),
                        rd(ref, PLANAR_Y, ref->GetPitch(PLANAR_Y), x+1, y+1, px) };
                    return modelRG(s, nb, 1, maxv);
                });
                check(dY == 0, "YV12 RG modeY=1 matches model");
                int dU = planeMaxDiff(got, ref, PLANAR_U, wUV, hUV, px,
                                      [&](int x, int y) -> int {
                    int s = rd(ref, PLANAR_U, ref->GetPitch(PLANAR_U), x, y, px);
                    if (x < 1 || x >= wUV - 1 || y < 1 || y >= hUV - 1) return s;
                    return modelRGBox(
                        rd(ref, PLANAR_U, ref->GetPitch(PLANAR_U), x-1, y-1, px),
                        rd(ref, PLANAR_U, ref->GetPitch(PLANAR_U), x,   y-1, px),
                        rd(ref, PLANAR_U, ref->GetPitch(PLANAR_U), x+1, y-1, px),
                        rd(ref, PLANAR_U, ref->GetPitch(PLANAR_U), x-1, y,   px),
                        s,
                        rd(ref, PLANAR_U, ref->GetPitch(PLANAR_U), x+1, y,   px),
                        rd(ref, PLANAR_U, ref->GetPitch(PLANAR_U), x-1, y+1, px),
                        rd(ref, PLANAR_U, ref->GetPitch(PLANAR_U), x,   y+1, px),
                        rd(ref, PLANAR_U, ref->GetPitch(PLANAR_U), x+1, y+1, px),
                        11, maxv);
                });
                check(dU == 0, "YV12 RG modeU=11 matches model");
                int dV = planeMaxDiff(got, ref, PLANAR_V, wUV, hUV, px,
                                      [&](int x, int y) -> int {
                    int s = rd(ref, PLANAR_V, ref->GetPitch(PLANAR_V), x, y, px);
                    if (x < 1 || x >= wUV - 1 || y < 1 || y >= hUV - 1) return s;
                    return modelRGBox(
                        rd(ref, PLANAR_V, ref->GetPitch(PLANAR_V), x-1, y-1, px),
                        rd(ref, PLANAR_V, ref->GetPitch(PLANAR_V), x,   y-1, px),
                        rd(ref, PLANAR_V, ref->GetPitch(PLANAR_V), x+1, y-1, px),
                        rd(ref, PLANAR_V, ref->GetPitch(PLANAR_V), x-1, y,   px),
                        s,
                        rd(ref, PLANAR_V, ref->GetPitch(PLANAR_V), x+1, y,   px),
                        rd(ref, PLANAR_V, ref->GetPitch(PLANAR_V), x-1, y+1, px),
                        rd(ref, PLANAR_V, ref->GetPitch(PLANAR_V), x,   y+1, px),
                        rd(ref, PLANAR_V, ref->GetPitch(PLANAR_V), x+1, y+1, px),
                        20, maxv);
                });
                check(dV == 0, "YV12 RG modeV=20 matches model");
            }
        }

        // mode 0: exact copy; mode -1: untouched (not the source)
        {
            AVSValue args0[2] = { AVSValue(srcClip), 0 };
            PClip out0 = runClipFn(env, "KRemoveGrainOCL", args0, 2);
            check(out0 != nullptr, "YV12 RG mode 0");
            PVideoFrame got0 = getFrameSafe(out0, 0, env, "RG mode 0");
            PVideoFrame ref = getFrameSafe(srcClip, 0, env, "RG mode 0");
            if (got0 && ref) {
                for (int p = 0; p < 3; ++p) {
                    const int pl = 1 << p;
                    const int pw = p ? wUV : w, ph = p ? hUV : h;
                    int d = planeMaxDiff(got0, ref, pl, pw, ph, px,
                                         [&](int x, int y) -> int {
                        return rd(ref, pl, ref->GetPitch(pl), x, y, px);
                    });
                    char tag[64];
                    sprintf_s(tag, "YV12 RG mode 0 plane %d is an exact copy", p);
                    check(d == 0, tag);
                }
            }
            AVSValue argsm1[2] = { AVSValue(srcClip), -1 };
            PClip outm1 = runClipFn(env, "KRemoveGrainOCL", argsm1, 2);
            check(outm1 != nullptr, "YV12 RG mode -1");
            PVideoFrame gotm1 = getFrameSafe(outm1, 0, env, "RG mode -1");
            if (gotm1 && ref) {
                // every plane differs from the source somewhere (untouched
                // garbage), i.e. the host did not silently copy
                int d = planeMaxDiff(gotm1, ref, PLANAR_Y, w, h, px,
                                     [&](int x, int y) -> int {
                    return rd(ref, PLANAR_Y, ref->GetPitch(PLANAR_Y), x, y, px);
                });
                check(d != 0, "YV12 RG mode -1 plane is untouched garbage");
            }
        }

        // invalid modes must throw
        {
            AVSValue bad1[2] = { AVSValue(srcClip), 5 };
            try {
                env->Invoke("KRemoveGrainOCL", AVSValue(bad1, 2));
                check(false, "YV12 RG mode 5 must throw");
            } catch (const AvisynthError&) {
                check(true, "YV12 RG mode 5 throws");
            }
            AVSValue bad2[2] = { AVSValue(srcClip), 21 };
            try {
                env->Invoke("KRemoveGrainOCL", AVSValue(bad2, 2));
                check(false, "YV12 RG mode 21 must throw");
            } catch (const AvisynthError&) {
                check(true, "YV12 RG mode 21 throws");
            }
        }

        // alias: KRemoveGrain == KRemoveGrainOCL output
        {
            AVSValue args[2] = { AVSValue(srcClip), 2 };
            PClip a = runClipFn(env, "KRemoveGrainOCL", args, 2);
            PClip b = runClipFn(env, "KRemoveGrain", args, 2);
            check(a != nullptr && b != nullptr, "YV12 RG alias clips");
            if (a && b) {
                PVideoFrame fa = getFrameSafe(a, 0, env, "RG alias");
                PVideoFrame fb = getFrameSafe(b, 0, env, "RG alias");
                if (fa && fb) {
                    int d = planeMaxDiff(fa, fb, PLANAR_Y, w, h, px,
                                         [&](int x, int y) -> int {
                        return rd(fb, PLANAR_Y, fb->GetPitch(PLANAR_Y), x, y, px);
                    });
                    check(d == 0, "YV12 KRemoveGrain alias == KRemoveGrainOCL");
                }
            }
        }
    }

    // ---- 8-bit: KRepair modes 1..4 / 0 / -1 / invalid + alias ----
    {
        VideoInfo vi = viFor(env, "YV12");
        PClip srcClip(new RandSource(vi, 0x1234u));
        PClip refClip(new RandSource(vi, 0x9876u));
        const int px = pxOf(vi), maxv = maxvOf(vi);
        const int w = vi.width, h = vi.height;
        const int wUV = w >> vi.GetPlaneWidthSubsampling(PLANAR_U);
        const int hUV = h >> vi.GetPlaneHeightSubsampling(PLANAR_U);
        const int modes[] = { 1, 2, 3, 4 };
        for (int mode : modes) {
            AVSValue args[5] = { AVSValue(srcClip), AVSValue(refClip), mode,
                                 AVSValue(), AVSValue() };
            char tag[64];
            sprintf_s(tag, "YV12 KRepairOCL mode %d", mode);
            PClip out = runClipFn(env, "KRepairOCL", args, 3);
            check(out != nullptr, tag);
            if (!out) continue;
            PVideoFrame got = getFrameSafe(out, 0, env, tag);
            PVideoFrame ref = getFrameSafe(srcClip, 0, env, tag);
            PVideoFrame rref = getFrameSafe(refClip, 0, env, tag);
            if (!got || !ref || !rref) continue;
            for (int p = 0; p < 3; ++p) {
                const int pl = 1 << p;
                const int pw = p ? wUV : w, ph = p ? hUV : h;
                int d = planeMaxDiff(got, ref, pl, pw, ph, px,
                                     [&](int x, int y) -> int {
                    int s = rd(ref, pl, ref->GetPitch(pl), x, y, px);
                    if (x < 1 || x >= pw - 1 || y < 1 || y >= ph - 1) return s;
                    int a[9] = {
                        rd(rref, pl, rref->GetPitch(pl), x-1, y-1, px),
                        rd(rref, pl, rref->GetPitch(pl), x,   y-1, px),
                        rd(rref, pl, rref->GetPitch(pl), x+1, y-1, px),
                        rd(rref, pl, rref->GetPitch(pl), x-1, y,   px),
                        s,   // centre replaced by the source pixel
                        rd(rref, pl, rref->GetPitch(pl), x+1, y,   px),
                        rd(rref, pl, rref->GetPitch(pl), x-1, y+1, px),
                        rd(rref, pl, rref->GetPitch(pl), x,   y+1, px),
                        rd(rref, pl, rref->GetPitch(pl), x+1, y+1, px) };
                    return modelRepair(s, a, mode, maxv);
                });
                sprintf_s(tag, "YV12 Repair mode %d plane %d matches model", mode, p);
                check(d == 0, tag);
            }
        }

        // mode 0 copies the SRC plane; invalid mode 11 throws
        {
            AVSValue args0[3] = { AVSValue(srcClip), AVSValue(refClip), 0 };
            PClip out0 = runClipFn(env, "KRepairOCL", args0, 3);
            check(out0 != nullptr, "YV12 Repair mode 0");
            PVideoFrame got0 = getFrameSafe(out0, 0, env, "Repair mode 0");
            PVideoFrame ref = getFrameSafe(srcClip, 0, env, "Repair mode 0");
            if (got0 && ref) {
                int d = planeMaxDiff(got0, ref, PLANAR_Y, w, h, px,
                                     [&](int x, int y) -> int {
                    return rd(ref, PLANAR_Y, ref->GetPitch(PLANAR_Y), x, y, px);
                });
                check(d == 0, "YV12 Repair mode 0 copies the source plane");
            }
            AVSValue bad[3] = { AVSValue(srcClip), AVSValue(refClip), 11 };
            try {
                env->Invoke("KRepairOCL", AVSValue(bad, 3));
                check(false, "YV12 Repair mode 11 must throw");
            } catch (const AvisynthError&) {
                check(true, "YV12 Repair mode 11 throws");
            }
            // alias
            AVSValue args2[3] = { AVSValue(srcClip), AVSValue(refClip), 2 };
            PClip a = runClipFn(env, "KRepairOCL", args2, 3);
            PClip b = runClipFn(env, "KRepair", args2, 3);
            check(a != nullptr && b != nullptr, "YV12 Repair alias clips");
        }
    }

    // ---- 8-bit: KMerge / KMergeLuma / KMergeChroma ----
    {
        VideoInfo vi = viFor(env, "YV12");
        PClip clipA(new RandSource(vi, 0x0A0Au));
        PClip clipB(new RandSource(vi, 0x0B0Bu));
        const int px = pxOf(vi), maxv = maxvOf(vi);
        const int w = vi.width, h = vi.height;
        const int wUV = w >> vi.GetPlaneWidthSubsampling(PLANAR_U);
        const int hUV = h >> vi.GetPlaneHeightSubsampling(PLANAR_U);
        const double weights[] = { 0.5, 0.0, 1.0, 0.25 };
        for (double wf : weights) {
            AVSValue args[3] = { AVSValue(clipA), AVSValue(clipB), wf };
            char tag[64];
            sprintf_s(tag, "YV12 KMergeOCL weight %g", wf);
            PClip out = runClipFn(env, "KMergeOCL", args, 3);
            check(out != nullptr, tag);
            if (!out) continue;
            PVideoFrame got = getFrameSafe(out, 0, env, tag);
            PVideoFrame fa = getFrameSafe(clipA, 0, env, tag);
            PVideoFrame fb = getFrameSafe(clipB, 0, env, tag);
            if (!got || !fa || !fb) continue;
            const int wq = (int)(wf * 32767.0f);
            for (int p = 0; p < 3; ++p) {
                const int pl = 1 << p;
                const int pw = p ? wUV : w, ph = p ? hUV : h;
                int d = planeMaxDiff(got, fa, pl, pw, ph, px,
                                     [&](int x, int y) -> int {
                    int a = rd(fa, pl, fa->GetPitch(pl), x, y, px);
                    int b = rd(fb, pl, fb->GetPitch(pl), x, y, px);
                    return modelMerge(a, b, wq, maxv);
                });
                sprintf_s(tag, "YV12 Merge weight %g plane %d matches model", wf, p);
                check(d == 0, tag);
            }
        }

        // MergeLuma: Y processed, U/V untouched; MergeChroma: Y untouched
        {
            AVSValue args[3] = { AVSValue(clipA), AVSValue(clipB), AVSValue() };
            PClip luma = runClipFn(env, "KMergeLumaOCL", args, 3);
            PClip chroma = runClipFn(env, "KMergeChromaOCL", args, 3);
            check(luma != nullptr && chroma != nullptr, "YV12 MergeLuma/Chroma");
            PVideoFrame fl = getFrameSafe(luma, 0, env, "MergeLuma");
            PVideoFrame fc = getFrameSafe(chroma, 0, env, "MergeChroma");
            PVideoFrame fa = getFrameSafe(clipA, 0, env, "MergeLuma");
            PVideoFrame fb = getFrameSafe(clipB, 0, env, "MergeLuma");
            if (fl && fa && fb) {
                const int wq = (int)(0.5f * 32767.0f);
                int dY = planeMaxDiff(fl, fa, PLANAR_Y, w, h, px,
                                      [&](int x, int y) -> int {
                    int a = rd(fa, PLANAR_Y, fa->GetPitch(PLANAR_Y), x, y, px);
                    int b = rd(fb, PLANAR_Y, fb->GetPitch(PLANAR_Y), x, y, px);
                    return modelMerge(a, b, wq, maxv);
                });
                check(dY == 0, "YV12 MergeLuma Y matches model");
                int dU = planeMaxDiff(fl, fa, PLANAR_U, wUV, hUV, px,
                                      [&](int x, int y) -> int {
                    return rd(fa, PLANAR_U, fa->GetPitch(PLANAR_U), x, y, px);
                });
                check(dU != 0, "YV12 MergeLuma U is untouched garbage");
            }
            if (fc && fa && fb) {
                const int wq = (int)(0.5f * 32767.0f);
                int dU = planeMaxDiff(fc, fa, PLANAR_U, wUV, hUV, px,
                                      [&](int x, int y) -> int {
                    int a = rd(fa, PLANAR_U, fa->GetPitch(PLANAR_U), x, y, px);
                    int b = rd(fb, PLANAR_U, fb->GetPitch(PLANAR_U), x, y, px);
                    return modelMerge(a, b, wq, maxv);
                });
                check(dU == 0, "YV12 MergeChroma U matches model");
                int dY = planeMaxDiff(fc, fa, PLANAR_Y, w, h, px,
                                      [&](int x, int y) -> int {
                    return rd(fa, PLANAR_Y, fa->GetPitch(PLANAR_Y), x, y, px);
                });
                check(dY != 0, "YV12 MergeChroma Y is untouched garbage");
            }
            // aliases
            AVSValue args2[3] = { AVSValue(clipA), AVSValue(clipB), AVSValue() };
            PClip m1 = runClipFn(env, "KMerge", args2, 3);
            PClip m2 = runClipFn(env, "KMergeLuma", args2, 3);
            PClip m3 = runClipFn(env, "KMergeChroma", args2, 3);
            check(m1 != nullptr && m2 != nullptr && m3 != nullptr,
                  "YV12 KMerge* alias clips");
        }
    }

    // ---- 16-bit sweep: RG 1..4 / 11 / 20 + merge 0.5 at YUV420P16 ----
    {
        VideoInfo vi = viFor(env, "YUV420P16");
        PClip srcClip(new RandSource(vi, 0x51EEDu));
        PClip clipB(new RandSource(vi, 0x4321u));
        const int px = pxOf(vi), maxv = maxvOf(vi);
        const int w = vi.width, h = vi.height;
        const int wUV = w >> vi.GetPlaneWidthSubsampling(PLANAR_U);
        const int hUV = h >> vi.GetPlaneHeightSubsampling(PLANAR_U);
        const int modes[] = { 1, 2, 3, 4, 11, 20 };
        for (int mode : modes) {
            AVSValue args[2] = { AVSValue(srcClip), mode };
            char tag[64];
            sprintf_s(tag, "P16 KRemoveGrainOCL mode %d", mode);
            PClip out = runClipFn(env, "KRemoveGrainOCL", args, 2);
            check(out != nullptr, tag);
            if (!out) continue;
            PVideoFrame got = getFrameSafe(out, 0, env, tag);
            PVideoFrame ref = getFrameSafe(srcClip, 0, env, tag);
            if (!got || !ref) continue;
            for (int p = 0; p < 3; ++p) {
                const int pl = 1 << p;
                const int pw = p ? wUV : w, ph = p ? hUV : h;
                int d = planeMaxDiff(got, ref, pl, pw, ph, px,
                                     [&](int x, int y) -> int {
                    int s = rd(ref, pl, ref->GetPitch(pl), x, y, px);
                    if (x < 1 || x >= pw - 1 || y < 1 || y >= ph - 1) return s;
                    int nb[8] = {
                        rd(ref, pl, ref->GetPitch(pl), x-1, y-1, px),
                        rd(ref, pl, ref->GetPitch(pl), x,   y-1, px),
                        rd(ref, pl, ref->GetPitch(pl), x+1, y-1, px),
                        rd(ref, pl, ref->GetPitch(pl), x-1, y,   px),
                        rd(ref, pl, ref->GetPitch(pl), x+1, y,   px),
                        rd(ref, pl, ref->GetPitch(pl), x-1, y+1, px),
                        rd(ref, pl, ref->GetPitch(pl), x,   y+1, px),
                        rd(ref, pl, ref->GetPitch(pl), x+1, y+1, px) };
                    if (mode <= 4) return modelRG(s, nb, mode, maxv);
                    return modelRGBox(nb[0], nb[1], nb[2], nb[3], s, nb[4],
                                      nb[5], nb[6], nb[7], mode, maxv);
                });
                sprintf_s(tag, "P16 RG mode %d plane %d matches model", mode, p);
                check(d == 0, tag);
            }
        }
        {
            AVSValue args[3] = { AVSValue(srcClip), AVSValue(clipB), 0.5 };
            PClip out = runClipFn(env, "KMergeOCL", args, 3);
            check(out != nullptr, "P16 KMergeOCL 0.5");
            PVideoFrame got = getFrameSafe(out, 0, env, "P16 merge");
            PVideoFrame fa = getFrameSafe(srcClip, 0, env, "P16 merge");
            PVideoFrame fb = getFrameSafe(clipB, 0, env, "P16 merge");
            if (got && fa && fb) {
                const int wq = (int)(0.5f * 32767.0f);
                for (int p = 0; p < 3; ++p) {
                    const int pl = 1 << p;
                    const int pw = p ? wUV : w, ph = p ? hUV : h;
                    int d = planeMaxDiff(got, fa, pl, pw, ph, px,
                                         [&](int x, int y) -> int {
                        int a = rd(fa, pl, fa->GetPitch(pl), x, y, px);
                        int b = rd(fb, pl, fb->GetPitch(pl), x, y, px);
                        return modelMerge(a, b, wq, maxv);
                    });
                    char tag[64];
                    sprintf_s(tag, "P16 Merge 0.5 plane %d matches model", p);
                    check(d == 0, tag);
                }
            }
        }
    }

    fprintf(stderr, "cases=%d failures=%d\n", g_cases, g_failures);
    if (g_failures == 0) {
        fprintf(stderr, "=== KTGMC utility smoke test: PASS ===\n");
        env->DeleteScriptEnvironment();
        return 0;
    }
    fprintf(stderr, "=== KTGMC utility smoke test: FAIL ===\n");
    env->DeleteScriptEnvironment();
    return 1;
}
