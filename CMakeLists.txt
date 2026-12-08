cmake_minimum_required(VERSION 3.16)
project(opencl_filter LANGUAGES CXX)

# CPU reference + validation (no OpenCL required).
add_executable(ktgmc_cpu_ref sim/ktgmc_cpu_ref.cpp)
set_target_properties(ktgmc_cpu_ref PROPERTIES CXX_STANDARD 17)

# --- Optional: OpenCL host harness -----------------------------------------
# Only configured when an OpenCL implementation is available (find_package
# finds the headers + loader from e.g. ocl-icd-opencl-dev / pocl-opencl-icd).
# This sandbox has none, so the target is skipped by default.
find_package(OpenCL QUIET)
if(OpenCL_FOUND)
  add_executable(ktgmc_opencl_host src/host/run_opencl.cpp)
  target_link_libraries(ktgmc_opencl_host PRIVATE OpenCL::OpenCL)
  set_target_properties(ktgmc_opencl_host PROPERTIES CXX_STANDARD 17)
  # Bring-up smoke test: builds both .cl at both PX instantiations on a rig.
  # (Needs a device ICD; not run in CI here.)
  add_test(NAME ktgmc_cl_smoke
           COMMAND ktgmc_opencl_host
                   ${CMAKE_SOURCE_DIR}/src/opencl/ktgmc/kernels/ktgmc_simple.cl
                   ${CMAKE_SOURCE_DIR}/src/opencl/ktgmc/kernels/ktgmc_motion.cl)
  # GPU-less runners (CI) exit 77 -> CTest skips instead of failing.
  set_tests_properties(ktgmc_cl_smoke PROPERTIES SKIP_RETURN_CODE 77)
  # AvsCUDA Conditional rig harness (docs/RIG_HANDOFF_AVSCUDA_CONDITIONAL.md
  # §5): dispatches ka_sum_pixels_f32 / ka_sad_f32 per the §4.4 launch
  # contract and prints counter bits + f64 reference. Device-required, so no
  # add_test here (the handoff's Phase A/B driver invokes it explicitly).
  add_executable(avscuda_rig_host src/host/run_avscuda_rig.cpp)
  target_link_libraries(avscuda_rig_host PRIVATE OpenCL::OpenCL)
  set_target_properties(avscuda_rig_host PROPERTIES CXX_STANDARD 17)
endif()

# --- Optional: GRunT (verbatim upstream CPU plugin, Windows-only) ------------
# GRunT has no CUDA upstream, so it is vendored as-is (third_party/grunt/)
# instead of ported. Builds only on Windows with AviSynthPlus headers.
# Untested here (no Windows, no cmake in this sandbox).
if(WIN32)
  find_path(AVISYNTH_INCLUDE_DIR avisynth.h
            PATHS "$ENV{AVISYNTH_SDK}/include"
            DOC "AviSynthPlus headers (for the GRunT plugin)")
  if(AVISYNTH_INCLUDE_DIR)
    add_library(GRunT SHARED third_party/grunt/GRunT.cpp)
    target_include_directories(GRunT PRIVATE ${AVISYNTH_INCLUDE_DIR})
    set_target_properties(GRunT PROPERTIES CXX_STANDARD 17 OUTPUT_NAME "GRunT")
  endif()
endif()

# --- Optional: KEdgeLevelOCL — first real AviSynth+ host plugin --------------
# Windows-only (like the cl.exe recipe in src/host/plugin/build_host_edgelevel.bat):
# builds the plugin DLL + its headless verification exe from the vendored
# Khronos headers/loader-import-lib (Q:\Downloads\openclfilter\sdk\opencl) and
# the AviSynth+ header (Q:\Downloads\openclfilter\sdk\avisynth.h).  The kernel
# source is embedded at configure/build time by embed_cl.py.  Device-required
# at run time, so no add_test.
if(WIN32 AND OpenCL_FOUND AND AVISYNTH_INCLUDE_DIR)
  find_package(Python3 QUIET COMPONENTS Interpreter)
  set(KEL_PLUGIN_DIR ${CMAKE_SOURCE_DIR}/src/host/plugin)
  set(KEL_CL_EMBEDDED ${KEL_PLUGIN_DIR}/kfm_edgelevel_cl.h)
  if(Python3_FOUND)
    add_custom_command(
      OUTPUT ${KEL_CL_EMBEDDED}
      COMMAND ${Python3_EXECUTABLE} ${KEL_PLUGIN_DIR}/embed_cl.py
              ${CMAKE_SOURCE_DIR}/src/opencl/kfm/kernels/kfm_edgelevel.cl
              ${KEL_CL_EMBEDDED} kfm_edgelevel_cl_src
      DEPENDS ${CMAKE_SOURCE_DIR}/src/opencl/kfm/kernels/kfm_edgelevel.cl
              ${KEL_PLUGIN_DIR}/embed_cl.py
      WORKING_DIRECTORY ${KEL_PLUGIN_DIR}
      COMMENT "Embedding kfm_edgelevel.cl")
  endif()
  add_library(kfm_edgelevel_avs SHARED
              ${KEL_PLUGIN_DIR}/kfm_edgelevel_avs.cpp
              src/host/ocl_host.cpp
              ${KEL_CL_EMBEDDED})
  target_include_directories(kfm_edgelevel_avs PRIVATE
                             ${CMAKE_SOURCE_DIR}/src/host ${AVISYNTH_INCLUDE_DIR})
  target_link_libraries(kfm_edgelevel_avs PRIVATE OpenCL::OpenCL)
  set_target_properties(kfm_edgelevel_avs PROPERTIES CXX_STANDARD 17
                        OUTPUT_NAME "kfm_edgelevel_avs")
  add_executable(test_kfm_edgelevel ${KEL_PLUGIN_DIR}/test_kfm_edgelevel.cpp)
  target_include_directories(test_kfm_edgelevel PRIVATE ${AVISYNTH_INCLUDE_DIR})
  set_target_properties(test_kfm_edgelevel PROPERTIES CXX_STANDARD 17)

  # --- KTemporalNROCL — second AviSynth+ host plugin (temporal, stateless
  # windowed over the child clip; see the plugin header's state model) -------
  set(KTN_CL_EMBEDDED ${KEL_PLUGIN_DIR}/kfm_temporalnr_cl.h)
  if(Python3_FOUND)
    add_custom_command(
      OUTPUT ${KTN_CL_EMBEDDED}
      COMMAND ${Python3_EXECUTABLE} ${KEL_PLUGIN_DIR}/embed_cl.py
              ${CMAKE_SOURCE_DIR}/src/opencl/kfm/kernels/kfm_temporalnr.cl
              ${KTN_CL_EMBEDDED} kfm_temporalnr_cl_src
      DEPENDS ${CMAKE_SOURCE_DIR}/src/opencl/kfm/kernels/kfm_temporalnr.cl
              ${KEL_PLUGIN_DIR}/embed_cl.py
      WORKING_DIRECTORY ${KEL_PLUGIN_DIR}
      COMMENT "Embedding kfm_temporalnr.cl")
  endif()
  add_library(kfm_temporalnr_avs SHARED
              ${KEL_PLUGIN_DIR}/kfm_temporalnr_avs.cpp
              src/host/ocl_host.cpp
              ${KTN_CL_EMBEDDED})
  target_include_directories(kfm_temporalnr_avs PRIVATE
                             ${CMAKE_SOURCE_DIR}/src/host ${AVISYNTH_INCLUDE_DIR})
  target_link_libraries(kfm_temporalnr_avs PRIVATE OpenCL::OpenCL)
  set_target_properties(kfm_temporalnr_avs PROPERTIES CXX_STANDARD 17
                        OUTPUT_NAME "kfm_temporalnr_avs")
  add_executable(test_kfm_temporalnr ${KEL_PLUGIN_DIR}/test_kfm_temporalnr.cpp)
  target_include_directories(test_kfm_temporalnr PRIVATE ${AVISYNTH_INCLUDE_DIR})
  set_target_properties(test_kfm_temporalnr PROPERTIES CXX_STANDARD 17)

  # --- KDebandOCL — third AviSynth+ host plugin (single-pass random-sampling
  # debander; shared luma-dims XorShift rand stream, see the plugin header) --
  set(KDB_CL_EMBEDDED ${KEL_PLUGIN_DIR}/kfm_deband_cl.h)
  if(Python3_FOUND)
    add_custom_command(
      OUTPUT ${KDB_CL_EMBEDDED}
      COMMAND ${Python3_EXECUTABLE} ${KEL_PLUGIN_DIR}/embed_cl.py
              ${CMAKE_SOURCE_DIR}/src/opencl/kfm/kernels/kfm_deband.cl
              ${KDB_CL_EMBEDDED} kfm_deband_cl_src
      DEPENDS ${CMAKE_SOURCE_DIR}/src/opencl/kfm/kernels/kfm_deband.cl
              ${KEL_PLUGIN_DIR}/embed_cl.py
      WORKING_DIRECTORY ${KEL_PLUGIN_DIR}
      COMMENT "Embedding kfm_deband.cl")
  endif()
  add_library(kfm_deband_avs SHARED
              ${KEL_PLUGIN_DIR}/kfm_deband_avs.cpp
              src/host/ocl_host.cpp
              ${KDB_CL_EMBEDDED})
  target_include_directories(kfm_deband_avs PRIVATE
                             ${CMAKE_SOURCE_DIR}/src/host ${AVISYNTH_INCLUDE_DIR})
  target_link_libraries(kfm_deband_avs PRIVATE OpenCL::OpenCL)
  set_target_properties(kfm_deband_avs PROPERTIES CXX_STANDARD 17
                        OUTPUT_NAME "kfm_deband_avs")
  add_executable(test_kfm_deband ${KEL_PLUGIN_DIR}/test_kfm_deband.cpp)
  target_include_directories(test_kfm_deband PRIVATE ${AVISYNTH_INCLUDE_DIR})
  set_target_properties(test_kfm_deband PROPERTIES CXX_STANDARD 17)

  # --- KTemporalDiffOCL + KMergeStaticOCL — fourth AviSynth+ host plugin
  # (both filters of upstream KFM MergeStatic.cu; stateless cross-frame clip
  # mapping, see the plugin header's state model) ----------------------------
  set(KMS_CL_EMBEDDED ${KEL_PLUGIN_DIR}/kfm_mergestatic_cl.h)
  if(Python3_FOUND)
    add_custom_command(
      OUTPUT ${KMS_CL_EMBEDDED}
      COMMAND ${Python3_EXECUTABLE} ${KEL_PLUGIN_DIR}/embed_cl.py
              ${CMAKE_SOURCE_DIR}/src/opencl/kfm/kernels/kfm_mergestatic.cl
              ${KMS_CL_EMBEDDED} kfm_mergestatic_cl_src
      DEPENDS ${CMAKE_SOURCE_DIR}/src/opencl/kfm/kernels/kfm_mergestatic.cl
              ${KEL_PLUGIN_DIR}/embed_cl.py
      WORKING_DIRECTORY ${KEL_PLUGIN_DIR}
      COMMENT "Embedding kfm_mergestatic.cl")
  endif()
  add_library(kfm_mergestatic_avs SHARED
              ${KEL_PLUGIN_DIR}/kfm_mergestatic_avs.cpp
              src/host/ocl_host.cpp
              ${KMS_CL_EMBEDDED})
  target_include_directories(kfm_mergestatic_avs PRIVATE
                             ${CMAKE_SOURCE_DIR}/src/host ${AVISYNTH_INCLUDE_DIR})
  target_link_libraries(kfm_mergestatic_avs PRIVATE OpenCL::OpenCL)
  set_target_properties(kfm_mergestatic_avs PROPERTIES CXX_STANDARD 17
                        OUTPUT_NAME "kfm_mergestatic_avs")
  add_executable(test_kfm_mergestatic ${KEL_PLUGIN_DIR}/test_kfm_mergestatic.cpp)
  target_include_directories(test_kfm_mergestatic PRIVATE ${AVISYNTH_INCLUDE_DIR})
  set_target_properties(test_kfm_mergestatic PROPERTIES CXX_STANDARD 17)

  # --- KNoiseClipOCL — fifth AviSynth+ host plugin (8-bit-only src-vs-noise
  # band-marker map; stateless, see the plugin header) -----------------------
  set(KNC_CL_EMBEDDED ${KEL_PLUGIN_DIR}/kfm_noiseclip_cl.h)
  if(Python3_FOUND)
    add_custom_command(
      OUTPUT ${KNC_CL_EMBEDDED}
      COMMAND ${Python3_EXECUTABLE} ${KEL_PLUGIN_DIR}/embed_cl.py
              ${CMAKE_SOURCE_DIR}/src/opencl/kfm/kernels/kfm_noiseclip.cl
              ${KNC_CL_EMBEDDED} kfm_noiseclip_cl_src
      DEPENDS ${CMAKE_SOURCE_DIR}/src/opencl/kfm/kernels/kfm_noiseclip.cl
              ${KEL_PLUGIN_DIR}/embed_cl.py
      WORKING_DIRECTORY ${KEL_PLUGIN_DIR}
      COMMENT "Embedding kfm_noiseclip.cl")
  endif()
  add_library(kfm_noiseclip_avs SHARED
              ${KEL_PLUGIN_DIR}/kfm_noiseclip_avs.cpp
              src/host/ocl_host.cpp
              ${KNC_CL_EMBEDDED})
  target_include_directories(kfm_noiseclip_avs PRIVATE
                             ${CMAKE_SOURCE_DIR}/src/host ${AVISYNTH_INCLUDE_DIR})
  target_link_libraries(kfm_noiseclip_avs PRIVATE OpenCL::OpenCL)
  set_target_properties(kfm_noiseclip_avs PROPERTIES CXX_STANDARD 17
                        OUTPUT_NAME "kfm_noiseclip_avs")
  add_executable(test_kfm_noiseclip ${KEL_PLUGIN_DIR}/test_kfm_noiseclip.cpp)
  target_include_directories(test_kfm_noiseclip PRIVATE ${AVISYNTH_INCLUDE_DIR})
  set_target_properties(test_kfm_noiseclip PROPERTIES CXX_STANDARD 17)

  # --- Remaining five host plugins (KDeblock, KFM Analyze, KTGMC Super /
  # Analyse / Compensate).  Their embedded kernel headers are generated once
  # into the plugin directory (the same location the batch scripts use) and
  # shared through one custom target, so the three KTGMC plugins do not race
  # on ktgmc_motion_cl.h.  Device-required at run time, so no add_test here;
  # the verification exes are still built. ----------------------------------
  if(Python3_FOUND)
    set(HOST_EMBED_HEADERS)
    macro(embed_plugin_header cl_path header_name symbol)
      set(_hdr ${KEL_PLUGIN_DIR}/${header_name})
      add_custom_command(
        OUTPUT ${_hdr}
        COMMAND ${Python3_EXECUTABLE} ${KEL_PLUGIN_DIR}/embed_cl.py
                ${cl_path} ${_hdr} ${symbol}
        DEPENDS ${cl_path} ${KEL_PLUGIN_DIR}/embed_cl.py
        COMMENT "Embedding ${cl_path}")
      list(APPEND HOST_EMBED_HEADERS ${_hdr})
    endmacro()

    embed_plugin_header(${CMAKE_SOURCE_DIR}/src/opencl/kfm/kernels/kfm_deblock.cl
                        kfm_deblock_cl.h kfm_deblock_cl_src)
    embed_plugin_header(${CMAKE_SOURCE_DIR}/src/opencl/kfm/kernels/kfm_combinganalyze.cl
                        kfm_combinganalyze_cl.h kfm_combinganalyze_cl_src)
    embed_plugin_header(${CMAKE_SOURCE_DIR}/src/opencl/kfm/kernels/kfm_decombeucf.cl
                        kfm_decombeucf_cl.h kfm_decombeucf_cl_src)
    embed_plugin_header(${CMAKE_SOURCE_DIR}/src/opencl/ktgmc/kernels/ktgmc_simple.cl
                        ktgmc_simple_cl.h ktgmc_simple_cl_src)
    embed_plugin_header(${CMAKE_SOURCE_DIR}/src/opencl/ktgmc/kernels/ktgmc_motion.cl
                        ktgmc_motion_cl.h ktgmc_motion_cl_src)
    embed_plugin_header(${CMAKE_SOURCE_DIR}/src/opencl/ktgmc/kernels/ktgmc_search.cl
                        ktgmc_search_cl.h ktgmc_search_cl_src)

    add_custom_target(host_embedded_headers DEPENDS ${HOST_EMBED_HEADERS})

    function(add_embedded_ocl_plugin target cpp)
      cmake_parse_arguments(P "" "" "TESTS" ${ARGN})
      add_library(${target} SHARED
                  ${KEL_PLUGIN_DIR}/${cpp}
                  ${CMAKE_SOURCE_DIR}/src/host/ocl_host.cpp)
      target_include_directories(${target} PRIVATE
                                 ${KEL_PLUGIN_DIR}
                                 ${CMAKE_SOURCE_DIR}/src/host
                                 ${AVISYNTH_INCLUDE_DIR})
      target_link_libraries(${target} PRIVATE OpenCL::OpenCL)
      set_target_properties(${target} PROPERTIES CXX_STANDARD 17
                            OUTPUT_NAME "${target}")
      add_dependencies(${target} host_embedded_headers)
      foreach(test_src IN LISTS P_TESTS)
        get_filename_component(test_name ${test_src} NAME_WE)
        add_executable(${test_name} ${KEL_PLUGIN_DIR}/${test_src})
        target_include_directories(${test_name} PRIVATE
                                   ${KEL_PLUGIN_DIR} ${AVISYNTH_INCLUDE_DIR})
        set_target_properties(${test_name} PROPERTIES CXX_STANDARD 17)
      endforeach()
    endfunction()

    add_embedded_ocl_plugin(kfm_deblock_avs kfm_deblock_avs.cpp
      TESTS test_kfm_deblock.cpp)
    add_embedded_ocl_plugin(kfm_analyze_avs kfm_analyze_avs.cpp
      TESTS test_kfm_analyze.cpp)
    add_embedded_ocl_plugin(ktgmc_super_avs ktgmc_super_avs.cpp
      TESTS test_ktgmc_super.cpp)
    add_embedded_ocl_plugin(ktgmc_analyse_avs ktgmc_analyse_avs.cpp
      TESTS test_ktgmc_analyse.cpp)
    add_embedded_ocl_plugin(ktgmc_compensate_avs ktgmc_compensate_avs.cpp
      TESTS test_ktgmc_compensate.cpp)
    add_embedded_ocl_plugin(ktgmc_utility_avs ktgmc_utility_avs.cpp
      TESTS test_ktgmc_utility.cpp)
  endif()
endif()

find_package(Python3 QUIET COMPONENTS Interpreter)
if(NOT Python3_FOUND)
  set(Python3_EXECUTABLE python3)
endif()

enable_testing()
function(add_python_test name script)
  add_test(NAME ${name}
           COMMAND ${CMAKE_COMMAND} -E env
                   ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/${script})
endfunction()

# Keep this list in sync with the Makefile's `test` target.
add_python_test(ktgmc_validation python/run_validation.py)
add_python_test(ktgmc_motion_core python/run_motion_core.py)
add_python_test(ktgmc_mv_aux python/run_mv_aux.py)
add_python_test(ktgmc_mv_interp python/run_mv_interp.py)
add_python_test(ktgmc_mv_mean python/run_mv_mean.py)
add_python_test(ktgmc_mv_searchprep python/run_mv_searchprep.py)
add_python_test(ktgmc_mv_search python/run_mv_search.py)
add_python_test(ktgmc_mv_io python/run_mv_io.py)
add_python_test(ktgmc_mv_rb2b python/run_mv_rb2b.py)
add_python_test(ktgmc_mv_rb2b_pad python/run_mv_rb2b_pad.py)
add_python_test(ktgmc_mv_degrain python/run_mv_degrain.py)
add_python_test(kfm_deband python/run_kfm_deband.py)
add_python_test(kfm_edgelevel python/run_kfm_edgelevel.py)
add_python_test(kfm_temporalnr python/run_kfm_temporalnr.py)
add_python_test(kfm_mergestatic python/run_kfm_mergestatic.py)
add_python_test(kfm_filterbase python/run_kfm_filterbase.py)
add_python_test(kfm_noiseclip python/run_kfm_noiseclip.py)
add_python_test(kfm_deblock python/run_kfm_deblock.py)
add_python_test(kfm_deblock_qp python/run_kfm_deblock_qp.py)
add_python_test(kfm_deblock_aux python/run_kfm_deblock_aux.py)
add_python_test(kfm_combinganalyze python/run_kfm_combinganalyze.py)
add_python_test(kfm_decombeucf python/run_kfm_decombeucf.py)
add_python_test(avscuda_merge python/run_avscuda_merge.py)
add_python_test(avscuda_filters python/run_avscuda_filters.py)
add_python_test(avscuda_convert python/run_avscuda_convert.py)
add_python_test(avscuda_conditional python/run_avscuda_conditional.py)
add_python_test(avscuda_resample python/run_avscuda_resample.py)
add_python_test(nnedi3_pad python/run_nnedi3_pad.py)
add_python_test(nnedi3_prescreen python/run_nnedi3_prescreen.py)
add_python_test(nnedi3_compute python/run_nnedi3_compute.py)
add_python_test(masktools_lut python/run_masktools_lut.py)
add_python_test(mv_calc_all_sad python/run_mv_calc_all_sad.py)
add_python_test(mv_prepare python/run_mv_prepare.py)
add_python_test(inventory_audit lint/audit_inventory.py)

# Structural parse lint of the .cl kernels (real C parse via lint/oc_shim.h;
# gcc would otherwise treat .cl as a linker input and skip it). Needs a
# POSIX-compatible bash+gcc; on Windows run it from WSL/Git Bash or `make test`
# instead of CTest.
if(NOT WIN32)
  add_test(NAME ktgmc_cl_lint
           COMMAND bash ${CMAKE_SOURCE_DIR}/lint/lint_opencl.sh)
endif()
