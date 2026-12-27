# Copyright (C) 2022, Xilinx Inc. All rights reserved.
# Copyright (C) 2022, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

cmake_minimum_required(VERSION 3.10)

if(POLICY CMP0068)
  cmake_policy(SET CMP0068 NEW)
  set(CMAKE_BUILD_WITH_INSTALL_NAME_DIR ON)
endif()

if(POLICY CMP0075)
  cmake_policy(SET CMP0075 NEW)
endif()

if(POLICY CMP0077)
  cmake_policy(SET CMP0077 NEW)
endif()

project(air LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED YES)

find_package(MLIR REQUIRED CONFIG)
find_package(Python3 COMPONENTS Interpreter)

if(AIR_ENABLE_AIE)
  if(NOT AIE_BINARY_DIR)
    find_package(AIE REQUIRED CONFIG)
  endif()
  find_package(Vitis 2023.2 COMPONENTS AIE AIE2)
endif()

if(NOT AIR_BINARY_DIR)
  find_package(AIR REQUIRED CONFIG)
endif()

find_package(XRT)

message(STATUS "Using MLIRConfig.cmake in: ${MLIR_DIR}")
message(STATUS "Using LLVMConfig.cmake in: ${LLVM_DIR}")
if(AIR_ENABLE_AIE)
  message(STATUS "Using AIEConfig.cmake in: ${AIE_DIR}")
endif()
message(STATUS "Using AIRConfig.cmake in: ${AIR_DIR}")

option(LLVM_INCLUDE_TOOLS "Generate build targets for the LLVM tools." ON)
option(LLVM_BUILD_TOOLS "Build the LLVM tools. If OFF, just generate build targets." ON)

# ON: build and run end-to-end tests
# OFF: build only
option(ENABLE_RUN_XRT_TESTS "Run end-to-end tests on Ryzen AI with XRT" OFF)

set(LLVM_RUNTIME_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/bin)
set(LLVM_LIBRARY_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/lib)
set(MLIR_BINARY_DIR ${CMAKE_BINARY_DIR})

set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})

list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")
list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")

include(TableGen)
include(AddLLVM)
include(AddMLIR)
include(HandleLLVMOptions)

include_directories(${LLVM_INCLUDE_DIRS})
include_directories(${MLIR_INCLUDE_DIRS})
include_directories(${PROJECT_SOURCE_DIR}/include)
include_directories(${PROJECT_BINARY_DIR}/include)
add_definitions(${LLVM_DEFINITIONS})

set(ENABLE_CHESS_TESTS ON CACHE BOOL "Enable backend tests using xchesscc")

set(AIR_TEST_LIT_ARGS "-sv --timeout 1000 --time-tests --order=random")

configure_lit_site_cfg(
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.site.cfg.py.in
  ${CMAKE_CURRENT_BINARY_DIR}/lit.site.cfg.py
  MAIN_CONFIG
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.cfg.py
  )

set(TEST_DEPENDS
  FileCheck count not
  )

# Peano-only test suite (non-LLM peano tests; filtered by filename suffix).
# LLM tests are handled by the dedicated targets below so they can use -j1
# (sequential) to avoid concurrent NPU inference OOM crashes.
add_lit_testsuite(check-programming-examples-peano "Running AIR programming examples (Peano backend only)"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS ${TEST_DEPENDS}
  ARGS ${AIR_TEST_LIT_ARGS} --filter "peano" --filter-out "llms/"
)
set_target_properties(check-programming-examples-peano PROPERTIES FOLDER "Tests")

# Chess-only test suite
add_lit_testsuite(check-programming-examples-chess "Running AIR programming examples (Chess backend only)"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS ${TEST_DEPENDS}
  ARGS ${AIR_TEST_LIT_ARGS} --filter "chess"
)
set_target_properties(check-programming-examples-chess PROPERTIES FOLDER "Tests")

# Unfiltered full test suite
add_lit_testsuite(check-programming-examples "Running AIR programming examples (all backends)"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS ${TEST_DEPENDS}
  ARGS ${AIR_TEST_LIT_ARGS}
)
set_target_properties(check-programming-examples PROPERTIES FOLDER "Tests")

# LLM compile-only suite: all models, no HF download, no NPU dispatch.
# Matched by path (llms/.*/run_npu2_compile) so lit filename need NOT carry
# any backend suffix. Sequential (-j1) because concurrent LLM compilations
# can exhaust host memory on CI runners.
add_lit_testsuite(check-programming-examples-llms-compile
  "Running LLM compile-only tests (all models, sequential)"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS ${TEST_DEPENDS}
  ARGS ${AIR_TEST_LIT_ARGS} -j1 --filter "llms/.*/run_npu2_compile"
)
set_target_properties(check-programming-examples-llms-compile PROPERTIES FOLDER "Tests")

# LLM compile-only suite: llama32_1b only (fast PR gate, always runs in CI).
add_lit_testsuite(check-programming-examples-llms-compile-llama32_1b
  "Running LLM compile test: llama32_1b only (PR gate)"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS ${TEST_DEPENDS}
  ARGS ${AIR_TEST_LIT_ARGS} -j1 --filter "llms/llama32_1b/run_npu2_compile"
)
set_target_properties(check-programming-examples-llms-compile-llama32_1b PROPERTIES FOLDER "Tests")

# LLM decode-geometry self-check: the one LLM target cheap enough to be a PR
# gate. Pure Python -- imports the decode builders and checks the derived host
# BO sizes against expected values -- so it needs no NPU, no weights and no
# secrets, and takes seconds rather than the minutes a compile does. It is the
# gate that would have caught #1989's dropped MULTIBLK constant in PR CI
# instead of in two consecutive nightly sweeps. Not -j1: nothing here touches
# the device, and there is only one test.
add_lit_testsuite(check-programming-examples-llms-geometry
  "Running LLM decode-geometry self-check (no NPU, no weights)"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS ${TEST_DEPENDS}
  ARGS ${AIR_TEST_LIT_ARGS} --filter "llms/bench/run_geometry_check"
)
set_target_properties(check-programming-examples-llms-geometry PROPERTIES FOLDER "Tests")

# LLM host-side unit tests (run_host_checks.lit): pure Python against an
# example's host logic, so like the geometry check they need no NPU, no weights
# and no compile, and can gate PRs.
add_lit_testsuite(check-programming-examples-llms-host
  "Running LLM host-side unit tests (no NPU, no weights)"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS ${TEST_DEPENDS}
  ARGS ${AIR_TEST_LIT_ARGS} --filter "llms/.*/run_host_checks"
)
set_target_properties(check-programming-examples-llms-host PROPERTIES FOLDER "Tests")

# LLM verify suite: all models, requires hf_token + NPU.
# Sequential (-j1) mandatory — concurrent LLM inference causes NPU OOM.
# Not invoked in PR CI (hf_token unavailable in fork PRs); run by repo
# owners via workflow_dispatch or post-merge CI with secrets available.
add_lit_testsuite(check-programming-examples-llms-verify
  "Running LLM end-to-end verify tests (all models, hf_token required, sequential)"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS ${TEST_DEPENDS}
  ARGS ${AIR_TEST_LIT_ARGS} -j1 --filter "llms/.*/run_npu2_verify"
)
set_target_properties(check-programming-examples-llms-verify PROPERTIES FOLDER "Tests")

# LLM profiling suite: all models, requires hf_token + NPU. Compiles then
# profiles each model, emitting <model>.perf.json (TTFT + decode tok/s) next to
# the run. Sequential (-j1) — concurrent LLM inference causes NPU OOM. Not a PR
# gate (needs secrets + the dedicated perf runner); driven by the nightly perf
# workflow. Correctness is gated separately by the verify suite above.
add_lit_testsuite(check-programming-examples-llms-profile
  "Running LLM profiling (all models, hf_token required, sequential)"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS ${TEST_DEPENDS}
  ARGS ${AIR_TEST_LIT_ARGS} -j1 --filter "llms/.*/run_npu2_profile"
)
set_target_properties(check-programming-examples-llms-profile PROPERTIES FOLDER "Tests")

# LLM decode-throughput sweep: tok/s against context length, for the
# fused-decode models only (the others have no bench_decode path). The profile
# suite above captures one point, at the profile prompt's ~6 tokens of context;
# decode throughput is dominated by KV streaming and falls ~12x from 1k to 128k,
# so that point cannot see a KV-path regression. This walks the axis.
# Decode-only and synthetic — latency, never correctness. Sequential (-j1) for
# the same NPU-OOM reason; driven by the nightly perf workflow.
add_lit_testsuite(check-programming-examples-llms-sweep
  "Running LLM decode tok/s-vs-context sweeps (fused-decode models, sequential)"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS ${TEST_DEPENDS}
  ARGS ${AIR_TEST_LIT_ARGS} -j1 --filter "llms/.*/run_npu2_sweep"
)
set_target_properties(check-programming-examples-llms-sweep PROPERTIES FOLDER "Tests")

# LLM prefill-latency sweep: TTFT against the PADDED prefill length, for the
# models with a profile-prefill target. The other axis from the decode sweep
# above: that one walks KV depth, this one walks the length the prefill ELFs are
# built for, which is what TTFT scales with. Not the prompt length -- the prompt
# is padded to the built length, so at a fixed engine TTFT is flat. Unlike the
# decode sweep this needs real weights (hf_token) because a prefill is a
# prefill. Latency, never correctness. Sequential (-j1), same NPU-OOM reason.
add_lit_testsuite(check-programming-examples-llms-prefill-sweep
  "Running LLM prefill TTFT-vs-length sweeps (sequential)"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS ${TEST_DEPENDS}
  ARGS ${AIR_TEST_LIT_ARGS} -j1 --filter "llms/.*/run_npu2_prefill_sweep"
)
set_target_properties(check-programming-examples-llms-prefill-sweep PROPERTIES FOLDER "Tests")

# LLM accuracy: teacher-forced PPL + KL divergence of each model's NPU decode
# and prefill paths against its reference on wikitext-2 (verify/accuracy.py),
# emitting <model>.*.accuracy.json. Informational -- the verify suite is the
# correctness gate. Needs real weights and the wikitext-2 set in the HF cache.
# Sequential (-j1), same NPU-OOM reason as above.
add_lit_testsuite(check-programming-examples-llms-accuracy
  "Running LLM accuracy (PPL / KL divergence vs reference, sequential)"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS ${TEST_DEPENDS}
  ARGS ${AIR_TEST_LIT_ARGS} -j1 --timeout 3600 --filter "llms/.*/run_npu2_accuracy"
)
set_target_properties(check-programming-examples-llms-accuracy PROPERTIES FOLDER "Tests")

# LLM task scores: GSM8K and MMLU (lm-evaluation-harness) of each model on the
# NPU and on its HF reference, paired per item (verify/lm_eval_npu.py), emitting
# <model>.*.tasks.json. Informational, like the accuracy suite. Needs the
# datasets in the HF cache and verify/requirements.txt. Sequential (-j1).
add_lit_testsuite(check-programming-examples-llms-tasks
  "Running LLM task scores (GSM8K / MMLU vs reference, sequential)"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS ${TEST_DEPENDS}
  ARGS ${AIR_TEST_LIT_ARGS} -j1 --timeout 14400 --filter "llms/.*/run_npu2_tasks"
)
set_target_properties(check-programming-examples-llms-tasks PROPERTIES FOLDER "Tests")

# Matched-cohort studies are kept separate from short-prompt profile history.
add_lit_testsuite(check-programming-examples-llms-full20
  "Running nightly paired LLM Full20 studies (sequential)"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS ${TEST_DEPENDS}
  ARGS ${AIR_TEST_LIT_ARGS} -j1 --timeout 3600 --filter "llms/.*/run_npu2_full20"
)
set_target_properties(check-programming-examples-llms-full20 PROPERTIES FOLDER "Tests")

add_lit_testsuite(check-programming-examples-llms-full80
  "Running optional paired LLM Full80 studies (sequential)"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS ${TEST_DEPENDS}
  ARGS ${AIR_TEST_LIT_ARGS} -j1 --timeout 10800 -D dflash_full80=1 --filter "llms/.*/run_npu2_full80"
)
set_target_properties(check-programming-examples-llms-full80 PROPERTIES FOLDER "Tests")

add_dependencies(check-all check-programming-examples)

# The programming guide's designs are tested under this configuration.
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../programming_guide
  ${CMAKE_BINARY_DIR}/programming_guide)
