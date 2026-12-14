# =============================================================================
# cmake-format: off
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# cmake-format: on
# =============================================================================

# The extension is one target: the bindings in ../nanobind (one registration file per subsystem,
# tied together by module.cpp) plus the CUDA glue in this directory.
#
# NB_STATIC links libnanobind statically so the wheel does not depend on a shared nanobind.
# PROTECT_STACK keeps stack protection that nanobind would otherwise strip, and NOMINSIZE keeps
# the bindings optimized for speed rather than size. cuCIM builds its module the same way.
set(NANOBIND_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../nanobind")

nanobind_add_module(
  _native STABLE_ABI NB_STATIC PROTECT_STACK NOMINSIZE
  ${NANOBIND_DIR}/module.cpp
  ${NANOBIND_DIR}/context_py.cpp
  ${NANOBIND_DIR}/array_py.cpp
  ${NANOBIND_DIR}/graph_py.cpp
  ${NANOBIND_DIR}/traversal_py.cpp
  ${NANOBIND_DIR}/link_analysis_py.cpp
  ${NANOBIND_DIR}/community_py.cpp
  ${NANOBIND_DIR}/sampling_py.cpp
  construction.cu
  traversal.cu
  link_analysis.cu
  community.cu
  sampling.cu
)

target_compile_features(_native PRIVATE cxx_std_20)
target_include_directories(
  _native PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${NANOBIND_DIR} ${DLPACK_INCLUDE_DIR}
)
target_link_libraries(_native PRIVATE cugraph::cugraph CUDA::cudart)

# Export only PyInit__native. Hidden visibility applies to C++ and CUDA sources alike, and hides
# the symbols of inline functions and template instantiations, so none of the glue or libcugraph
# template code leaks out of the extension. The CUDA preset is set explicitly because
# CMake does not derive it from the C++ one.
#
# The extension searches $ORIGIN, matching rapids_cython_create_modules. libcugraph itself is
# loaded by libcugraph.load_library() before this module is imported.
set_target_properties(
  _native
  PROPERTIES CUDA_STANDARD 20
             CUDA_STANDARD_REQUIRED ON
             CXX_VISIBILITY_PRESET hidden
             CUDA_VISIBILITY_PRESET hidden
             VISIBILITY_INLINES_HIDDEN ON
             INSTALL_RPATH "$ORIGIN"
)

install(TARGETS _native LIBRARY DESTINATION cugraph_python)
