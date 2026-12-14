/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/*
 * Shared includes and registration entry points for the `_native` extension module.
 *
 * Every translation unit in this directory includes this header, so the STL type casters are
 * visible everywhere and always the same set. Each *_py.cpp file registers one subsystem.
 * module.cpp calls them in dependency order: a type must be registered before any signature
 * that mentions it.
 */
#pragma once

#include "cugraph_python.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;
using namespace nb::literals;

namespace cugraph_python::bindings {

/** Context and RngState. */
void init_context(nb::module_& m);

/** DeviceArray and its DLPack export. */
void init_array(nb::module_& m);

/** Graph construction: OwnedCOO, Graph, EdgeProperty(ies), and the create/copy entry points. */
void init_graph(nb::module_& m);

/** Traversal: PreparedVertices, prepare_vertices, bfs. */
void init_traversal(nb::module_& m);

/** Link analysis: pagerank. */
void init_link_analysis(nb::module_& m);

/** Community detection: leiden. */
void init_community(nb::module_& m);

/** Sampling: options, enums, neighbor_sample. */
void init_sampling(nb::module_& m);

}  // namespace cugraph_python::bindings
