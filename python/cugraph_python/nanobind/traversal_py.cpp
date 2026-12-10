/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "common.hpp"

namespace cugraph_python::bindings {

void init_traversal(nb::module_& m)
{
  nb::class_<prepared_vertices_t>(m, "PreparedVertices")
    .def("number_of_vertices", &prepared_vertices_t::number_of_vertices);

  m.def("prepare_vertices",
        &prepare_vertices,
        "graph"_a,
        "external_ids"_a,
        "do_expensive_check"_a = false,
        nb::call_guard<nb::gil_scoped_release>());

  m.def("bfs",
        &bfs,
        "graph"_a,
        "starts"_a,
        "compute_predecessors"_a = false,
        "do_expensive_check"_a   = false,
        nb::call_guard<nb::gil_scoped_release>());
}

}  // namespace cugraph_python::bindings
