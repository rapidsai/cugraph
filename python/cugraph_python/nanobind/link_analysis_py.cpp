/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "common.hpp"

namespace cugraph_python::bindings {

void init_link_analysis(nb::module_& m)
{
  m.def("pagerank",
        &pagerank,
        "graph"_a,
        "weights"_a = nb::none(),
        "alpha"_a,
        "epsilon"_a,
        "max_iterations"_a,
        "do_expensive_check"_a = false,
        nb::call_guard<nb::gil_scoped_release>());
}

}  // namespace cugraph_python::bindings
