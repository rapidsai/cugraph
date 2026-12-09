/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "common.hpp"

namespace cugraph_python::bindings {

void init_community(nb::module_& m)
{
  m.def("leiden",
        &leiden,
        "graph"_a,
        "rng_state"_a,
        "weights"_a = nb::none(),
        "max_level"_a,
        "resolution"_a,
        "theta"_a,
        "do_expensive_check"_a = false,
        nb::call_guard<nb::gil_scoped_release>());
}

}  // namespace cugraph_python::bindings
