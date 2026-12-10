/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "common.hpp"

#include <cstdint>

namespace cugraph_python::bindings {

void init_context(nb::module_& m)
{
  nb::class_<context_t>(m, "Context", "Execution context. Owns the raft handle and CUDA stream.")
    .def(nb::init<>(), "Create an execution context.");

  nb::class_<rng_state_t>(m, "RngState", "Host RNG state. Sampling and Leiden update it in place.")
    .def(nb::init<std::uint64_t>(), "seed"_a)
    .def_prop_ro("seed", &rng_state_t::seed)
    .def_prop_ro("base_subsequence", &rng_state_t::base_subsequence);
}

}  // namespace cugraph_python::bindings
