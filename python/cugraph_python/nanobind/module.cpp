/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/*
 * Entry point of the `_native` extension. It only registers subsystems; the bindings themselves
 * live in the *_py.cpp files beside this one, and the C++ they call lives in ../src.
 */
#include "common.hpp"

NB_MODULE(_native, m)
{
  m.doc() = "cugraph_python prototype: nanobind bindings for libcugraph";

  namespace bindings = cugraph_python::bindings;

  bindings::init_context(m);
  bindings::init_array(m);
  bindings::init_graph(m);
  bindings::init_traversal(m);
  bindings::init_link_analysis(m);
  bindings::init_community(m);
  bindings::init_sampling(m);
}
