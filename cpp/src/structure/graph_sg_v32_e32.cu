/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "structure/graph_impl.cuh"

#include <cugraph/export.hpp>

namespace cugraph {

// SG instantiation

template CUGRAPH_EXPORT class graph_t<int32_t, int32_t, true, false>;
template CUGRAPH_EXPORT class graph_t<int32_t, int32_t, false, false>;
template CUGRAPH_EXPORT class graph_t<int32_t, int32_t, true, false, true>;
template CUGRAPH_EXPORT class graph_t<int32_t, int32_t, false, false, true>;

}  // namespace cugraph
