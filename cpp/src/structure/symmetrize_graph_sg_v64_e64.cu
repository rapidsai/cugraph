/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "structure/symmetrize_graph_impl.cuh"

#include <cugraph/export.hpp>

namespace cugraph {

// SG instantiation

template CUGRAPH_EXPORT std::tuple<graph_t<int64_t, int64_t, true, false>,
                                   std::optional<edge_property_t<int64_t, float>>,
                                   std::optional<vertex_property_t<int64_t, int64_t>>>
symmetrize_graph(raft::handle_t const& handle,
                 graph_t<int64_t, int64_t, true, false>&& graph,
                 std::optional<edge_property_t<int64_t, float>>&& edge_weights,
                 std::optional<vertex_property_t<int64_t, int64_t>>&& renumber_map,
                 bool renumber,
                 bool reciprocal,
                 bool do_expensive_check);

template CUGRAPH_EXPORT std::tuple<graph_t<int64_t, int64_t, true, false>,
                                   std::optional<edge_property_t<int64_t, float>>,
                                   std::optional<rmm::device_uvector<int64_t>>>
symmetrize_graph(raft::handle_t const& handle,
                 graph_t<int64_t, int64_t, true, false>&& graph,
                 std::optional<edge_property_t<int64_t, float>>&& edge_weights,
                 std::optional<rmm::device_uvector<int64_t>>&& renumber_map,
                 bool reciprocal,
                 bool do_expensive_check);

template CUGRAPH_EXPORT std::tuple<graph_t<int64_t, int64_t, false, false>,
                                   std::optional<edge_property_t<int64_t, float>>,
                                   std::optional<vertex_property_t<int64_t, int64_t>>>
symmetrize_graph(raft::handle_t const& handle,
                 graph_t<int64_t, int64_t, false, false>&& graph,
                 std::optional<edge_property_t<int64_t, float>>&& edge_weights,
                 std::optional<vertex_property_t<int64_t, int64_t>>&& renumber_map,
                 bool renumber,
                 bool reciprocal,
                 bool do_expensive_check);

template CUGRAPH_EXPORT std::tuple<graph_t<int64_t, int64_t, false, false>,
                                   std::optional<edge_property_t<int64_t, float>>,
                                   std::optional<rmm::device_uvector<int64_t>>>
symmetrize_graph(raft::handle_t const& handle,
                 graph_t<int64_t, int64_t, false, false>&& graph,
                 std::optional<edge_property_t<int64_t, float>>&& edge_weights,
                 std::optional<rmm::device_uvector<int64_t>>&& renumber_map,
                 bool reciprocal,
                 bool do_expensive_check);

template CUGRAPH_EXPORT std::tuple<graph_t<int64_t, int64_t, true, false>,
                                   std::optional<edge_property_t<int64_t, double>>,
                                   std::optional<vertex_property_t<int64_t, int64_t>>>
symmetrize_graph(raft::handle_t const& handle,
                 graph_t<int64_t, int64_t, true, false>&& graph,
                 std::optional<edge_property_t<int64_t, double>>&& edge_weights,
                 std::optional<vertex_property_t<int64_t, int64_t>>&& renumber_map,
                 bool renumber,
                 bool reciprocal,
                 bool do_expensive_check);

template CUGRAPH_EXPORT std::tuple<graph_t<int64_t, int64_t, true, false>,
                                   std::optional<edge_property_t<int64_t, double>>,
                                   std::optional<rmm::device_uvector<int64_t>>>
symmetrize_graph(raft::handle_t const& handle,
                 graph_t<int64_t, int64_t, true, false>&& graph,
                 std::optional<edge_property_t<int64_t, double>>&& edge_weights,
                 std::optional<rmm::device_uvector<int64_t>>&& renumber_map,
                 bool reciprocal,
                 bool do_expensive_check);

template CUGRAPH_EXPORT std::tuple<graph_t<int64_t, int64_t, false, false>,
                                   std::optional<edge_property_t<int64_t, double>>,
                                   std::optional<vertex_property_t<int64_t, int64_t>>>
symmetrize_graph(raft::handle_t const& handle,
                 graph_t<int64_t, int64_t, false, false>&& graph,
                 std::optional<edge_property_t<int64_t, double>>&& edge_weights,
                 std::optional<vertex_property_t<int64_t, int64_t>>&& renumber_map,
                 bool renumber,
                 bool reciprocal,
                 bool do_expensive_check);

template CUGRAPH_EXPORT std::tuple<graph_t<int64_t, int64_t, false, false>,
                                   std::optional<edge_property_t<int64_t, double>>,
                                   std::optional<rmm::device_uvector<int64_t>>>
symmetrize_graph(raft::handle_t const& handle,
                 graph_t<int64_t, int64_t, false, false>&& graph,
                 std::optional<edge_property_t<int64_t, double>>&& edge_weights,
                 std::optional<rmm::device_uvector<int64_t>>&& renumber_map,
                 bool reciprocal,
                 bool do_expensive_check);

template CUGRAPH_EXPORT std::tuple<graph_t<int64_t, int64_t, true, false>,
                                   std::optional<edge_property_t<int64_t, float>>,
                                   std::optional<vertex_property_t<int64_t, int64_t>>>
symmetrize_graph(raft::handle_t const& handle,
                 graph_view_t<int64_t, int64_t, true, false> const& graph_view,
                 std::optional<edge_property_view_t<int64_t, float const*>> edge_weight_view,
                 std::optional<vertex_property_view_t<int64_t, int64_t const*>> renumber_map,
                 bool renumber,
                 bool reciprocal,
                 bool do_expensive_check);

template CUGRAPH_EXPORT std::tuple<graph_t<int64_t, int64_t, false, false>,
                                   std::optional<edge_property_t<int64_t, float>>,
                                   std::optional<vertex_property_t<int64_t, int64_t>>>
symmetrize_graph(raft::handle_t const& handle,
                 graph_view_t<int64_t, int64_t, false, false> const& graph_view,
                 std::optional<edge_property_view_t<int64_t, float const*>> edge_weight_view,
                 std::optional<vertex_property_view_t<int64_t, int64_t const*>> renumber_map,
                 bool renumber,
                 bool reciprocal,
                 bool do_expensive_check);

template CUGRAPH_EXPORT std::tuple<graph_t<int64_t, int64_t, true, false>,
                                   std::optional<edge_property_t<int64_t, double>>,
                                   std::optional<vertex_property_t<int64_t, int64_t>>>
symmetrize_graph(raft::handle_t const& handle,
                 graph_view_t<int64_t, int64_t, true, false> const& graph_view,
                 std::optional<edge_property_view_t<int64_t, double const*>> edge_weight_view,
                 std::optional<vertex_property_view_t<int64_t, int64_t const*>> renumber_map,
                 bool renumber,
                 bool reciprocal,
                 bool do_expensive_check);

template CUGRAPH_EXPORT std::tuple<graph_t<int64_t, int64_t, false, false>,
                                   std::optional<edge_property_t<int64_t, double>>,
                                   std::optional<vertex_property_t<int64_t, int64_t>>>
symmetrize_graph(raft::handle_t const& handle,
                 graph_view_t<int64_t, int64_t, false, false> const& graph_view,
                 std::optional<edge_property_view_t<int64_t, double const*>> edge_weight_view,
                 std::optional<vertex_property_view_t<int64_t, int64_t const*>> renumber_map,
                 bool renumber,
                 bool reciprocal,
                 bool do_expensive_check);

}  // namespace cugraph
