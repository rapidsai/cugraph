/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "structure/graph_utils_impl.cuh"

#include <cugraph/export.hpp>

namespace cugraph {

// SG instantiation

// compute_in_degrees

template CUGRAPH_EXPORT vertex_property_t<int64_t, int64_t> compute_in_degrees(
  raft::handle_t const& handle,
  graph_view_t<int64_t, int64_t, true, false> const& graph_view,
  bool do_expensive_check);

template CUGRAPH_EXPORT vertex_property_t<int64_t, int64_t> compute_in_degrees(
  raft::handle_t const& handle,
  graph_view_t<int64_t, int64_t, false, false> const& graph_view,
  bool do_expensive_check);

// compute_out_degrees

template CUGRAPH_EXPORT vertex_property_t<int64_t, int64_t> compute_out_degrees(
  raft::handle_t const& handle,
  graph_view_t<int64_t, int64_t, true, false> const& graph_view,
  bool do_expensive_check);

template CUGRAPH_EXPORT vertex_property_t<int64_t, int64_t> compute_out_degrees(
  raft::handle_t const& handle,
  graph_view_t<int64_t, int64_t, false, false> const& graph_view,
  bool do_expensive_check);

// compute_max_in_degree

template CUGRAPH_EXPORT int64_t
compute_max_in_degree(raft::handle_t const& handle,
                      graph_view_t<int64_t, int64_t, true, false> const& graph_view,
                      bool do_expensive_check);

template CUGRAPH_EXPORT int64_t
compute_max_in_degree(raft::handle_t const& handle,
                      graph_view_t<int64_t, int64_t, false, false> const& graph_view,
                      bool do_expensive_check);

// compute_max_out_degree

template CUGRAPH_EXPORT int64_t
compute_max_out_degree(raft::handle_t const& handle,
                       graph_view_t<int64_t, int64_t, true, false> const& graph_view,
                       bool do_expensive_check);

template CUGRAPH_EXPORT int64_t
compute_max_out_degree(raft::handle_t const& handle,
                       graph_view_t<int64_t, int64_t, false, false> const& graph_view,
                       bool do_expensive_check);

// count_self_loops

template CUGRAPH_EXPORT int64_t
count_self_loops(raft::handle_t const& handle,
                 graph_view_t<int64_t, int64_t, true, false> const& graph_view,
                 bool do_expensive_check);

template CUGRAPH_EXPORT int64_t
count_self_loops(raft::handle_t const& handle,
                 graph_view_t<int64_t, int64_t, false, false> const& graph_view,
                 bool do_expensive_check);

// count_multi_edges

template CUGRAPH_EXPORT int64_t
count_multi_edges(raft::handle_t const& handle,
                  graph_view_t<int64_t, int64_t, true, false> const& graph_view,
                  bool do_expensive_check);

template CUGRAPH_EXPORT int64_t
count_multi_edges(raft::handle_t const& handle,
                  graph_view_t<int64_t, int64_t, false, false> const& graph_view,
                  bool do_expensive_check);

// query_edge_existence

template CUGRAPH_EXPORT rmm::device_uvector<bool> query_edge_existence(
  raft::handle_t const& handle,
  graph_view_t<int64_t, int64_t, true, false> const& graph_view,
  raft::device_span<int64_t const> edge_srcs,
  raft::device_span<int64_t const> edge_dsts,
  bool do_expensive_check);

template CUGRAPH_EXPORT rmm::device_uvector<bool> query_edge_existence(
  raft::handle_t const& handle,
  graph_view_t<int64_t, int64_t, false, false> const& graph_view,
  raft::device_span<int64_t const> edge_srcs,
  raft::device_span<int64_t const> edge_dsts,
  bool do_expensive_check);

// compute_edge_multiplicities

template CUGRAPH_EXPORT rmm::device_uvector<int64_t> compute_edge_multiplicities(
  raft::handle_t const& handle,
  graph_view_t<int64_t, int64_t, true, false> const& graph_view,
  raft::device_span<int64_t const> edge_srcs,
  raft::device_span<int64_t const> edge_dsts,
  bool do_expensive_check);

template CUGRAPH_EXPORT rmm::device_uvector<int64_t> compute_edge_multiplicities(
  raft::handle_t const& handle,
  graph_view_t<int64_t, int64_t, false, false> const& graph_view,
  raft::device_span<int64_t const> edge_srcs,
  raft::device_span<int64_t const> edge_dsts,
  bool do_expensive_check);

// compute_in_weight_sums

template CUGRAPH_EXPORT rmm::device_uvector<float>
compute_in_weight_sums<int64_t, int64_t, float, false, false>(
  raft::handle_t const& handle,
  graph_view_t<int64_t, int64_t, false, false> const& graph_view,
  edge_property_view_t<int64_t, float const*> edge_weight_view);

template CUGRAPH_EXPORT rmm::device_uvector<float>
compute_in_weight_sums<int64_t, int64_t, float, true, false>(
  raft::handle_t const& handle,
  graph_view_t<int64_t, int64_t, true, false> const& graph_view,
  edge_property_view_t<int64_t, float const*> edge_weight_view);

template CUGRAPH_EXPORT rmm::device_uvector<double>
compute_in_weight_sums<int64_t, int64_t, double, false, false>(
  raft::handle_t const& handle,
  graph_view_t<int64_t, int64_t, false, false> const& graph_view,
  edge_property_view_t<int64_t, double const*> edge_weight_view);

template CUGRAPH_EXPORT rmm::device_uvector<double>
compute_in_weight_sums<int64_t, int64_t, double, true, false>(
  raft::handle_t const& handle,
  graph_view_t<int64_t, int64_t, true, false> const& graph_view,
  edge_property_view_t<int64_t, double const*> edge_weight_view);

template CUGRAPH_EXPORT vertex_property_t<int64_t, float>
compute_in_weight_sums<int64_t, int64_t, float, false, false>(
  raft::handle_t const& handle,
  graph_view_t<int64_t, int64_t, false, false> const& graph_view,
  edge_property_view_t<int64_t, float const*> edge_weight_view,
  bool do_expensive_check);

template CUGRAPH_EXPORT vertex_property_t<int64_t, float>
compute_in_weight_sums<int64_t, int64_t, float, true, false>(
  raft::handle_t const& handle,
  graph_view_t<int64_t, int64_t, true, false> const& graph_view,
  edge_property_view_t<int64_t, float const*> edge_weight_view,
  bool do_expensive_check);

template CUGRAPH_EXPORT vertex_property_t<int64_t, double>
compute_in_weight_sums<int64_t, int64_t, double, false, false>(
  raft::handle_t const& handle,
  graph_view_t<int64_t, int64_t, false, false> const& graph_view,
  edge_property_view_t<int64_t, double const*> edge_weight_view,
  bool do_expensive_check);

template CUGRAPH_EXPORT vertex_property_t<int64_t, double>
compute_in_weight_sums<int64_t, int64_t, double, true, false>(
  raft::handle_t const& handle,
  graph_view_t<int64_t, int64_t, true, false> const& graph_view,
  edge_property_view_t<int64_t, double const*> edge_weight_view,
  bool do_expensive_check);

// compute_out_weight_sums

template CUGRAPH_EXPORT rmm::device_uvector<float>
compute_out_weight_sums<int64_t, int64_t, float, false, false>(
  raft::handle_t const& handle,
  graph_view_t<int64_t, int64_t, false, false> const& graph_view,
  edge_property_view_t<int64_t, float const*> edge_weight_view);

template CUGRAPH_EXPORT rmm::device_uvector<float>
compute_out_weight_sums<int64_t, int64_t, float, true, false>(
  raft::handle_t const& handle,
  graph_view_t<int64_t, int64_t, true, false> const& graph_view,
  edge_property_view_t<int64_t, float const*> edge_weight_view);

template CUGRAPH_EXPORT rmm::device_uvector<double>
compute_out_weight_sums<int64_t, int64_t, double, false, false>(
  raft::handle_t const& handle,
  graph_view_t<int64_t, int64_t, false, false> const& graph_view,
  edge_property_view_t<int64_t, double const*> edge_weight_view);

template CUGRAPH_EXPORT rmm::device_uvector<double>
compute_out_weight_sums<int64_t, int64_t, double, true, false>(
  raft::handle_t const& handle,
  graph_view_t<int64_t, int64_t, true, false> const& graph_view,
  edge_property_view_t<int64_t, double const*> edge_weight_view);

template CUGRAPH_EXPORT vertex_property_t<int64_t, float>
compute_out_weight_sums<int64_t, int64_t, float, false, false>(
  raft::handle_t const& handle,
  graph_view_t<int64_t, int64_t, false, false> const& graph_view,
  edge_property_view_t<int64_t, float const*> edge_weight_view,
  bool do_expensive_check);

template CUGRAPH_EXPORT vertex_property_t<int64_t, float>
compute_out_weight_sums<int64_t, int64_t, float, true, false>(
  raft::handle_t const& handle,
  graph_view_t<int64_t, int64_t, true, false> const& graph_view,
  edge_property_view_t<int64_t, float const*> edge_weight_view,
  bool do_expensive_check);

template CUGRAPH_EXPORT vertex_property_t<int64_t, double>
compute_out_weight_sums<int64_t, int64_t, double, false, false>(
  raft::handle_t const& handle,
  graph_view_t<int64_t, int64_t, false, false> const& graph_view,
  edge_property_view_t<int64_t, double const*> edge_weight_view,
  bool do_expensive_check);

template CUGRAPH_EXPORT vertex_property_t<int64_t, double>
compute_out_weight_sums<int64_t, int64_t, double, true, false>(
  raft::handle_t const& handle,
  graph_view_t<int64_t, int64_t, true, false> const& graph_view,
  edge_property_view_t<int64_t, double const*> edge_weight_view,
  bool do_expensive_check);

// compute_max_in_weight_sum

template CUGRAPH_EXPORT float compute_max_in_weight_sum<int64_t, int64_t, float, false, false>(
  raft::handle_t const& handle,
  graph_view_t<int64_t, int64_t, false, false> const& graph_view,
  edge_property_view_t<int64_t, float const*> edge_weight_view,
  bool do_expensive_check);

template CUGRAPH_EXPORT float compute_max_in_weight_sum<int64_t, int64_t, float, true, false>(
  raft::handle_t const& handle,
  graph_view_t<int64_t, int64_t, true, false> const& graph_view,
  edge_property_view_t<int64_t, float const*> edge_weight_view,
  bool do_expensive_check);

template CUGRAPH_EXPORT double compute_max_in_weight_sum<int64_t, int64_t, double, false, false>(
  raft::handle_t const& handle,
  graph_view_t<int64_t, int64_t, false, false> const& graph_view,
  edge_property_view_t<int64_t, double const*> edge_weight_view,
  bool do_expensive_check);

template CUGRAPH_EXPORT double compute_max_in_weight_sum<int64_t, int64_t, double, true, false>(
  raft::handle_t const& handle,
  graph_view_t<int64_t, int64_t, true, false> const& graph_view,
  edge_property_view_t<int64_t, double const*> edge_weight_view,
  bool do_expensive_check);

// compute_max_out_weight_sum

template CUGRAPH_EXPORT float compute_max_out_weight_sum<int64_t, int64_t, float, false, false>(
  raft::handle_t const& handle,
  graph_view_t<int64_t, int64_t, false, false> const& graph_view,
  edge_property_view_t<int64_t, float const*> edge_weight_view,
  bool do_expensive_check);

template CUGRAPH_EXPORT float compute_max_out_weight_sum<int64_t, int64_t, float, true, false>(
  raft::handle_t const& handle,
  graph_view_t<int64_t, int64_t, true, false> const& graph_view,
  edge_property_view_t<int64_t, float const*> edge_weight_view,
  bool do_expensive_check);

template CUGRAPH_EXPORT double compute_max_out_weight_sum<int64_t, int64_t, double, false, false>(
  raft::handle_t const& handle,
  graph_view_t<int64_t, int64_t, false, false> const& graph_view,
  edge_property_view_t<int64_t, double const*> edge_weight_view,
  bool do_expensive_check);

template CUGRAPH_EXPORT double compute_max_out_weight_sum<int64_t, int64_t, double, true, false>(
  raft::handle_t const& handle,
  graph_view_t<int64_t, int64_t, true, false> const& graph_view,
  edge_property_view_t<int64_t, double const*> edge_weight_view,
  bool do_expensive_check);

// compute_total_edge_weight

template CUGRAPH_EXPORT float compute_total_edge_weight<int64_t, int64_t, float, false, false>(
  raft::handle_t const& handle,
  graph_view_t<int64_t, int64_t, false, false> const& graph_view,
  edge_property_view_t<int64_t, float const*> edge_weight_view,
  bool do_expensive_check);

template CUGRAPH_EXPORT float compute_total_edge_weight<int64_t, int64_t, float, true, false>(
  raft::handle_t const& handle,
  graph_view_t<int64_t, int64_t, true, false> const& graph_view,
  edge_property_view_t<int64_t, float const*> edge_weight_view,
  bool do_expensive_check);

template CUGRAPH_EXPORT double compute_total_edge_weight<int64_t, int64_t, double, false, false>(
  raft::handle_t const& handle,
  graph_view_t<int64_t, int64_t, false, false> const& graph_view,
  edge_property_view_t<int64_t, double const*> edge_weight_view,
  bool do_expensive_check);

template CUGRAPH_EXPORT double compute_total_edge_weight<int64_t, int64_t, double, true, false>(
  raft::handle_t const& handle,
  graph_view_t<int64_t, int64_t, true, false> const& graph_view,
  edge_property_view_t<int64_t, double const*> edge_weight_view,
  bool do_expensive_check);

}  // namespace cugraph
