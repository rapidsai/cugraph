/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cugraph/edge_src_dst_property.hpp>
#include <cugraph/graph_functions.hpp>
#include <cugraph/graph_view.hpp>
#include <cugraph/prims/per_v_transform_reduce_incoming_outgoing_e.cuh>
#include <cugraph/prims/reduce_op.cuh>
#include <cugraph/prims/transform_reduce_e.cuh>
#include <cugraph/utilities/error.hpp>

#include <raft/core/handle.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_scalar.hpp>

#include <thrust/extrema.h>

#include <type_traits>

namespace cugraph {

namespace {

template <bool major,
          typename vertex_t,
          typename edge_t,
          typename weight_t,
          bool store_transposed,
          bool multi_gpu>
rmm::device_uvector<weight_t> compute_weight_sums(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  edge_property_view_t<edge_t, weight_t const*> edge_weight_view)
{
  rmm::device_uvector<weight_t> weight_sums(graph_view.local_vertex_partition_range_size(),
                                            handle.get_stream());
  if (major == store_transposed) {
    per_v_transform_reduce_incoming_e(
      handle,
      graph_view,
      edge_src_dummy_property_t{}.view(),
      edge_dst_dummy_property_t{}.view(),
      edge_weight_view,
      [] __device__(vertex_t, vertex_t, auto, auto, weight_t w) { return w; },
      weight_t{0.0},
      reduce_op::plus<weight_t>{},
      vertex_property_view_t{weight_sums.data(), graph_view.local_vertex_partition_range_size()});
  } else {
    per_v_transform_reduce_outgoing_e(
      handle,
      graph_view,
      edge_src_dummy_property_t{}.view(),
      edge_dst_dummy_property_t{}.view(),
      edge_weight_view,
      [] __device__(vertex_t, vertex_t, auto, auto, weight_t w) { return w; },
      weight_t{0.0},
      reduce_op::plus<weight_t>{},
      vertex_property_view_t{weight_sums.data(), graph_view.local_vertex_partition_range_size()});
  }

  return weight_sums;
}

}  // namespace

template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
vertex_property_t<vertex_t, edge_t> compute_in_degrees(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  bool do_expensive_check)
{
  if (do_expensive_check) { /* currently, nothing to do */
  }
  return vertex_property_t<vertex_t, edge_t>(graph_view.compute_in_degrees(handle),
                                             graph_view.local_vertex_partition_range_size());
}

template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
vertex_property_t<vertex_t, edge_t> compute_out_degrees(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  bool do_expensive_check)
{
  if (do_expensive_check) { /* currently, nothing to do */
  }
  return vertex_property_t<vertex_t, edge_t>(graph_view.compute_out_degrees(handle),
                                             graph_view.local_vertex_partition_range_size());
}

template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
edge_t compute_max_in_degree(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  bool do_expensive_check)
{
  if (do_expensive_check) { /* currently, nothing to do */
  }
  return graph_view.compute_max_in_degree(handle);
}

template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
edge_t compute_max_out_degree(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  bool do_expensive_check)
{
  if (do_expensive_check) { /* currently, nothing to do */
  }
  return graph_view.compute_max_out_degree(handle);
}

template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
edge_t count_self_loops(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  bool do_expensive_check)
{
  if (do_expensive_check) { /* currently, nothing to do */
  }
  return graph_view.count_self_loops(handle);
}

template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
edge_t count_multi_edges(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  bool do_expensive_check)
{
  if (do_expensive_check) { /* currently, nothing to do */
  }
  return graph_view.count_multi_edges(handle);
}

template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
rmm::device_uvector<bool> query_edge_existence(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  raft::device_span<vertex_t const> edge_srcs,
  raft::device_span<vertex_t const> edge_dsts,
  bool do_expensive_check)
{
  return graph_view.has_edge(handle, edge_srcs, edge_dsts, do_expensive_check);
}

template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
rmm::device_uvector<edge_t> compute_edge_multiplicities(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  raft::device_span<vertex_t const> edge_srcs,
  raft::device_span<vertex_t const> edge_dsts,
  bool do_expensive_check)
{
  return graph_view.compute_multiplicity(handle, edge_srcs, edge_dsts, do_expensive_check);
}

template <typename vertex_t,
          typename edge_t,
          typename weight_t,
          bool store_transposed,
          bool multi_gpu>
rmm::device_uvector<weight_t> compute_in_weight_sums(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  edge_property_view_t<edge_t, weight_t const*> edge_weight_view)
{
  if (store_transposed) {
    return compute_weight_sums<true>(handle, graph_view, edge_weight_view);
  } else {
    return compute_weight_sums<false>(handle, graph_view, edge_weight_view);
  }
}

template <typename vertex_t,
          typename edge_t,
          typename weight_t,
          bool store_transposed,
          bool multi_gpu>
rmm::device_uvector<weight_t> compute_out_weight_sums(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  edge_property_view_t<edge_t, weight_t const*> edge_weight_view)
{
  if (store_transposed) {
    return compute_weight_sums<false>(handle, graph_view, edge_weight_view);
  } else {
    return compute_weight_sums<true>(handle, graph_view, edge_weight_view);
  }
}

template <typename vertex_t,
          typename edge_t,
          typename weight_t,
          bool store_transposed,
          bool multi_gpu>
vertex_property_t<vertex_t, weight_t> compute_in_weight_sums(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  edge_property_view_t<edge_t, weight_t const*> edge_weight_view,
  bool do_expensive_check)
{
  if (do_expensive_check) { /* currently, nothing to do */
  }
  return vertex_property_t<vertex_t, weight_t>(
    compute_in_weight_sums(handle, graph_view, edge_weight_view),
    graph_view.local_vertex_partition_range_size());
}

template <typename vertex_t,
          typename edge_t,
          typename weight_t,
          bool store_transposed,
          bool multi_gpu>
vertex_property_t<vertex_t, weight_t> compute_out_weight_sums(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  edge_property_view_t<edge_t, weight_t const*> edge_weight_view,
  bool do_expensive_check)
{
  if (do_expensive_check) { /* currently, nothing to do */
  }
  return vertex_property_t<vertex_t, weight_t>(
    compute_out_weight_sums(handle, graph_view, edge_weight_view),
    graph_view.local_vertex_partition_range_size());
}

template <typename vertex_t,
          typename edge_t,
          typename weight_t,
          bool store_transposed,
          bool multi_gpu>
weight_t compute_max_in_weight_sum(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  edge_property_view_t<edge_t, weight_t const*> edge_weight_view,
  bool do_expensive_check)
{
  if (do_expensive_check) { /* currently, nothing to do */
  }
  auto in_weight_sums = compute_in_weight_sums(handle, graph_view, edge_weight_view);
  auto it =
    thrust::max_element(handle.get_thrust_policy(), in_weight_sums.begin(), in_weight_sums.end());
  weight_t ret{0.0};
  if (it != in_weight_sums.end()) { raft::update_host(&ret, it, 1, handle.get_stream()); }
  if constexpr (multi_gpu) {
    ret =
      host_scalar_allreduce(handle.get_comms(), ret, raft::comms::op_t::MAX, handle.get_stream());
  } else {
    handle.sync_stream();
  }
  return ret;
}

template <typename vertex_t,
          typename edge_t,
          typename weight_t,
          bool store_transposed,
          bool multi_gpu>
weight_t compute_max_out_weight_sum(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  edge_property_view_t<edge_t, weight_t const*> edge_weight_view,
  bool do_expensive_check)
{
  if (do_expensive_check) { /* currently, nothing to do */
  }
  auto out_weight_sums = compute_out_weight_sums(handle, graph_view, edge_weight_view);
  auto it =
    thrust::max_element(handle.get_thrust_policy(), out_weight_sums.begin(), out_weight_sums.end());
  weight_t ret{0.0};
  if (it != out_weight_sums.end()) { raft::update_host(&ret, it, 1, handle.get_stream()); }
  if constexpr (multi_gpu) {
    ret =
      host_scalar_allreduce(handle.get_comms(), ret, raft::comms::op_t::MAX, handle.get_stream());
  } else {
    handle.sync_stream();
  }
  return ret;
}

template <typename vertex_t,
          typename edge_t,
          typename weight_t,
          bool store_transposed,
          bool multi_gpu>
weight_t compute_total_edge_weight(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  edge_property_view_t<edge_t, weight_t const*> edge_weight_view,
  bool do_expensive_check)
{
  if (do_expensive_check) { /* currently, nothing to do */
  }
  return transform_reduce_e(
    handle,
    graph_view,
    edge_src_dummy_property_t{}.view(),
    edge_dst_dummy_property_t{}.view(),
    edge_weight_view,
    [] __device__(auto, auto, auto, auto, weight_t w) { return w; },
    weight_t{0});
}

}  // namespace cugraph
