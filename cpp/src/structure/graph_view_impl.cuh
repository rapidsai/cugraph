/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cugraph/graph_functions.hpp>
#include <cugraph/graph_view.hpp>
#include <cugraph/utilities/error.hpp>
#include <cugraph/utilities/host_scalar_comm.hpp>
#include <cugraph/utilities/mask_utils.cuh>

#include <raft/core/handle.hpp>

#include <rmm/device_uvector.hpp>

#include <cassert>
#include <optional>
#include <vector>

namespace cugraph {

template <typename vertex_t, typename edge_t, bool store_transposed, bool dynamic>
graph_view_t<vertex_t, edge_t, store_transposed, true, dynamic>::graph_view_t(
  std::vector<raft::device_span<edge_t const>> const& edge_partition_offsets,
  std::vector<raft::device_span<vertex_t const>> const& edge_partition_indices,
  std::optional<std::vector<raft::device_span<vertex_t const>>> const&
    edge_partition_dcs_nzd_vertices,
  std::optional<std::vector<raft::device_span<uint32_t const>>> const&
    edge_partition_dcs_nzd_range_bitmaps,
  graph_view_meta_t<vertex_t, edge_t, store_transposed, true> meta) requires(!dynamic)
  : detail::graph_base_t<vertex_t, edge_t>(
      meta.number_of_vertices, meta.number_of_edges, meta.properties)
{
  graph_.edge_partition_offsets                    = edge_partition_offsets;
  graph_.edge_partition_indices                    = edge_partition_indices;
  graph_.edge_partition_dcs_nzd_vertices           = edge_partition_dcs_nzd_vertices;
  graph_.edge_partition_dcs_nzd_range_bitmaps      = edge_partition_dcs_nzd_range_bitmaps;
  graph_.partition                                 = meta.partition;
  graph_.edge_partition_segment_offsets            = meta.edge_partition_segment_offsets;
  graph_.edge_partition_hypersparse_degree_offsets = meta.edge_partition_hypersparse_degree_offsets;
  graph_.local_sorted_unique_edge_srcs             = meta.local_sorted_unique_edge_srcs;
  graph_.local_sorted_unique_edge_src_chunk_start_offsets =
    meta.local_sorted_unique_edge_src_chunk_start_offsets;
  graph_.local_sorted_unique_edge_src_chunk_size = meta.local_sorted_unique_edge_src_chunk_size;
  graph_.local_sorted_unique_edge_src_vertex_partition_offsets =
    meta.local_sorted_unique_edge_src_vertex_partition_offsets;
  graph_.local_sorted_unique_edge_dsts = meta.local_sorted_unique_edge_dsts;
  graph_.local_sorted_unique_edge_dst_chunk_start_offsets =
    meta.local_sorted_unique_edge_dst_chunk_start_offsets;
  graph_.local_sorted_unique_edge_dst_chunk_size = meta.local_sorted_unique_edge_dst_chunk_size;
  graph_.local_sorted_unique_edge_dst_vertex_partition_offsets =
    meta.local_sorted_unique_edge_dst_vertex_partition_offsets;

  // cheap error checks

  auto use_dcs = edge_partition_dcs_nzd_vertices.has_value();

  CUGRAPH_EXPECTS(edge_partition_offsets.size() == edge_partition_indices.size(),
                  "Internal Error: edge_partition_offsets.size() and "
                  "edge_partition_indices.size() should coincide.");
  CUGRAPH_EXPECTS(
    !use_dcs || ((*edge_partition_dcs_nzd_vertices).size() == edge_partition_offsets.size()),
    "Internal Error: edge_partition_dcs_nzd_vertices.size() should coincide "
    "with edge_partition_offsets.size() (if used).");

  CUGRAPH_EXPECTS(meta.edge_partition_segment_offsets.size() ==
                    edge_partition_offsets.size() *
                      (detail::num_sparse_segments_per_vertex_partition + (use_dcs ? 3 : 2)),
                  "Internal Error: invalid edge_partition_segment_offsets.size().");

  // skip expensive error checks as this function is only called by graph_t
}

template <typename vertex_t, typename edge_t, bool store_transposed, bool dynamic>
graph_view_t<vertex_t, edge_t, store_transposed, false, dynamic>::graph_view_t(
  raft::device_span<uint64_t const> major_metadata,
  raft::device_span<typename dynamic::block_storage_t<vertex_t>::iterator const* const>
    minor_slab_iterators,
  raft::device_span<typename dynamic::block_storage_t<uint64_t>::iterator const* const>
    multi_block_metadata_slab_iterators,
  graph_view_meta_t<vertex_t, edge_t, store_transposed, false> meta) requires(dynamic)
  : detail::graph_base_t<vertex_t, edge_t>(
      meta.number_of_vertices, meta.number_of_edges, meta.properties)
{
  graph_.vertex_partition_range_offsets =
    std::vector<vertex_t>{vertex_t{0}, meta.number_of_vertices};
  graph_.major_metadata                      = major_metadata;
  graph_.minor_slab_iterators                = minor_slab_iterators;
  graph_.multi_block_metadata_slab_iterators = multi_block_metadata_slab_iterators;

  // cheap error checks

  CUGRAPH_EXPECTS(major_metadata.size() == static_cast<size_t>(meta.number_of_vertices),
                  "Internal Error: major_metadata.size() returns an invalid value.");

  // skip expensive error checks as this function is only called by graph_t
}

template <typename vertex_t, typename edge_t, bool store_transposed, bool dynamic>
graph_view_t<vertex_t, edge_t, store_transposed, false, dynamic>::graph_view_t(
  raft::device_span<edge_t const> offsets,
  raft::device_span<vertex_t const> indices,
  graph_view_meta_t<vertex_t, edge_t, store_transposed, false> meta) requires(!dynamic)
  : detail::graph_base_t<vertex_t, edge_t>(
      meta.number_of_vertices, meta.number_of_edges, meta.properties)
{
  graph_.vertex_partition_range_offsets =
    std::vector<vertex_t>{vertex_t{0}, meta.number_of_vertices};
  graph_.offsets         = offsets;
  graph_.indices         = indices;
  graph_.segment_offsets = meta.segment_offsets;

  // cheap error checks

  CUGRAPH_EXPECTS(offsets.size() == static_cast<size_t>(meta.number_of_vertices + 1),
                  "Internal Error: offsets.size() returns an invalid value.");
  CUGRAPH_EXPECTS(indices.size() == static_cast<size_t>(meta.number_of_edges),
                  "Internal Error: indices.size() returns an invalid value.");

  CUGRAPH_EXPECTS(
    !(meta.segment_offsets).has_value() ||
      ((*(meta.segment_offsets)).size() == (detail::num_sparse_segments_per_vertex_partition + 2)),
    "Internal Error: (*(meta.segment_offsets)).size() returns an invalid value.");

  // skip expensive error checks as this function is only called by graph_t
}

template <typename vertex_t, typename edge_t, bool store_transposed, bool dynamic>
edge_t graph_view_t<vertex_t, edge_t, store_transposed, true, dynamic>::compute_number_of_edges(
  raft::handle_t const& handle) const
{
  if (this->has_edge_mask()) {
    edge_t ret{};
    auto value_firsts = (*(this->edge_mask_view())).value_firsts();
    auto edge_counts  = (*(this->edge_mask_view())).edge_counts();
    for (size_t i = 0; i < value_firsts.size(); ++i) {
      ret += static_cast<edge_t>(
        count_set_bits(handle.get_thrust_policy(), value_firsts[i], edge_counts[i]));
    }
#if 1  // FIXME: we should add host_allreduce to raft
    ret =
      host_scalar_allreduce(handle.get_comms(), ret, raft::comms::op_t::SUM, handle.get_stream());
#else
    handle.get_comms().host_allreduce(
      std::addressof(ret), std::addressof(ret), size_t{1}, raft::comms::op_t::SUM);
#endif
    return ret;
  } else {
    return this->number_of_edges_;
  }
}

template <typename vertex_t, typename edge_t, bool store_transposed, bool dynamic>
edge_t graph_view_t<vertex_t, edge_t, store_transposed, false, dynamic>::compute_number_of_edges(
  raft::handle_t const& handle) const
{
  if (this->has_edge_mask()) {
    CUGRAPH_EXPECTS(!dynamic, "Unimplemented: dynamic graphs do not support edge masks yet.");
    auto value_firsts = (*(this->edge_mask_view())).value_firsts();
    auto edge_counts  = (*(this->edge_mask_view())).edge_counts();
    assert(value_firsts.size() == 1);
    assert(edge_counts.size() == 1);
    return static_cast<edge_t>(
      count_set_bits(handle.get_thrust_policy(), value_firsts[0], edge_counts[0]));
  } else {
    return this->number_of_edges_;
  }
}

template <typename vertex_t, typename edge_t, bool store_transposed, bool dynamic>
rmm::device_uvector<edge_t>
graph_view_t<vertex_t, edge_t, store_transposed, true, dynamic>::compute_in_degrees(
  raft::handle_t const& handle) const
{
  return cugraph::compute_in_degrees(handle, *this).release_buffer();
}

template <typename vertex_t, typename edge_t, bool store_transposed, bool dynamic>
rmm::device_uvector<edge_t>
graph_view_t<vertex_t, edge_t, store_transposed, false, dynamic>::compute_in_degrees(
  raft::handle_t const& handle) const requires(!dynamic)
{
  return cugraph::compute_in_degrees(handle, *this).release_buffer();
}

template <typename vertex_t, typename edge_t, bool store_transposed, bool dynamic>
rmm::device_uvector<edge_t>
graph_view_t<vertex_t, edge_t, store_transposed, true, dynamic>::compute_out_degrees(
  raft::handle_t const& handle) const
{
  return cugraph::compute_out_degrees(handle, *this).release_buffer();
}

template <typename vertex_t, typename edge_t, bool store_transposed, bool dynamic>
rmm::device_uvector<edge_t>
graph_view_t<vertex_t, edge_t, store_transposed, false, dynamic>::compute_out_degrees(
  raft::handle_t const& handle) const requires(!dynamic)
{
  return cugraph::compute_out_degrees(handle, *this).release_buffer();
}

template <typename vertex_t, typename edge_t, bool store_transposed, bool dynamic>
edge_t graph_view_t<vertex_t, edge_t, store_transposed, true, dynamic>::compute_max_in_degree(
  raft::handle_t const& handle) const
{
  return cugraph::compute_max_in_degree(handle, *this);
}

template <typename vertex_t, typename edge_t, bool store_transposed, bool dynamic>
edge_t graph_view_t<vertex_t, edge_t, store_transposed, false, dynamic>::compute_max_in_degree(
  raft::handle_t const& handle) const requires(!dynamic)
{
  return cugraph::compute_max_in_degree(handle, *this);
}

template <typename vertex_t, typename edge_t, bool store_transposed, bool dynamic>
edge_t graph_view_t<vertex_t, edge_t, store_transposed, true, dynamic>::compute_max_out_degree(
  raft::handle_t const& handle) const
{
  return cugraph::compute_max_out_degree(handle, *this);
}

template <typename vertex_t, typename edge_t, bool store_transposed, bool dynamic>
edge_t graph_view_t<vertex_t, edge_t, store_transposed, false, dynamic>::compute_max_out_degree(
  raft::handle_t const& handle) const requires(!dynamic)
{
  return cugraph::compute_max_out_degree(handle, *this);
}

template <typename vertex_t, typename edge_t, bool store_transposed, bool dynamic>
edge_t graph_view_t<vertex_t, edge_t, store_transposed, true, dynamic>::count_self_loops(
  raft::handle_t const& handle) const
{
  return cugraph::count_self_loops(handle, *this);
}

template <typename vertex_t, typename edge_t, bool store_transposed, bool dynamic>
edge_t graph_view_t<vertex_t, edge_t, store_transposed, false, dynamic>::count_self_loops(
  raft::handle_t const& handle) const requires(!dynamic)
{
  return cugraph::count_self_loops(handle, *this);
}

template <typename vertex_t, typename edge_t, bool store_transposed, bool dynamic>
edge_t graph_view_t<vertex_t, edge_t, store_transposed, true, dynamic>::count_multi_edges(
  raft::handle_t const& handle) const
{
  return cugraph::count_multi_edges(handle, *this);
}

template <typename vertex_t, typename edge_t, bool store_transposed, bool dynamic>
edge_t graph_view_t<vertex_t, edge_t, store_transposed, false, dynamic>::count_multi_edges(
  raft::handle_t const& handle) const requires(!dynamic)
{
  return cugraph::count_multi_edges(handle, *this);
}

template <typename vertex_t, typename edge_t, bool store_transposed, bool dynamic>
rmm::device_uvector<bool> graph_view_t<vertex_t, edge_t, store_transposed, true, dynamic>::has_edge(
  raft::handle_t const& handle,
  raft::device_span<vertex_t const> edge_srcs,
  raft::device_span<vertex_t const> edge_dsts,
  bool do_expensive_check) const
{
  return cugraph::query_edge_existence(handle, *this, edge_srcs, edge_dsts, do_expensive_check);
}

template <typename vertex_t, typename edge_t, bool store_transposed, bool dynamic>
rmm::device_uvector<bool>
graph_view_t<vertex_t, edge_t, store_transposed, false, dynamic>::has_edge(
  raft::handle_t const& handle,
  raft::device_span<vertex_t const> edge_srcs,
  raft::device_span<vertex_t const> edge_dsts,
  bool do_expensive_check) const requires(!dynamic)
{
  return cugraph::query_edge_existence(handle, *this, edge_srcs, edge_dsts, do_expensive_check);
}

template <typename vertex_t, typename edge_t, bool store_transposed, bool dynamic>
rmm::device_uvector<edge_t>
graph_view_t<vertex_t, edge_t, store_transposed, true, dynamic>::compute_multiplicity(
  raft::handle_t const& handle,
  raft::device_span<vertex_t const> edge_srcs,
  raft::device_span<vertex_t const> edge_dsts,
  bool do_expensive_check) const
{
  return cugraph::compute_edge_multiplicities(
    handle, *this, edge_srcs, edge_dsts, do_expensive_check);
}

template <typename vertex_t, typename edge_t, bool store_transposed, bool dynamic>
rmm::device_uvector<edge_t>
graph_view_t<vertex_t, edge_t, store_transposed, false, dynamic>::compute_multiplicity(
  raft::handle_t const& handle,
  raft::device_span<vertex_t const> edge_srcs,
  raft::device_span<vertex_t const> edge_dsts,
  bool do_expensive_check) const requires(!dynamic)
{
  return cugraph::compute_edge_multiplicities(
    handle, *this, edge_srcs, edge_dsts, do_expensive_check);
}

}  // namespace cugraph
