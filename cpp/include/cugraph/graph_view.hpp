/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cugraph/dynamic/allocator/block_storage.hpp>
#include <cugraph/edge_partition_view.hpp>
#include <cugraph/edge_property.hpp>
#include <cugraph/export.hpp>
#include <cugraph/partition_manager.hpp>
#include <cugraph/utilities/error.hpp>
#include <cugraph/vertex_partition_view.hpp>

#include <raft/core/device_span.hpp>
#include <raft/core/handle.hpp>
#include <raft/core/host_span.hpp>

#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

namespace CUGRAPH_EXPORT cugraph {

/**
 * @brief store graph vertex/edge partitioning map
 *
 * We need to partition 1D vertex array and the 2D edge matrix (major = source if not transposed,
 * destination if transposed).
 *
 * Assume we have P GPUs. An 1D vertex array of size V is divided to P linear partitions; each
 * partition has the size close to V / P.
 *
 * Say P = major_comm_size * minor_comm_size. And each GPU will have (major_comm_rank,
 * minor_comm_rank). cugraph::partition_manager is responsible for mapping (major_comm_rank,
 * minor_comm_rank) to the global rank. The 2D edge matrix is first partitioned along the major axis
 * to P slabs, then each slab will be further partitioned along the minor axis to minor_comm_size
 * rectangles. One GPU will be responsible minor_comm_size rectangular partitions.
 *
 * To be more specific, a GPU with (major_comm_rank, minor_comm_rank)  will be responsible for
 * minor_comm_size rectangular partitions with [a_i, b_i) by [c, d) (i = [0, minor_comm_size) where
 * a_i = vertex_partition_range_offsets[major_comm_size * i + major_comm_rank],
 * b_i = vertex_partition_range_offsets[major_comm_size * i + major_comm_rank + 1],
 * c = vertex_partition_range_offsets[major_comm_size * minor_comm_rank],
 * and d = vertex_partition_range_offsets[major_comm_size * (minor_comm_rank + 1)],
 *
 * Here, vertex_partition_range_offsets (size = P + 1) stores the 1D partitioning of the vertex ID
 * range [0, # vertices). The first P values store the beginning (inclusive) of each GPU partition.
 * The last value marks the end (exclusive) of the last GPU partition (which coincides with #
 * vertices).
 *
 * See E. G. Boman et. al., “Scalable matrix computations on large scale-free graphs using 2D graph
 * partitioning”, 2013 for additional detail.
 *
 * @tparam vertex_t Type of vertex ID
 */
template <typename vertex_t>
class partition_t {
 public:
  partition_t() = default;

  partition_t(std::vector<vertex_t> const& vertex_partition_range_offsets,
              int major_comm_size,
              int minor_comm_size,
              int major_comm_rank,
              int minor_comm_rank)
    : vertex_partition_range_offsets_(vertex_partition_range_offsets),
      comm_rank_(partition_manager::compute_global_comm_rank_from_graph_subcomm_ranks(
        major_comm_size, minor_comm_size, major_comm_rank, minor_comm_rank)),
      major_comm_size_(major_comm_size),
      minor_comm_size_(minor_comm_size),
      major_comm_rank_(major_comm_rank),
      minor_comm_rank_(minor_comm_rank),
      local_vertex_partition_id_(
        partition_manager::compute_vertex_partition_id_from_graph_subcomm_ranks(
          major_comm_size, minor_comm_size, major_comm_rank, minor_comm_rank))
  {
    CUGRAPH_EXPECTS(vertex_partition_range_offsets.size() ==
                      static_cast<size_t>(major_comm_size * minor_comm_size + 1),
                    "Invalid API parameter: erroneous vertex_partition_range_offsets.size().");

    CUGRAPH_EXPECTS(std::is_sorted(vertex_partition_range_offsets_.begin(),
                                   vertex_partition_range_offsets_.end()),
                    "Invalid API parameter: partition.vertex_partition_range_offsets values should "
                    "be non-descending.");
    CUGRAPH_EXPECTS(
      vertex_partition_range_offsets_[0] == vertex_t{0},
      "Invalid API parameter: partition.vertex_partition_range_offsets[0] should be 0.");

    vertex_t start_offset{0};
    edge_partition_major_value_start_offsets_.assign(number_of_local_edge_partitions(), 0);
    for (size_t i = 0; i < edge_partition_major_value_start_offsets_.size(); ++i) {
      edge_partition_major_value_start_offsets_[i] = start_offset;
      start_offset +=
        local_edge_partition_major_range_last(i) - local_edge_partition_major_range_first(i);
    }
  }

  raft::host_span<vertex_t const> vertex_partition_range_offsets() const
  {
    return raft::host_span<vertex_t const>(vertex_partition_range_offsets_.data(),
                                           vertex_partition_range_offsets_.size());
  }

  raft::host_span<vertex_t const> vertex_partition_range_lasts() const
  {
    return raft::host_span<vertex_t const>(vertex_partition_range_offsets_.data() + 1,
                                           vertex_partition_range_offsets_.size() - 1);
  }

  std::tuple<vertex_t, vertex_t> local_vertex_partition_range() const
  {
    return std::make_tuple(vertex_partition_range_offsets_[local_vertex_partition_id_],
                           vertex_partition_range_offsets_[local_vertex_partition_id_ + 1]);
  }

  vertex_t local_vertex_partition_range_first() const
  {
    return vertex_partition_range_offsets_[local_vertex_partition_id_];
  }

  vertex_t local_vertex_partition_range_last() const
  {
    return vertex_partition_range_offsets_[local_vertex_partition_id_ + 1];
  }

  vertex_t local_vertex_partition_range_size() const
  {
    return local_vertex_partition_range_last() - local_vertex_partition_range_first();
  }

  std::tuple<vertex_t, vertex_t> vertex_partition_range(size_t partition_idx) const
  {
    return std::make_tuple(vertex_partition_range_offsets_[partition_idx],
                           vertex_partition_range_offsets_[partition_idx + 1]);
  }

  vertex_t vertex_partition_range_first(size_t partition_idx) const
  {
    return vertex_partition_range_offsets_[partition_idx];
  }

  vertex_t vertex_partition_range_last(size_t partition_idx) const
  {
    return vertex_partition_range_offsets_[partition_idx + 1];
  }

  vertex_t vertex_partition_range_size(size_t partition_idx) const
  {
    return vertex_partition_range_last(partition_idx) - vertex_partition_range_first(partition_idx);
  }

  size_t number_of_local_edge_partitions() const { return static_cast<size_t>(minor_comm_size_); }
  size_t coinciding_local_edge_partition_idx() const
  {
    return static_cast<size_t>(minor_comm_rank_);
  }  // the major range of coinciding_local_edge_partition_idx()'th local edge partition coincides
     // with the local vertex partition range

  // major: source of the edge partition (if not transposed) or destination of the edge partition
  // (if transposed).
  std::tuple<vertex_t, vertex_t> local_edge_partition_major_range(size_t partition_idx) const
  {
    return std::make_tuple(local_edge_partition_major_range_first(partition_idx),
                           local_edge_partition_major_range_last(partition_idx));
  }

  vertex_t local_edge_partition_major_range_first(size_t partition_idx) const
  {
    return vertex_partition_range_offsets_[partition_idx * major_comm_size_ + major_comm_rank_];
  }

  vertex_t local_edge_partition_major_range_last(size_t partition_idx) const
  {
    return vertex_partition_range_offsets_[partition_idx * major_comm_size_ + major_comm_rank_ + 1];
  }

  vertex_t local_edge_partition_major_range_size(size_t partition_idx) const
  {
    return local_edge_partition_major_range_last(partition_idx) -
           local_edge_partition_major_range_first(partition_idx);
  }

  vertex_t local_edge_partition_major_value_start_offset(size_t partition_idx) const
  {
    return edge_partition_major_value_start_offsets_[partition_idx];
  }

  // minor: destination of the edge partition (if not transposed) or source of the edge partition
  // (if transposed).
  std::tuple<vertex_t, vertex_t> local_edge_partition_minor_range() const
  {
    return std::make_tuple(local_edge_partition_minor_range_first(),
                           local_edge_partition_minor_range_last());
  }

  vertex_t local_edge_partition_minor_range_first() const
  {
    return vertex_partition_range_offsets_[minor_comm_rank_ * major_comm_size_];
  }

  vertex_t local_edge_partition_minor_range_last() const
  {
    return vertex_partition_range_offsets_[(minor_comm_rank_ + 1) * major_comm_size_];
  }

  vertex_t local_edge_partition_minor_range_size() const
  {
    return local_edge_partition_minor_range_last() - local_edge_partition_minor_range_first();
  }

 private:
  std::vector<vertex_t> vertex_partition_range_offsets_{};  // size = P + 1

  int comm_rank_{0};
  int major_comm_size_{0};
  int minor_comm_size_{0};
  int major_comm_rank_{0};
  int minor_comm_rank_{0};
  int local_vertex_partition_id_{0};

  std::vector<vertex_t>
    edge_partition_major_value_start_offsets_{};  // size = number_of_local_edge_partitions()
};

struct graph_properties_t {
  bool is_symmetric{false};
  bool is_multigraph{false};
};

namespace detail {

// use (key, value) pairs to store source/destination properties if (unique edge
// sources/destinations) over (V / major_comm_size|minor_comm_size) is smaller than the threshold
// value
double constexpr edge_partition_src_dst_property_values_kv_pair_fill_ratio_threshold = 0.1;

// FIXME: threshold values require tuning
// use the hypersparse format (currently, DCSR or DCSC) for the vertices with their degrees smaller
// than minor_comm_size * hypersparse_threshold_ratio, should be less than 1.0
double constexpr hypersparse_threshold_ratio = 0.5;
size_t constexpr low_degree_threshold{
  raft::warp_size()};  // belongs to the low degree segment if the global degree is smaller than
                       // this value.
size_t constexpr mid_degree_threshold{
  1024};  // belongs to the medium degree segment if the global degree is smaller than this value,
          // otherwise, belongs to the high degree segment.
size_t constexpr num_sparse_segments_per_vertex_partition{3};  // high, mid, low

// Common for both graph_view_t & graph_t and both single-GPU & multi-GPU versions
template <typename vertex_t, typename edge_t>
class graph_base_t {
 public:
  graph_base_t() = default;

  graph_base_t(vertex_t number_of_vertices, edge_t number_of_edges, graph_properties_t properties)
    : number_of_vertices_(number_of_vertices),
      number_of_edges_(number_of_edges),
      properties_(properties) {};

  vertex_t number_of_vertices() const { return number_of_vertices_; }

  template <typename vertex_type = vertex_t>
  std::enable_if_t<std::is_signed<vertex_type>::value, bool> is_valid_vertex(vertex_type v) const
  {
    return ((v >= 0) && (v < number_of_vertices_));
  }

  template <typename vertex_type = vertex_t>
  std::enable_if_t<std::is_unsigned<vertex_type>::value, bool> is_valid_vertex(vertex_type v) const
  {
    return (v < number_of_vertices_);
  }

  bool is_symmetric() const { return properties_.is_symmetric; }
  bool is_multigraph() const { return properties_.is_multigraph; }

 protected:
  edge_t number_of_edges_{0};
  graph_properties_t properties_{};

 private:
  vertex_t number_of_vertices_{0};
};

}  // namespace detail

template <typename vertex_t,
          typename edge_t,
          bool store_transposed,
          bool multi_gpu,
          typename Enable = void>
struct graph_view_meta_t;

// multi-GPU version
template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
struct graph_view_meta_t<vertex_t,
                         edge_t,
                         store_transposed,
                         multi_gpu,
                         std::enable_if_t<multi_gpu>> {
  vertex_t number_of_vertices;
  edge_t number_of_edges;
  graph_properties_t properties;

  partition_t<vertex_t> partition{};

  // segment offsets based on vertex degree
  std::vector<vertex_t> edge_partition_segment_offsets{};
  std::optional<std::vector<vertex_t>> edge_partition_hypersparse_degree_offsets{};

  std::conditional_t<store_transposed,
                     std::optional<raft::device_span<vertex_t const>>,
                     std::optional<std::vector<raft::device_span<vertex_t const>>>>
    local_sorted_unique_edge_srcs{std::nullopt};
  std::conditional_t<store_transposed,
                     std::optional<raft::device_span<vertex_t const>>,
                     std::optional<std::vector<raft::device_span<vertex_t const>>>>
    local_sorted_unique_edge_src_chunk_start_offsets{std::nullopt};
  std::optional<vertex_t> local_sorted_unique_edge_src_chunk_size{std::nullopt};
  std::conditional_t<store_transposed,
                     std::optional<raft::host_span<vertex_t const>>,
                     std::optional<std::byte> /* dummy */>
    local_sorted_unique_edge_src_vertex_partition_offsets{std::nullopt};

  std::conditional_t<store_transposed,
                     std::optional<std::vector<raft::device_span<vertex_t const>>>,
                     std::optional<raft::device_span<vertex_t const>>>
    local_sorted_unique_edge_dsts{std::nullopt};
  std::conditional_t<store_transposed,
                     std::optional<std::vector<raft::device_span<vertex_t const>>>,
                     std::optional<raft::device_span<vertex_t const>>>
    local_sorted_unique_edge_dst_chunk_start_offsets{std::nullopt};
  std::optional<vertex_t> local_sorted_unique_edge_dst_chunk_size{std::nullopt};
  std::conditional_t<!store_transposed,
                     std::optional<raft::host_span<vertex_t const>>,
                     std::optional<std::byte> /* dummy */>
    local_sorted_unique_edge_dst_vertex_partition_offsets{std::nullopt};
};

// single-GPU version
template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
struct graph_view_meta_t<vertex_t,
                         edge_t,
                         store_transposed,
                         multi_gpu,
                         std::enable_if_t<!multi_gpu>> {
  vertex_t number_of_vertices;
  edge_t number_of_edges;
  graph_properties_t properties;

  // segment offsets based on vertex degree, relevant only if vertex IDs are renumbered
  std::optional<std::vector<vertex_t>> segment_offsets{std::nullopt};
};

namespace detail {

template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
struct static_graph_view_t;

// multi-GPU version
template <typename vertex_t, typename edge_t, bool store_transposed>
struct static_graph_view_t<vertex_t, edge_t, store_transposed, true> {
  std::vector<raft::device_span<edge_t const>> edge_partition_offsets{};
  std::vector<raft::device_span<vertex_t const>> edge_partition_indices{};

  // relevant only if we use the CSR + DCSR (or CSC + DCSC) hybrid format
  std::optional<std::vector<raft::device_span<vertex_t const>>> edge_partition_dcs_nzd_vertices{};
  std::optional<std::vector<raft::device_span<uint32_t const>>>
    edge_partition_dcs_nzd_range_bitmaps{};

  partition_t<vertex_t> partition{};

  // segment offsets based on vertex degree
  std::vector<vertex_t> edge_partition_segment_offsets{};
  std::optional<std::vector<vertex_t>> edge_partition_hypersparse_degree_offsets{};

  // if valid, store source/destination property values in key/value pairs (this saves memory if #
  // unique edge sources/destinations << V / major_comm_size|minor_comm_size).

  std::conditional_t<store_transposed,
                     std::optional<raft::device_span<vertex_t const>>,
                     std::optional<std::vector<raft::device_span<vertex_t const>>>>
    local_sorted_unique_edge_srcs{std::nullopt};
  std::conditional_t<store_transposed,
                     std::optional<raft::device_span<vertex_t const>>,
                     std::optional<std::vector<raft::device_span<vertex_t const>>>>
    local_sorted_unique_edge_src_chunk_start_offsets{std::nullopt};
  std::optional<vertex_t> local_sorted_unique_edge_src_chunk_size{std::nullopt};
  std::conditional_t<store_transposed,
                     std::optional<raft::host_span<vertex_t const>>,
                     std::optional<std::byte> /* dummy */>
    local_sorted_unique_edge_src_vertex_partition_offsets{std::nullopt};

  std::conditional_t<store_transposed,
                     std::optional<std::vector<raft::device_span<vertex_t const>>>,
                     std::optional<raft::device_span<vertex_t const>>>
    local_sorted_unique_edge_dsts{std::nullopt};
  std::conditional_t<store_transposed,
                     std::optional<std::vector<raft::device_span<vertex_t const>>>,
                     std::optional<raft::device_span<vertex_t const>>>
    local_sorted_unique_edge_dst_chunk_start_offsets{std::nullopt};
  std::optional<vertex_t> local_sorted_unique_edge_dst_chunk_size{std::nullopt};
  std::conditional_t<!store_transposed,
                     std::optional<raft::host_span<vertex_t const>>,
                     std::optional<std::byte> /* dummy */>
    local_sorted_unique_edge_dst_vertex_partition_offsets{std::nullopt};
};

// single-GPU version
template <typename vertex_t, typename edge_t, bool store_transposed>
struct static_graph_view_t<vertex_t, edge_t, store_transposed, false> {
  std::vector<vertex_t> vertex_partition_range_offsets{};  // size = 1 + 1

  raft::device_span<edge_t const> offsets{};
  raft::device_span<vertex_t const> indices{};

  // segment offsets based on vertex degree, relevant only if vertex IDs are renumbered
  std::optional<std::vector<vertex_t>> segment_offsets{std::nullopt};
};

template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
struct dynamic_graph_view_t;

// multi-GPU version, placeholder (dynamic graphs are supported only in single-GPU yet)
template <typename vertex_t, typename edge_t, bool store_transposed>
struct dynamic_graph_view_t<vertex_t, edge_t, store_transposed, true> {};

// single-GPU version
template <typename vertex_t, typename edge_t, bool store_transposed>
struct dynamic_graph_view_t<vertex_t, edge_t, store_transposed, false> {
  std::vector<vertex_t> vertex_partition_range_offsets{};  // size = 1 + 1

  // one 8-byte adjacency metadata word per major
  raft::device_span<uint64_t const> major_metadata{};

  // [bin][slab_id] is the iterator to the first element of the slab
  raft::device_span<typename dynamic::block_storage_t<vertex_t>::iterator const* const>
    minor_slab_iterators{};
  raft::device_span<typename dynamic::block_storage_t<uint64_t>::iterator const* const>
    multi_block_metadata_slab_iterators{};
};

}  // namespace detail

// graph_view_t is a non-owning graph class (note that graph_t is an owning graph class)
template <typename vertex_t,
          typename edge_t,
          bool store_transposed,
          bool multi_gpu,
          bool dynamic = false>
class graph_view_t;

// multi-GPU version
template <typename vertex_t, typename edge_t, bool store_transposed, bool dynamic>
class graph_view_t<vertex_t, edge_t, store_transposed, true, dynamic>
  : public detail::graph_base_t<vertex_t, edge_t> {
 public:
  using vertex_type                           = vertex_t;
  using edge_type                             = edge_t;
  static constexpr bool is_storage_transposed = store_transposed;
  static constexpr bool is_multi_gpu          = true;
  static constexpr bool is_dynamic            = dynamic;

  graph_view_t(std::vector<raft::device_span<edge_t const>> const& edge_partition_offsets,
               std::vector<raft::device_span<vertex_t const>> const& edge_partition_indices,
               std::optional<std::vector<raft::device_span<vertex_t const>>> const&
                 edge_partition_dcs_nzd_vertices,
               std::optional<std::vector<raft::device_span<uint32_t const>>> const&
                 edge_partition_dcs_nzd_range_bitmaps,
               graph_view_meta_t<vertex_t, edge_t, store_transposed, true> meta) requires(!dynamic);

  raft::host_span<vertex_t const> vertex_partition_range_offsets() const
  {
    return graph_.partition.vertex_partition_range_offsets();
  }

  raft::host_span<vertex_t const> vertex_partition_range_lasts() const
  {
    return graph_.partition.vertex_partition_range_lasts();
  }

  std::tuple<vertex_t, vertex_t> local_vertex_partition_range() const
  {
    return graph_.partition.local_vertex_partition_range();
  }

  vertex_t local_vertex_partition_range_size() const
  {
    return graph_.partition.local_vertex_partition_range_size();
  }

  vertex_t local_vertex_partition_range_first() const
  {
    return graph_.partition.local_vertex_partition_range_first();
  }

  vertex_t local_vertex_partition_range_last() const
  {
    return graph_.partition.local_vertex_partition_range_last();
  }

  vertex_t vertex_partition_range_first(size_t partition_idx) const
  {
    return graph_.partition.vertex_partition_range_first(partition_idx);
  }

  vertex_t vertex_partition_range_last(size_t partition_idx) const
  {
    return graph_.partition.vertex_partition_range_last(partition_idx);
  }

  vertex_t vertex_partition_range_size(size_t partition_idx) const
  {
    return graph_.partition.vertex_partition_range_size(partition_idx);
  }

  bool in_local_vertex_partition_range_nocheck(vertex_t v) const
  {
    return (v >= local_vertex_partition_range_first()) && (v < local_vertex_partition_range_last());
  }

  size_t number_of_local_edge_partitions() const { return graph_.edge_partition_offsets.size(); }

  vertex_t local_edge_partition_src_range_size() const
  {
    if constexpr (!store_transposed) {  // source range can be non-contiguous
      vertex_t ret{0};
      for (size_t i = 0; i < graph_.partition.number_of_local_edge_partitions(); ++i) {
        ret += graph_.partition.local_edge_partition_major_range_size(i);
      }
      return ret;
    } else {
      return graph_.partition.local_edge_partition_minor_range_size();
    }
  }

  template <bool transposed = is_storage_transposed>
  std::enable_if_t<!transposed, vertex_t> local_edge_partition_src_range_size(
    size_t partition_idx) const
  {
    return local_edge_partition_src_range_last(partition_idx) -
           local_edge_partition_src_range_first(partition_idx);
  }

  template <bool transposed = is_storage_transposed>
  std::enable_if_t<transposed, vertex_t> local_edge_partition_src_range_first() const
  {
    return graph_.partition.local_edge_partition_minor_range_first();
  }

  template <bool transposed = is_storage_transposed>
  std::enable_if_t<!transposed, vertex_t> local_edge_partition_src_range_first(
    size_t partition_idx) const
  {
    return graph_.partition.local_edge_partition_major_range_first(partition_idx);
  }

  template <bool transposed = is_storage_transposed>
  std::enable_if_t<transposed, vertex_t> local_edge_partition_src_range_last() const
  {
    return graph_.partition.local_edge_partition_minor_range_last();
  }

  template <bool transposed = is_storage_transposed>
  std::enable_if_t<!transposed, vertex_t> local_edge_partition_src_range_last(
    size_t partition_idx) const
  {
    return graph_.partition.local_edge_partition_major_range_last(partition_idx);
  }

  template <bool transposed = is_storage_transposed>
  std::enable_if_t<!transposed, vertex_t> local_edge_partition_src_value_start_offset(
    size_t partition_idx) const
  {
    return graph_.partition.local_edge_partition_major_value_start_offset(partition_idx);
  }

  vertex_t local_edge_partition_dst_range_size() const
  {
    if constexpr (store_transposed) {  // destination range can be non-contiguous
      vertex_t ret{0};
      for (size_t i = 0; i < graph_.partition.number_of_local_edge_partitions(); ++i) {
        ret += graph_.partition.local_edge_partition_major_range_size(i);
      }
      return ret;
    } else {
      return graph_.partition.local_edge_partition_minor_range_size();
    }
  }

  template <bool transposed = is_storage_transposed>
  std::enable_if_t<transposed, vertex_t> local_edge_partition_dst_range_size(
    size_t partition_idx) const
  {
    return local_edge_partition_dst_range_last(partition_idx) -
           local_edge_partition_dst_range_first(partition_idx);
  }

  template <bool transposed = is_storage_transposed>
  std::enable_if_t<!transposed, vertex_t> local_edge_partition_dst_range_first() const
  {
    return graph_.partition.local_edge_partition_minor_range_first();
  }

  template <bool transposed = is_storage_transposed>
  std::enable_if_t<transposed, vertex_t> local_edge_partition_dst_range_first(
    size_t partition_idx) const
  {
    return graph_.partition.local_edge_partition_major_range_first(partition_idx);
  }

  template <bool transposed = is_storage_transposed>
  std::enable_if_t<!transposed, vertex_t> local_edge_partition_dst_range_last() const
  {
    return graph_.partition.local_edge_partition_minor_range_last();
  }

  template <bool transposed = is_storage_transposed>
  std::enable_if_t<transposed, vertex_t> local_edge_partition_dst_range_last(
    size_t partition_idx) const
  {
    return graph_.partition.local_edge_partition_major_range_last(partition_idx);
  }

  template <bool transposed = is_storage_transposed>
  std::enable_if_t<transposed, vertex_t> local_edge_partition_dst_value_start_offset(
    size_t partition_idx) const
  {
    return store_transposed
             ? graph_.partition.local_edge_partition_major_value_start_offset(partition_idx)
             : vertex_t{0};
  }

  bool use_dcs() const
  {
    auto num_segments_per_vertex_partition =
      graph_.edge_partition_segment_offsets.size() / graph_.edge_partition_offsets.size();
    return num_segments_per_vertex_partition >
           (detail::num_sparse_segments_per_vertex_partition + size_t{2});
  }

  std::optional<std::vector<vertex_t>> local_vertex_partition_segment_offsets() const
  {
    auto partition_idx = graph_.partition.coinciding_local_edge_partition_idx();
    return local_edge_partition_segment_offsets(partition_idx);
  }

  std::optional<std::vector<vertex_t>> local_edge_partition_segment_offsets(
    size_t partition_idx) const
  {
    auto num_segments_per_vertex_partition =
      graph_.edge_partition_segment_offsets.size() / graph_.edge_partition_offsets.size();
    return std::vector<vertex_t>(graph_.edge_partition_segment_offsets.begin() +
                                   partition_idx * num_segments_per_vertex_partition,
                                 graph_.edge_partition_segment_offsets.begin() +
                                   (partition_idx + 1) * num_segments_per_vertex_partition);
  }

  std::optional<std::vector<vertex_t>> local_vertex_partition_hypersparse_degree_offsets() const
  {
    auto partition_idx = graph_.partition.coinciding_local_edge_partition_idx();
    return local_edge_partition_hypersparse_degree_offsets(partition_idx);
  }

  std::optional<std::vector<vertex_t>> local_edge_partition_hypersparse_degree_offsets(
    size_t partition_idx) const
  {
    auto num_degrees_per_vertex_partition =
      graph_.edge_partition_hypersparse_degree_offsets
        ? (graph_.edge_partition_hypersparse_degree_offsets->size() /
           graph_.edge_partition_offsets.size())
        : size_t{0};
    return graph_.edge_partition_hypersparse_degree_offsets
             ? std::make_optional<std::vector<vertex_t>>(
                 graph_.edge_partition_hypersparse_degree_offsets->begin() +
                   partition_idx * num_degrees_per_vertex_partition,
                 graph_.edge_partition_hypersparse_degree_offsets->begin() +
                   (partition_idx + 1) * num_degrees_per_vertex_partition)
             : std::nullopt;
  }

  vertex_partition_view_t<vertex_t, true> local_vertex_partition_view() const
  {
    return vertex_partition_view_t<vertex_t, true>(this->number_of_vertices(),
                                                   this->local_vertex_partition_range_first(),
                                                   this->local_vertex_partition_range_last());
  }

  edge_partition_view_t<vertex_t, edge_t, true> local_edge_partition_view(
    size_t partition_idx) const
  {
    vertex_t major_range_first{};
    vertex_t major_range_last{};
    vertex_t minor_range_first{};
    vertex_t minor_range_last{};
    vertex_t major_value_range_start_offset{};
    if constexpr (store_transposed) {
      major_range_first = this->local_edge_partition_dst_range_first(partition_idx);
      major_range_last  = this->local_edge_partition_dst_range_last(partition_idx);
      minor_range_first = this->local_edge_partition_src_range_first();
      minor_range_last  = this->local_edge_partition_src_range_last();
      major_value_range_start_offset =
        this->local_edge_partition_dst_value_start_offset(partition_idx);
    } else {
      major_range_first = this->local_edge_partition_src_range_first(partition_idx);
      major_range_last  = this->local_edge_partition_src_range_last(partition_idx);
      minor_range_first = this->local_edge_partition_dst_range_first();
      minor_range_last  = this->local_edge_partition_dst_range_last();
      major_value_range_start_offset =
        this->local_edge_partition_src_value_start_offset(partition_idx);
    }
    std::optional<vertex_t> major_hypersparse_first{std::nullopt};
    if (this->use_dcs()) {
      major_hypersparse_first =
        major_range_first + (*(this->local_edge_partition_segment_offsets(
                              partition_idx)))[detail::num_sparse_segments_per_vertex_partition];
    }
    return edge_partition_view_t<vertex_t, edge_t, true>(
      graph_.edge_partition_offsets[partition_idx],
      graph_.edge_partition_indices[partition_idx],
      graph_.edge_partition_dcs_nzd_vertices
        ? std::make_optional((*graph_.edge_partition_dcs_nzd_vertices)[partition_idx])
        : std::nullopt,
      graph_.edge_partition_dcs_nzd_range_bitmaps
        ? std::make_optional((*graph_.edge_partition_dcs_nzd_range_bitmaps)[partition_idx])
        : std::nullopt,
      major_hypersparse_first,
      major_range_first,
      major_range_last,
      minor_range_first,
      minor_range_last,
      major_value_range_start_offset);
  }

  edge_t compute_number_of_edges(raft::handle_t const& handle) const;

  /**
   * @deprecated This API is deprecated and replaced by the `cugraph::compute_in_degrees` free
   * function returning a `vertex_property_t`.
   */
  rmm::device_uvector<edge_t> compute_in_degrees(raft::handle_t const& handle) const;
  /**
   * @deprecated This API is deprecated and replaced by the `cugraph::compute_out_degrees` free
   * function returning a `vertex_property_t`.
   */
  rmm::device_uvector<edge_t> compute_out_degrees(raft::handle_t const& handle) const;

  /**
   * @deprecated This API is deprecated and replaced by the `cugraph::compute_max_in_degree` free
   * function.
   */
  edge_t compute_max_in_degree(raft::handle_t const& handle) const;
  /**
   * @deprecated This API is deprecated and replaced by the `cugraph::compute_max_out_degree` free
   * function.
   */
  edge_t compute_max_out_degree(raft::handle_t const& handle) const;

  /**
   * @deprecated This API is deprecated and replaced by the `cugraph::count_self_loops` free
   * function.
   */
  edge_t count_self_loops(raft::handle_t const& handle) const;
  /**
   * @deprecated This API is deprecated and replaced by the `cugraph::count_multi_edges` free
   * function.
   */
  edge_t count_multi_edges(raft::handle_t const& handle) const;

  /**
   * @deprecated This API is deprecated and replaced by the `cugraph::query_edge_existence` free
   * function.
   */
  rmm::device_uvector<bool> has_edge(raft::handle_t const& handle,
                                     /* (edge_srcs, edge_dsts) should be pre-shuffled */
                                     raft::device_span<vertex_t const> edge_srcs,
                                     raft::device_span<vertex_t const> edge_dsts,
                                     bool do_expensive_check = false) const;

  /**
   * @deprecated This API is deprecated and replaced by the `cugraph::compute_edge_multiplicities`
   * free function.
   */
  rmm::device_uvector<edge_t> compute_multiplicity(
    raft::handle_t const& handle,
    /* (edge_srcs, edge_dsts) should be pre-shuffled */
    raft::device_span<vertex_t const> edge_srcs,
    raft::device_span<vertex_t const> edge_dsts,
    bool do_expensive_check = false) const;

  raft::device_span<edge_t const> local_edge_partition_offsets(size_t partition_idx) const
  {
    return graph_.edge_partition_offsets[partition_idx];
  }

  raft::device_span<vertex_t const> local_edge_partition_indices(size_t partition_idx) const
  {
    return graph_.edge_partition_indices[partition_idx];
  }

  template <bool transposed = is_storage_transposed>
  std::enable_if_t<transposed, std::optional<raft::device_span<vertex_t const>>>
  local_sorted_unique_edge_srcs() const
  {
    return graph_.local_sorted_unique_edge_srcs;
  }

  template <bool transposed = is_storage_transposed>
  std::enable_if_t<!transposed, std::optional<raft::device_span<vertex_t const>>>
  local_sorted_unique_edge_srcs(size_t partition_idx) const
  {
    return graph_.local_sorted_unique_edge_srcs
             ? std::optional<raft::device_span<vertex_t const>>{(
                 *graph_.local_sorted_unique_edge_srcs)[partition_idx]}
             : std::nullopt;
  }

  template <bool transposed = is_storage_transposed>
  std::enable_if_t<transposed, std::optional<raft::device_span<vertex_t const>>>
  local_sorted_unique_edge_src_chunk_start_offsets() const
  {
    return graph_.local_sorted_unique_edge_src_chunk_start_offsets;
  }

  template <bool transposed = is_storage_transposed>
  std::enable_if_t<!transposed, std::optional<raft::device_span<vertex_t const>>>
  local_sorted_unique_edge_src_chunk_start_offsets(size_t partition_idx) const
  {
    return graph_.local_sorted_unique_edge_src_chunk_start_offsets
             ? std::optional<raft::device_span<vertex_t const>>{(
                 *graph_.local_sorted_unique_edge_src_chunk_start_offsets)[partition_idx]}
             : std::nullopt;
  }

  std::optional<vertex_t> local_sorted_unique_edge_src_chunk_size() const
  {
    return graph_.local_sorted_unique_edge_src_chunk_size;
  }

  template <bool transposed = is_storage_transposed>
  std::enable_if_t<transposed, std::optional<raft::host_span<vertex_t const>>>
  local_sorted_unique_edge_src_vertex_partition_offsets() const
  {
    return graph_.local_sorted_unique_edge_src_vertex_partition_offsets;
  }

  template <bool transposed = is_storage_transposed>
  std::enable_if_t<!transposed, std::optional<raft::device_span<vertex_t const>>>
  local_sorted_unique_edge_dsts() const
  {
    return graph_.local_sorted_unique_edge_dsts;
  }

  template <bool transposed = is_storage_transposed>
  std::enable_if_t<transposed, std::optional<raft::device_span<vertex_t const>>>
  local_sorted_unique_edge_dsts(size_t partition_idx) const
  {
    return graph_.local_sorted_unique_edge_dsts
             ? std::optional<raft::device_span<vertex_t const>>{(
                 *graph_.local_sorted_unique_edge_dsts)[partition_idx]}
             : std::nullopt;
  }

  template <bool transposed = is_storage_transposed>
  std::enable_if_t<!transposed, std::optional<raft::device_span<vertex_t const>>>
  local_sorted_unique_edge_dst_chunk_start_offsets() const
  {
    return graph_.local_sorted_unique_edge_dst_chunk_start_offsets;
  }

  template <bool transposed = is_storage_transposed>
  std::enable_if_t<transposed, std::optional<raft::device_span<vertex_t const>>>
  local_sorted_unique_edge_dst_chunk_start_offsets(size_t partition_idx) const
  {
    return graph_.local_sorted_unique_edge_dst_chunk_start_offsets
             ? std::optional<raft::device_span<vertex_t const>>{(
                 *graph_.local_sorted_unique_edge_dst_chunk_start_offsets)[partition_idx]}
             : std::nullopt;
  }

  std::optional<vertex_t> local_sorted_unique_edge_dst_chunk_size() const
  {
    return graph_.local_sorted_unique_edge_dst_chunk_size;
  }

  template <bool transposed = is_storage_transposed>
  std::enable_if_t<!transposed, std::optional<raft::host_span<vertex_t const>>>
  local_sorted_unique_edge_dst_vertex_partition_offsets() const
  {
    return graph_.local_sorted_unique_edge_dst_vertex_partition_offsets;
  }

  void attach_edge_mask(edge_property_view_t<edge_t, uint32_t const*, bool> edge_mask_view)
  {
    edge_mask_view_ = edge_mask_view;
  }

  void clear_edge_mask() { edge_mask_view_ = std::nullopt; }

  bool has_edge_mask() const { return edge_mask_view_.has_value(); }

  std::optional<edge_property_view_t<edge_t, uint32_t const*, bool>> edge_mask_view() const
  {
    return edge_mask_view_;
  }

 private:
  std::conditional_t<dynamic,
                     detail::dynamic_graph_view_t<vertex_t, edge_t, store_transposed, true>,
                     detail::static_graph_view_t<vertex_t, edge_t, store_transposed, true>>
    graph_{};

  std::optional<edge_property_view_t<edge_t, uint32_t const*, bool>> edge_mask_view_{std::nullopt};
};

// single-GPU version
template <typename vertex_t, typename edge_t, bool store_transposed, bool dynamic>
class graph_view_t<vertex_t, edge_t, store_transposed, false, dynamic>
  : public detail::graph_base_t<vertex_t, edge_t> {
 public:
  using vertex_type                           = vertex_t;
  using edge_type                             = edge_t;
  static constexpr bool is_storage_transposed = store_transposed;
  static constexpr bool is_multi_gpu          = false;
  static constexpr bool is_dynamic            = dynamic;

  graph_view_t(raft::device_span<edge_t const> offsets,
               raft::device_span<vertex_t const> indices,
               graph_view_meta_t<vertex_t, edge_t, store_transposed, false> meta)
    requires(!dynamic);

  graph_view_t(raft::device_span<uint64_t const> major_metadata,
               raft::device_span<typename dynamic::block_storage_t<vertex_t>::iterator const* const>
                 minor_slab_iterators,
               raft::device_span<typename dynamic::block_storage_t<uint64_t>::iterator const* const>
                 multi_block_metadata_slab_iterators,
               graph_view_meta_t<vertex_t, edge_t, store_transposed, false> meta) requires(dynamic);

  raft::host_span<vertex_t const> vertex_partition_range_offsets() const
  {
    return raft::host_span<vertex_t const>(graph_.vertex_partition_range_offsets.data(),
                                           graph_.vertex_partition_range_offsets.size());
  }

  raft::host_span<vertex_t const> vertex_partition_range_lasts() const
  {
    return raft::host_span<vertex_t const>(graph_.vertex_partition_range_offsets.data() + 1,
                                           graph_.vertex_partition_range_offsets.size() - 1);
  }

  std::tuple<vertex_t, vertex_t> local_vertex_partition_range() const
  {
    return std::make_tuple(vertex_t{0}, this->number_of_vertices());
  }

  vertex_t local_vertex_partition_range_size() const { return this->number_of_vertices(); }

  constexpr vertex_t local_vertex_partition_range_first() const { return vertex_t{0}; }

  vertex_t local_vertex_partition_range_last() const { return this->number_of_vertices(); }

  vertex_t vertex_partition_range_first(size_t partition_idx) const
  {
    assert(partition_idx == 0);
    return vertex_t{0};
  }

  vertex_t vertex_partition_range_last(size_t partition_idx) const
  {
    assert(partition_idx == 0);
    return this->number_of_vertices();
  }

  vertex_t vertex_partition_range_size(size_t partition_idx) const
  {
    assert(partition_idx == 0);
    return this->number_of_vertices();
  }

  constexpr bool in_local_vertex_partition_range_nocheck(vertex_t v) const { return true; }

  constexpr size_t number_of_local_edge_partitions() const { return size_t(1); }

  vertex_t local_edge_partition_src_range_size(size_t partition_idx = 0) const
  {
    assert(partition_idx == 0);
    return this->number_of_vertices();
  }

  vertex_t local_edge_partition_src_range_first(size_t partition_idx = 0) const
  {
    assert(partition_idx == 0);
    return vertex_t{0};
  }

  vertex_t local_edge_partition_src_range_last(size_t partition_idx = 0) const
  {
    assert(partition_idx == 0);
    return this->number_of_vertices();
  }

  vertex_t local_edge_partition_src_value_start_offset(size_t partition_idx = 0) const
  {
    assert(partition_idx == 0);
    return vertex_t{0};
  }

  vertex_t local_edge_partition_dst_range_size(size_t partition_idx = 0) const
  {
    assert(partition_idx == 0);
    return this->number_of_vertices();
  }

  vertex_t local_edge_partition_dst_range_first(size_t partition_idx = 0) const
  {
    assert(partition_idx == 0);
    return vertex_t{0};
  }

  vertex_t local_edge_partition_dst_range_last(size_t partition_idx = 0) const
  {
    assert(partition_idx == 0);
    return this->number_of_vertices();
  }

  vertex_t local_edge_partition_dst_value_start_offset(size_t partition_idx = 0) const
  {
    assert(partition_idx == 0);
    return vertex_t{0};
  }

  bool use_dcs() const { return false; }

  std::optional<std::vector<vertex_t>> local_vertex_partition_segment_offsets() const
  {
    return local_edge_partition_segment_offsets(size_t{0});
  }

  std::optional<std::vector<vertex_t>> local_edge_partition_segment_offsets(
    size_t partition_idx = 0) const
  {
    assert(partition_idx == 0);
    if constexpr (dynamic) {
      return std::nullopt;
    } else {
      return graph_.segment_offsets;
    }
  }

  std::optional<std::vector<vertex_t>> local_vertex_partition_hypersparse_degree_offsets() const
  {
    return local_edge_partition_hypersparse_degree_offsets(size_t{0});
  }

  std::optional<std::vector<vertex_t>> local_edge_partition_hypersparse_degree_offsets(
    size_t partition_idx = 0) const
  {
    assert(partition_idx == 0);
    return std::nullopt;
  }

  vertex_partition_view_t<vertex_t, false> local_vertex_partition_view() const
  {
    return vertex_partition_view_t<vertex_t, false>(this->number_of_vertices());
  }

  edge_partition_view_t<vertex_t, edge_t, false> local_edge_partition_view(
    size_t partition_idx = 0) const requires(!dynamic)
  {
    assert(partition_idx == 0);  // there is only one edge partition in single-GPU
    return edge_partition_view_t<vertex_t, edge_t, false>(
      graph_.offsets, graph_.indices, this->number_of_vertices());
  }

  // FIXME: requires(!dynamic) constraints below should be removed as dynamic graph support is
  // added
  edge_t compute_number_of_edges(raft::handle_t const& handle) const requires(!dynamic);

  /**
   * @deprecated This API is deprecated and replaced by the `cugraph::compute_in_degrees` free
   * function returning a `vertex_property_t`.
   */
  rmm::device_uvector<edge_t> compute_in_degrees(raft::handle_t const& handle) const
    requires(!dynamic);
  /**
   * @deprecated This API is deprecated and replaced by the `cugraph::compute_out_degrees` free
   * function returning a `vertex_property_t`.
   */
  rmm::device_uvector<edge_t> compute_out_degrees(raft::handle_t const& handle) const
    requires(!dynamic);

  /**
   * @deprecated This API is deprecated and replaced by the `cugraph::compute_max_in_degree` free
   * function.
   */
  edge_t compute_max_in_degree(raft::handle_t const& handle) const requires(!dynamic);
  /**
   * @deprecated This API is deprecated and replaced by the `cugraph::compute_max_out_degree` free
   * function.
   */
  edge_t compute_max_out_degree(raft::handle_t const& handle) const requires(!dynamic);

  /**
   * @deprecated This API is deprecated and replaced by the `cugraph::count_self_loops` free
   * function.
   */
  edge_t count_self_loops(raft::handle_t const& handle) const requires(!dynamic);
  /**
   * @deprecated This API is deprecated and replaced by the `cugraph::count_multi_edges` free
   * function.
   */
  edge_t count_multi_edges(raft::handle_t const& handle) const requires(!dynamic);

  /**
   * @deprecated This API is deprecated and replaced by the `cugraph::query_edge_existence` free
   * function.
   */
  rmm::device_uvector<bool> has_edge(raft::handle_t const& handle,
                                     raft::device_span<vertex_t const> edge_srcs,
                                     raft::device_span<vertex_t const> edge_dsts,
                                     bool do_expensive_check = false) const requires(!dynamic);

  /**
   * @deprecated This API is deprecated and replaced by the `cugraph::compute_edge_multiplicities`
   * free function.
   */
  rmm::device_uvector<edge_t> compute_multiplicity(raft::handle_t const& handle,
                                                   raft::device_span<vertex_t const> edge_srcs,
                                                   raft::device_span<vertex_t const> edge_dsts,
                                                   bool do_expensive_check = false) const
    requires(!dynamic);

  raft::device_span<edge_t const> local_edge_partition_offsets(size_t partition_idx = 0) const
    requires(!dynamic)
  {
    assert(partition_idx == 0);
    return graph_.offsets;
  }

  raft::device_span<vertex_t const> local_edge_partition_indices(size_t partition_idx = 0) const
    requires(!dynamic)
  {
    assert(partition_idx == 0);
    return graph_.indices;
  }

  raft::device_span<uint64_t const> local_edge_partition_major_metadata(
    size_t partition_idx = 0) const requires(dynamic)
  {
    assert(partition_idx == 0);
    return graph_.major_metadata;
  }

  raft::device_span<typename dynamic::block_storage_t<vertex_t>::iterator const* const>
  minor_slab_iterators() const requires(dynamic)
  {
    return graph_.minor_slab_iterators;
  }

  raft::device_span<typename dynamic::block_storage_t<uint64_t>::iterator const* const>
  multi_block_metadata_slab_iterators() const requires(dynamic)
  {
    return graph_.multi_block_metadata_slab_iterators;
  }

  template <bool transposed = is_storage_transposed>
  std::enable_if_t<transposed, std::optional<raft::device_span<vertex_t const>>>
  local_sorted_unique_edge_srcs() const
  {
    return std::nullopt;
  }

  template <bool transposed = is_storage_transposed>
  std::enable_if_t<!transposed, std::optional<raft::device_span<vertex_t const>>>
  local_sorted_unique_edge_srcs(size_t partition_idx = 0) const
  {
    assert(partition_idx == 0);
    return std::nullopt;
  }

  template <bool transposed = is_storage_transposed>
  std::enable_if_t<transposed, std::optional<raft::device_span<vertex_t const>>>
  local_sorted_unique_edge_src_chunk_start_offsets() const
  {
    return std::nullopt;
  }

  template <bool transposed = is_storage_transposed>
  std::enable_if_t<!transposed, std::optional<raft::device_span<vertex_t const>>>
  local_sorted_unique_edge_src_chunk_start_offsets(size_t partition_idx = 0) const
  {
    assert(partition_idx == 0);
    return std::nullopt;
  }

  std::optional<vertex_t> local_sorted_unique_edge_src_chunk_size() const { return std::nullopt; }

  template <bool transposed = is_storage_transposed>
  std::enable_if_t<transposed, std::optional<raft::host_span<vertex_t const>>>
  local_sorted_unique_edge_src_vertex_partition_offsets() const
  {
    return std::nullopt;
  }

  template <bool transposed = is_storage_transposed>
  std::enable_if_t<!transposed, std::optional<raft::device_span<vertex_t const>>>
  local_sorted_unique_edge_dsts() const
  {
    return std::nullopt;
  }

  template <bool transposed = is_storage_transposed>
  std::enable_if_t<transposed, std::optional<raft::device_span<vertex_t const>>>
  local_sorted_unique_edge_dsts(size_t partition_idx = 0) const
  {
    assert(partition_idx == 0);
    return std::nullopt;
  }

  template <bool transposed = is_storage_transposed>
  std::enable_if_t<!transposed, std::optional<raft::device_span<vertex_t const>>>
  local_sorted_unique_edge_dst_chunk_start_offsets() const
  {
    return std::nullopt;
  }

  template <bool transposed = is_storage_transposed>
  std::enable_if_t<transposed, std::optional<raft::device_span<vertex_t const>>>
  local_sorted_unique_edge_dst_chunk_start_offsets(size_t partition_idx = 0) const
  {
    assert(partition_idx == 0);
    return std::nullopt;
  }

  std::optional<vertex_t> local_sorted_unique_edge_dst_chunk_size() const { return std::nullopt; }

  template <bool transposed = is_storage_transposed>
  std::enable_if_t<!transposed, std::optional<raft::host_span<vertex_t const>>>
  local_sorted_unique_edge_dst_vertex_partition_offsets() const
  {
    return std::nullopt;
  }

  void attach_edge_mask(edge_property_view_t<edge_t, uint32_t const*, bool> edge_mask_view)
  {
    edge_mask_view_ = edge_mask_view;
  }

  void clear_edge_mask() { edge_mask_view_ = std::nullopt; }

  bool has_edge_mask() const { return edge_mask_view_.has_value(); }

  std::optional<edge_property_view_t<edge_t, uint32_t const*, bool>> edge_mask_view() const
  {
    return edge_mask_view_;
  }

 private:
  std::conditional_t<dynamic,
                     detail::dynamic_graph_view_t<vertex_t, edge_t, store_transposed, false>,
                     detail::static_graph_view_t<vertex_t, edge_t, store_transposed, false>>
    graph_{};

  std::optional<edge_property_view_t<edge_t, uint32_t const*, bool>> edge_mask_view_{std::nullopt};
};

}  // namespace CUGRAPH_EXPORT cugraph
