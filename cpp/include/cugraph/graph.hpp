/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cugraph/dynamic/allocator/block_allocator.hpp>
#include <cugraph/dynamic/allocator/block_storage.hpp>
#include <cugraph/export.hpp>
#include <cugraph/graph_view.hpp>
#include <cugraph/utilities/error.hpp>

#include <raft/core/device_span.hpp>
#include <raft/core/handle.hpp>

#include <rmm/device_uvector.hpp>

#include <bit>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

/** @defgroup cpp_api cuGraph C++ API
 *  @{
 */

namespace CUGRAPH_EXPORT cugraph {

namespace detail {

template <typename vertex_t, typename edge_t, bool multi_gpu, typename Enable = void>
struct graph_meta_t;

// multi-GPU version
template <typename vertex_t, typename edge_t, bool multi_gpu>
struct graph_meta_t<vertex_t, edge_t, multi_gpu, std::enable_if_t<multi_gpu>> {
  vertex_t number_of_vertices{};
  edge_t number_of_edges{};
  graph_properties_t properties{};

  partition_t<vertex_t> partition{};

  std::vector<vertex_t> edge_partition_segment_offsets{};
  std::optional<std::vector<vertex_t>> edge_partition_hypersparse_degree_offsets{};

  vertex_t num_local_unique_edge_srcs{};
  vertex_t num_local_unique_edge_dsts{};
};

// single-GPU version
template <typename vertex_t, typename edge_t, bool multi_gpu>
struct graph_meta_t<vertex_t, edge_t, multi_gpu, std::enable_if_t<!multi_gpu>> {
  vertex_t number_of_vertices{};
  graph_properties_t properties{};

  // segment offsets based on vertex degree, relevant only if vertex IDs are renumbered
  std::optional<std::vector<vertex_t>> segment_offsets{std::nullopt};
};

inline constexpr size_t dynamic_graph_max_elements_per_edge_data_slab = size_t{1} << 23;
// the maximum local degree is dynamic_graph_max_elements_per_edge_data_slab *
// dynamic_graph_max_elements_per_metadata_slab
inline constexpr size_t dynamic_graph_max_elements_per_metadata_slab = size_t{1} << 13;

// adjacency metadata word, from the most significant bit:
// tag (tag_bits) | cap_log (cap_log_bits) | block_index and size - 1 (block_field_bits) | slab_id
// (slab_id_bits)
// The tag selects how the neighbors of a major are stored:
// 00 (inline_tag): the remaining 64 - tag_bits bits store the vertex ID of the only neighbor, or
//     are all 1s if the major has no neighbors (empty_inline_word).
// 01 (single_block_tag): the word addresses a block of neighbors.
// 10 (multi_block_tag): the word addresses a block of multi-block metadata words, and each
//     multi-block metadata word is a single-block word.
// 11: unused.
// A block holds 2^cap_log elements. The block field stores block_index in its upper
// block_field_bits - cap_log bits and size - 1 (size is in [1, 2^cap_log]) in its lower cap_log
// bits.
namespace adjacency_metadata_word {
static_assert(std::has_single_bit(dynamic_graph_max_elements_per_edge_data_slab) &&
                std::has_single_bit(dynamic_graph_max_elements_per_metadata_slab),
              "dynamic graph slab sizes should be powers of two.");
constexpr int tag_bits     = 2;
constexpr int cap_log_bits = 5;
constexpr int block_field_bits =
  static_cast<int>(std::bit_width(dynamic_graph_max_elements_per_edge_data_slab)) - 1;
constexpr int slab_id_bits = 64 - tag_bits - cap_log_bits - block_field_bits;
static_assert(
  (block_field_bits < (1 << cap_log_bits)) && (slab_id_bits > 0),
  "dynamic_graph_max_elements_per_edge_data_slab does not fit in the adjacency metadata word.");
static_assert(dynamic_graph_max_elements_per_metadata_slab <= (size_t{1} << block_field_bits),
              "dynamic_graph_max_elements_per_metadata_slab does not fit in the block field.");

constexpr int tag_shift              = 64 - tag_bits;
constexpr uint64_t tag_mask          = uint64_t{3} << tag_shift;
constexpr uint64_t inline_tag        = uint64_t{0} << tag_shift;
constexpr uint64_t empty_inline_word = inline_tag | ~tag_mask;
constexpr uint64_t single_block_tag  = uint64_t{1} << tag_shift;
constexpr uint64_t multi_block_tag   = uint64_t{2} << tag_shift;
constexpr int cap_log_shift          = block_field_bits + slab_id_bits;
constexpr uint64_t cap_log_mask      = (uint64_t{1} << cap_log_bits) - 1;
constexpr int block_field_shift      = slab_id_bits;
constexpr uint64_t block_field_mask  = (uint64_t{1} << block_field_bits) - 1;
constexpr uint64_t slab_id_mask      = (uint64_t{1} << slab_id_bits) - 1;
// a block in the largest bin spans a whole slab
constexpr int max_bin = block_field_bits;
}  // namespace adjacency_metadata_word

template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
struct dynamic_graph_t;

// multi-GPU version
template <typename vertex_t, typename edge_t, bool store_transposed>
struct dynamic_graph_t<vertex_t, edge_t, store_transposed, true> {
  dynamic_graph_t(raft::handle_t const& handle)
    : allocator(dynamic_graph_max_elements_per_edge_data_slab),
      minors(dynamic_graph_max_elements_per_edge_data_slab, handle.get_stream()),
      multi_block_metadata_allocator(dynamic_graph_max_elements_per_metadata_slab),
      multi_block_metadata(dynamic_graph_max_elements_per_metadata_slab, handle.get_stream())
  {
  }

  // one 8-byte adjacency metadata word per major, one vector per local edge partition
  std::vector<rmm::device_uvector<uint64_t>> edge_partition_major_metadata{};

  // shared by every local edge partition
  dynamic::block_allocator_t allocator;
  dynamic::block_storage_t<vertex_t> minors;
  dynamic::block_allocator_t multi_block_metadata_allocator;
  dynamic::block_storage_t<uint64_t> multi_block_metadata;

  partition_t<vertex_t> partition{};
};

// single-GPU version
template <typename vertex_t, typename edge_t, bool store_transposed>
struct dynamic_graph_t<vertex_t, edge_t, store_transposed, false> {
  dynamic_graph_t(raft::handle_t const& handle)
    : major_metadata(0, handle.get_stream()),
      allocator(dynamic_graph_max_elements_per_edge_data_slab),
      minors(dynamic_graph_max_elements_per_edge_data_slab, handle.get_stream()),
      multi_block_metadata_allocator(dynamic_graph_max_elements_per_metadata_slab),
      multi_block_metadata(dynamic_graph_max_elements_per_metadata_slab, handle.get_stream())
  {
  }

  // one 8-byte adjacency metadata word per major
  rmm::device_uvector<uint64_t> major_metadata;

  dynamic::block_allocator_t allocator;
  dynamic::block_storage_t<vertex_t> minors;
  dynamic::block_allocator_t multi_block_metadata_allocator;
  dynamic::block_storage_t<uint64_t> multi_block_metadata;
};

template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
struct static_graph_t;

// multi-GPU version
template <typename vertex_t, typename edge_t, bool store_transposed>
struct static_graph_t<vertex_t, edge_t, store_transposed, true> {
  static_graph_t(raft::handle_t const&) {}

  std::vector<rmm::device_uvector<edge_t>> edge_partition_offsets{};
  std::vector<rmm::device_uvector<vertex_t>> edge_partition_indices{};

  // nzd: nonzero (local) degree
  std::optional<std::vector<rmm::device_uvector<vertex_t>>> edge_partition_dcs_nzd_vertices{
    std::nullopt};
  std::optional<std::vector<rmm::device_uvector<uint32_t>>> edge_partition_dcs_nzd_range_bitmaps{
    std::nullopt};
  partition_t<vertex_t> partition{};

  // segment offsets within the vertex partition based on vertex degree
  std::vector<vertex_t> edge_partition_segment_offsets{};
  std::optional<std::vector<vertex_t>> edge_partition_hypersparse_degree_offsets{};

  // if valid, store row/column properties in key/value pairs (this saves memory if # unique edge
  // sources/destinations << V / major_comm_size|minor_comm_size).

  std::conditional_t<store_transposed,
                     std::optional<rmm::device_uvector<vertex_t>>,
                     std::optional<std::vector<rmm::device_uvector<vertex_t>>>>
    local_sorted_unique_edge_srcs{std::nullopt};
  std::conditional_t<store_transposed,
                     std::optional<rmm::device_uvector<vertex_t>>,
                     std::optional<std::vector<rmm::device_uvector<vertex_t>>>>
    local_sorted_unique_edge_src_chunk_start_offsets{std::nullopt};
  std::optional<vertex_t> local_sorted_unique_edge_src_chunk_size{std::nullopt};
  std::conditional_t<store_transposed,
                     std::optional<std::vector<vertex_t>>,
                     std::optional<std::byte> /* dummy */>
    local_sorted_unique_edge_src_vertex_partition_offsets{std::nullopt};

  std::conditional_t<store_transposed,
                     std::optional<std::vector<rmm::device_uvector<vertex_t>>>,
                     std::optional<rmm::device_uvector<vertex_t>>>
    local_sorted_unique_edge_dsts{std::nullopt};
  std::conditional_t<store_transposed,
                     std::optional<std::vector<rmm::device_uvector<vertex_t>>>,
                     std::optional<rmm::device_uvector<vertex_t>>>
    local_sorted_unique_edge_dst_chunk_start_offsets{std::nullopt};
  std::optional<vertex_t> local_sorted_unique_edge_dst_chunk_size{std::nullopt};
  std::conditional_t<!store_transposed,
                     std::optional<std::vector<vertex_t>>,
                     std::optional<std::byte> /* dummy */>
    local_sorted_unique_edge_dst_vertex_partition_offsets{std::nullopt};
};

// single-GPU version
template <typename vertex_t, typename edge_t, bool store_transposed>
struct static_graph_t<vertex_t, edge_t, store_transposed, false> {
  static_graph_t(raft::handle_t const& handle)
    : offsets(0, handle.get_stream()), indices(0, handle.get_stream())
  {
  }

  rmm::device_uvector<edge_t> offsets;
  rmm::device_uvector<vertex_t> indices;

  // segment offsets based on vertex degree, relevant only if sorted_by_global_degree is true
  std::optional<std::vector<vertex_t>> segment_offsets{};
};

}  // namespace detail

// graph_t is an owning graph class (note that graph_view_t is a non-owning graph class)
template <typename vertex_t,
          typename edge_t,
          bool store_transposed,
          bool multi_gpu,
          bool dynamic = false>
class graph_t;

// multi-GPU version
template <typename vertex_t, typename edge_t, bool store_transposed, bool dynamic>
class graph_t<vertex_t, edge_t, store_transposed, true, dynamic>
  : public detail::graph_base_t<vertex_t, edge_t> {
 public:
  using vertex_type                           = vertex_t;
  using edge_type                             = edge_t;
  static constexpr bool is_storage_transposed = store_transposed;
  static constexpr bool is_multi_gpu          = true;
  static constexpr bool is_dynamic            = dynamic;

  graph_t(raft::handle_t const& handle) : detail::graph_base_t<vertex_t, edge_t>(), graph_(handle)
  {
  }

  graph_t(
    raft::handle_t const& handle,
    std::vector<rmm::device_uvector<edge_t>>&& edge_partition_offsets,
    std::vector<rmm::device_uvector<vertex_t>>&& edge_partition_indices,
    std::optional<std::vector<rmm::device_uvector<vertex_t>>>&& edge_partition_dcs_nzd_vertices,
    detail::graph_meta_t<vertex_t, edge_t, true> meta,
    bool do_expensive_check = false) requires(!dynamic);

  edge_t number_of_edges() const { return this->number_of_edges_; }

  graph_view_t<vertex_t, edge_t, store_transposed, true> view() const requires(!dynamic)
  {
    std::vector<raft::device_span<edge_t const>> offsets(graph_.edge_partition_offsets.size());
    std::vector<raft::device_span<vertex_t const>> indices(graph_.edge_partition_indices.size());
    auto dcs_nzd_vertices = graph_.edge_partition_dcs_nzd_vertices
                              ? std::make_optional<std::vector<raft::device_span<vertex_t const>>>(
                                  graph_.edge_partition_dcs_nzd_vertices->size())
                              : std::nullopt;
    auto dcs_nzd_range_bitmaps =
      graph_.edge_partition_dcs_nzd_range_bitmaps
        ? std::make_optional<std::vector<raft::device_span<uint32_t const>>>(
            graph_.edge_partition_dcs_nzd_range_bitmaps->size())
        : std::nullopt;
    for (size_t i = 0; i < offsets.size(); ++i) {
      offsets[i] = raft::device_span<edge_t const>(graph_.edge_partition_offsets[i].data(),
                                                   graph_.edge_partition_offsets[i].size());
      indices[i] = raft::device_span<vertex_t const>(graph_.edge_partition_indices[i].data(),
                                                     graph_.edge_partition_indices[i].size());
      if (dcs_nzd_vertices) {
        (*dcs_nzd_vertices)[i] =
          raft::device_span<vertex_t const>((*graph_.edge_partition_dcs_nzd_vertices)[i].data(),
                                            (*graph_.edge_partition_dcs_nzd_vertices)[i].size());
      }
      if (dcs_nzd_range_bitmaps) {
        (*dcs_nzd_range_bitmaps)[i] = raft::device_span<uint32_t const>(
          (*graph_.edge_partition_dcs_nzd_range_bitmaps)[i].data(),
          (*graph_.edge_partition_dcs_nzd_range_bitmaps)[i].size());
      }
    }

    std::conditional_t<store_transposed,
                       std::optional<raft::device_span<vertex_t const>>,
                       std::optional<std::vector<raft::device_span<vertex_t const>>>>
      local_sorted_unique_edge_srcs{std::nullopt};
    std::conditional_t<store_transposed,
                       std::optional<raft::device_span<vertex_t const>>,
                       std::optional<std::vector<raft::device_span<vertex_t const>>>>
      local_sorted_unique_edge_src_chunk_start_offsets{std::nullopt};
    std::conditional_t<store_transposed,
                       std::optional<raft::host_span<vertex_t const>>,
                       std::optional<std::byte>>
      local_sorted_unique_edge_src_vertex_partition_offsets{std::nullopt};

    std::conditional_t<store_transposed,
                       std::optional<std::vector<raft::device_span<vertex_t const>>>,
                       std::optional<raft::device_span<vertex_t const>>>
      local_sorted_unique_edge_dsts{std::nullopt};
    std::conditional_t<store_transposed,
                       std::optional<std::vector<raft::device_span<vertex_t const>>>,
                       std::optional<raft::device_span<vertex_t const>>>
      local_sorted_unique_edge_dst_chunk_start_offsets{std::nullopt};
    std::conditional_t<!store_transposed,
                       std::optional<raft::host_span<vertex_t const>>,
                       std::optional<std::byte>>
      local_sorted_unique_edge_dst_vertex_partition_offsets{std::nullopt};

    if (graph_.local_sorted_unique_edge_srcs) {
      if constexpr (store_transposed) {  // minor
        local_sorted_unique_edge_srcs =
          raft::device_span<vertex_t const>(graph_.local_sorted_unique_edge_srcs->begin(),
                                            graph_.local_sorted_unique_edge_srcs->end());
        local_sorted_unique_edge_src_chunk_start_offsets = raft::device_span<vertex_t const>(
          graph_.local_sorted_unique_edge_src_chunk_start_offsets->begin(),
          graph_.local_sorted_unique_edge_src_chunk_start_offsets->end());
        local_sorted_unique_edge_src_vertex_partition_offsets = raft::host_span<vertex_t const>(
          graph_.local_sorted_unique_edge_src_vertex_partition_offsets->data(),
          graph_.local_sorted_unique_edge_src_vertex_partition_offsets->data() +
            graph_.local_sorted_unique_edge_src_vertex_partition_offsets->size());
      } else {  // major
        local_sorted_unique_edge_srcs = std::vector<raft::device_span<vertex_t const>>(
          graph_.local_sorted_unique_edge_srcs->size());
        local_sorted_unique_edge_src_chunk_start_offsets =
          std::vector<raft::device_span<vertex_t const>>(
            graph_.local_sorted_unique_edge_src_chunk_start_offsets->size());
        for (size_t i = 0; i < local_sorted_unique_edge_srcs->size(); ++i) {
          (*local_sorted_unique_edge_srcs)[i] =
            raft::device_span<vertex_t const>((*graph_.local_sorted_unique_edge_srcs)[i].begin(),
                                              (*graph_.local_sorted_unique_edge_srcs)[i].end());
          (*local_sorted_unique_edge_src_chunk_start_offsets)[i] =
            raft::device_span<vertex_t const>(
              (*graph_.local_sorted_unique_edge_src_chunk_start_offsets)[i].begin(),
              (*graph_.local_sorted_unique_edge_src_chunk_start_offsets)[i].end());
        }
      }
    }

    if (graph_.local_sorted_unique_edge_dsts) {
      if constexpr (store_transposed) {  // major
        local_sorted_unique_edge_dsts = std::vector<raft::device_span<vertex_t const>>(
          graph_.local_sorted_unique_edge_dsts->size());
        local_sorted_unique_edge_dst_chunk_start_offsets =
          std::vector<raft::device_span<vertex_t const>>(
            graph_.local_sorted_unique_edge_dst_chunk_start_offsets->size());
        for (size_t i = 0; i < local_sorted_unique_edge_dsts->size(); ++i) {
          (*local_sorted_unique_edge_dsts)[i] =
            raft::device_span<vertex_t const>((*graph_.local_sorted_unique_edge_dsts)[i].begin(),
                                              (*graph_.local_sorted_unique_edge_dsts)[i].end());
          (*local_sorted_unique_edge_dst_chunk_start_offsets)[i] =
            raft::device_span<vertex_t const>(
              (*graph_.local_sorted_unique_edge_dst_chunk_start_offsets)[i].begin(),
              (*graph_.local_sorted_unique_edge_dst_chunk_start_offsets)[i].end());
        }
      } else {  // minor
        local_sorted_unique_edge_dsts =
          raft::device_span<vertex_t const>(graph_.local_sorted_unique_edge_dsts->begin(),
                                            graph_.local_sorted_unique_edge_dsts->end());
        local_sorted_unique_edge_dst_chunk_start_offsets = raft::device_span<vertex_t const>(
          graph_.local_sorted_unique_edge_dst_chunk_start_offsets->begin(),
          graph_.local_sorted_unique_edge_dst_chunk_start_offsets->end());
        local_sorted_unique_edge_dst_vertex_partition_offsets = raft::host_span<vertex_t const>(
          graph_.local_sorted_unique_edge_dst_vertex_partition_offsets->data(),
          graph_.local_sorted_unique_edge_dst_vertex_partition_offsets->data() +
            graph_.local_sorted_unique_edge_dst_vertex_partition_offsets->size());
      }
    }

    return graph_view_t<vertex_t, edge_t, store_transposed, true>(
      offsets,
      indices,
      dcs_nzd_vertices,
      dcs_nzd_range_bitmaps,
      graph_view_meta_t<vertex_t, edge_t, store_transposed, true>{
        this->number_of_vertices(),
        this->number_of_edges(),
        this->properties_,
        graph_.partition,
        graph_.edge_partition_segment_offsets,
        graph_.edge_partition_hypersparse_degree_offsets,
        local_sorted_unique_edge_srcs,
        local_sorted_unique_edge_src_chunk_start_offsets,
        graph_.local_sorted_unique_edge_src_chunk_size,
        local_sorted_unique_edge_src_vertex_partition_offsets,
        local_sorted_unique_edge_dsts,
        local_sorted_unique_edge_dst_chunk_start_offsets,
        graph_.local_sorted_unique_edge_dst_chunk_size,
        local_sorted_unique_edge_dst_vertex_partition_offsets});
  }

 private:
  std::conditional_t<dynamic,
                     detail::dynamic_graph_t<vertex_t, edge_t, store_transposed, true>,
                     detail::static_graph_t<vertex_t, edge_t, store_transposed, true>>
    graph_;
};

// single-GPU version
template <typename vertex_t, typename edge_t, bool store_transposed, bool dynamic>
class graph_t<vertex_t, edge_t, store_transposed, false, dynamic>
  : public detail::graph_base_t<vertex_t, edge_t> {
 public:
  using vertex_type                           = vertex_t;
  using edge_type                             = edge_t;
  static constexpr bool is_storage_transposed = store_transposed;
  static constexpr bool is_multi_gpu          = false;
  static constexpr bool is_dynamic            = dynamic;

  graph_t(raft::handle_t const& handle) : detail::graph_base_t<vertex_t, edge_t>(), graph_(handle)
  {
  }

  // allocator and minors must use detail::dynamic_graph_max_elements_per_edge_data_slab, and
  // multi_block_metadata_allocator and multi_block_metadata must use
  // detail::dynamic_graph_max_elements_per_metadata_slab
  graph_t(raft::handle_t const& handle,
          rmm::device_uvector<uint64_t>&& major_metadata,
          cugraph::dynamic::block_allocator_t&& allocator,
          cugraph::dynamic::block_storage_t<vertex_t>&& minors,
          cugraph::dynamic::block_allocator_t&& multi_block_metadata_allocator,
          cugraph::dynamic::block_storage_t<uint64_t>&& multi_block_metadata,
          edge_t number_of_edges,
          detail::graph_meta_t<vertex_t, edge_t, false> meta) requires(dynamic);

  graph_t(raft::handle_t const& handle,
          rmm::device_uvector<edge_t>&& offsets,
          rmm::device_uvector<vertex_t>&& indices,
          detail::graph_meta_t<vertex_t, edge_t, false> meta,
          bool do_expensive_check = false) requires(!dynamic);

  edge_t number_of_edges() const { return this->number_of_edges_; }

  graph_view_t<vertex_t, edge_t, store_transposed, false, true> view() const requires(dynamic)
  {
    return graph_view_t<vertex_t, edge_t, store_transposed, false, true>(
      raft::device_span<uint64_t const>(graph_.major_metadata.data(), graph_.major_metadata.size()),
      graph_.minors.slab_iterator_ptrs(),
      graph_.multi_block_metadata.slab_iterator_ptrs(),
      graph_view_meta_t<vertex_t, edge_t, store_transposed, false>{
        this->number_of_vertices(), this->number_of_edges(), this->properties_, std::nullopt});
  }

  graph_view_t<vertex_t, edge_t, store_transposed, false> view() const requires(!dynamic)
  {
    return graph_view_t<vertex_t, edge_t, store_transposed, false>(
      raft::device_span<edge_t const>(graph_.offsets.data(), graph_.offsets.size()),
      raft::device_span<vertex_t const>(graph_.indices.data(), graph_.indices.size()),
      graph_view_meta_t<vertex_t, edge_t, store_transposed, false>{this->number_of_vertices(),
                                                                   this->number_of_edges(),
                                                                   this->properties_,
                                                                   graph_.segment_offsets});
  }

 private:
  std::conditional_t<dynamic,
                     detail::dynamic_graph_t<vertex_t, edge_t, store_transposed, false>,
                     detail::static_graph_t<vertex_t, edge_t, store_transposed, false>>
    graph_;
};

template <typename T, typename Enable = void>
struct invalid_idx;

template <typename T>
struct invalid_idx<
  T,
  typename std::enable_if_t<std::is_integral<T>::value && std::is_signed<T>::value>>
  : std::integral_constant<T, -1> {};

template <typename T>
struct invalid_idx<
  T,
  typename std::enable_if_t<std::is_integral<T>::value && std::is_unsigned<T>::value>>
  : std::integral_constant<T, std::numeric_limits<T>::max()> {};

template <typename vertex_t>
struct invalid_vertex_id : invalid_idx<vertex_t> {};

template <typename vertex_t>
inline constexpr vertex_t invalid_vertex_id_v = invalid_vertex_id<vertex_t>::value;

template <typename edge_t>
struct invalid_edge_id : invalid_idx<edge_t> {};

template <typename edge_t>
inline constexpr edge_t invalid_edge_id_v = invalid_edge_id<edge_t>::value;

template <typename component_t>
struct invalid_component_id : invalid_idx<component_t> {};

template <typename component_t>
inline constexpr component_t invalid_component_id_v = invalid_component_id<component_t>::value;

template <typename vertex_t>
__host__ __device__ std::enable_if_t<std::is_signed<vertex_t>::value, bool> is_valid_vertex(
  vertex_t num_vertices, vertex_t v)
{
  return (v >= 0) && (v < num_vertices);
}

template <typename vertex_t>
__host__ __device__ std::enable_if_t<std::is_unsigned<vertex_t>::value, bool> is_valid_vertex(
  vertex_t num_vertices, vertex_t v)
{
  return v < num_vertices;
}

}  // namespace CUGRAPH_EXPORT cugraph

/**
 * @}
 */
