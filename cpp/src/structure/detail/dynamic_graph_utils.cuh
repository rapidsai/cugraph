/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cugraph/arithmetic_variant_types.hpp>
#include <cugraph/dynamic/allocator/block_allocator.hpp>
#include <cugraph/dynamic/allocator/block_storage.hpp>
#include <cugraph/edge_property.hpp>
#include <cugraph/graph.hpp>
#include <cugraph/large_buffer_manager.hpp>
#include <cugraph/utilities/error.hpp>
#include <cugraph/utilities/thrust_wrappers/fill.hpp>
#include <cugraph/utilities/thrust_wrappers/sequence.hpp>

#include <raft/core/device_span.hpp>
#include <raft/core/handle.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <cuda/functional>
#include <cuda/std/bit>
#include <cuda/std/iterator>
#include <cuda/std/tuple>
#include <thrust/binary_search.h>
#include <thrust/execution_policy.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/sort.h>
#include <thrust/tabulate.h>
#include <thrust/transform.h>

#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <tuple>
#include <vector>

namespace cugraph {
namespace detail {

// returns the bin, the slab ID, and the offset (within the slab) of the first element of the block
// addressed by an adjacency metadata word
__host__ __device__ inline cuda::std::tuple<size_t, size_t, size_t> decode_block_location(
  uint64_t word)
{
  auto bin         = static_cast<size_t>((word >> adjacency_metadata_word::cap_log_shift) &
                                 adjacency_metadata_word::cap_log_mask);
  auto slab_id     = static_cast<size_t>(word & adjacency_metadata_word::slab_id_mask);
  auto block_field = static_cast<size_t>((word >> adjacency_metadata_word::block_field_shift) &
                                         adjacency_metadata_word::block_field_mask);
  auto block_id    = block_field >> bin;
  auto offset      = block_id << bin;
  return cuda::std::make_tuple(bin, slab_id, offset);
}

// returns the number of elements used in the block addressed by an adjacency metadata word
__host__ __device__ inline size_t decode_block_size(uint64_t word)
{
  auto bin         = static_cast<size_t>((word >> adjacency_metadata_word::cap_log_shift) &
                                 adjacency_metadata_word::cap_log_mask);
  auto block_field = static_cast<size_t>((word >> adjacency_metadata_word::block_field_shift) &
                                         adjacency_metadata_word::block_field_mask);
  return (block_field & ((size_t{1} << bin) - 1)) + 1;
}

__host__ __device__ inline uint64_t encode_adjacency_metadata_word(
  uint64_t tag, dynamic::block_location_t const& block, size_t size)
{
  return tag | (uint64_t{block.bin} << adjacency_metadata_word::cap_log_shift) |
         (((uint64_t{block.block_index} << block.bin) | (size - 1))
          << adjacency_metadata_word::block_field_shift) |
         uint64_t{block.slab_id};
}

// returns the bin, the slab ID, and the offset (within the slab) of the neighbor slot of the e'th
// edge in compressed sparse order (valid only for the adjacency built by build_dynamic_adjacency,
// which fills every neighbor block of a multi-block list but the last)
template <typename vertex_t, typename edge_t>
struct compressed_edge_to_neighbor_slot_t {
  raft::device_span<edge_t const> offsets{};
  uint64_t const* major_metadata{};
  raft::device_span<uint64_t* const* const> multi_block_metadata_ptrs{};

  __device__ cuda::std::tuple<size_t, size_t, size_t> operator()(edge_t e) const
  {
    auto major = static_cast<vertex_t>(
      cuda::std::distance(offsets.begin() + 1,
                          thrust::upper_bound(thrust::seq, offsets.begin() + 1, offsets.end(), e)));
    auto word   = major_metadata[major];
    auto offset = static_cast<size_t>(e - offsets[major]);
    if ((word & adjacency_metadata_word::tag_mask) == adjacency_metadata_word::multi_block_tag) {
      auto [bin, slab_id, first] = decode_block_location(word);
      word =
        multi_block_metadata_ptrs[bin][slab_id]
                                 [first + (offset >> adjacency_metadata_word::block_field_bits)];
      offset = offset & adjacency_metadata_word::block_field_mask;
    }
    auto [bin, slab_id, first] = decode_block_location(word);
    return cuda::std::make_tuple(bin, slab_id, first + offset);
  }
};

// values are in compressed sparse order, and minor_slabs lists the (bin, slab ID) of every minors
// slab in allocation order
template <typename vertex_t, typename edge_t, typename T>
edge_property_t<edge_t, T, true> build_dynamic_edge_property(
  raft::handle_t const& handle,
  rmm::device_uvector<T>&& values,
  std::vector<std::tuple<size_t, size_t>> const& minor_slabs,
  compressed_edge_to_neighbor_slot_t<vertex_t, edge_t> to_neighbor_slot,
  std::optional<large_buffer_type_t> large_edge_buffer_type)
{
  dynamic::block_storage_t<T> storage(
    dynamic_graph_max_elements_per_edge_data_slab, handle.get_stream(), large_edge_buffer_type);
  for (auto [bin, slab_id] : minor_slabs) {
    storage.allocate_slab(bin, slab_id, handle.get_stream());
  }
  thrust::for_each(handle.get_thrust_policy(),
                   thrust::make_counting_iterator(edge_t{0}),
                   thrust::make_counting_iterator(static_cast<edge_t>(values.size())),
                   [values     = raft::device_span<T const>(values.data(), values.size()),
                    value_ptrs = storage.slab_iterator_ptrs(),
                    to_neighbor_slot] __device__(edge_t e) {
                     auto [bin, slab_id, offset]      = to_neighbor_slot(e);
                     value_ptrs[bin][slab_id][offset] = values[e];
                   });
  values.resize(0, handle.get_stream());
  values.shrink_to_fit(handle.get_stream());

  return edge_property_t<edge_t, T, true>(handle, std::move(storage));
}

/**
 * @brief Build dynamic adjacency storage from compressed sparse (CSR or CSC) offsets and indices.
 *
 * @param edge_properties Edge property values in the order of @p indices.
 * @param large_vertex_buffer_type Large buffer type for the per-vertex vectors (temporaries and the
 * adjacency metadata words); std::nullopt uses the current device resource.
 * @param large_edge_buffer_type Large buffer type for the minors and edge property slabs;
 * std::nullopt uses the current device resource.
 * @return Tuple of one 8-byte adjacency metadata word per major, the block allocator and the block
 * storage holding the minors, the block allocator and the block storage holding the multi-block
 * metadata words of the multi-block neighbor lists, and one dynamic edge property per element of
 * @p edge_properties (in the same order). Neighbor lists keep the order in @p indices.
 */
template <typename vertex_t, typename edge_t>
std::tuple<rmm::device_uvector<uint64_t>,
           dynamic::block_allocator_t,
           dynamic::block_storage_t<vertex_t>,
           dynamic::block_allocator_t,
           dynamic::block_storage_t<uint64_t>,
           std::vector<edge_arithmetic_property_t<edge_t, true>>>
build_dynamic_adjacency(raft::handle_t const& handle,
                        rmm::device_uvector<edge_t>&& offsets,
                        rmm::device_uvector<vertex_t>&& indices,
                        std::vector<arithmetic_device_uvector_t>&& edge_properties,
                        std::optional<large_buffer_type_t> large_vertex_buffer_type,
                        std::optional<large_buffer_type_t> large_edge_buffer_type)
{
  for (auto& edge_property : edge_properties) {
    CUGRAPH_EXPECTS(
      variant_type_dispatch(edge_property, [](auto& values) { return values.size(); }) ==
        indices.size(),
      "Invalid input argument: edge property size does not match the number of edges.");
  }
  constexpr size_t max_block_size = dynamic_graph_max_elements_per_edge_data_slab;
  constexpr auto multi_block_bin  = static_cast<uint8_t>(adjacency_metadata_word::max_bin + 1);
  constexpr uint8_t invalid_bin   = std::numeric_limits<uint8_t>::max();

  auto num_vertices = static_cast<vertex_t>(offsets.size() - 1);

  auto bins = large_vertex_buffer_type
                ? large_buffer_manager::allocate_memory_buffer<uint8_t>(num_vertices,
                                                                        handle.get_stream())
                : rmm::device_uvector<uint8_t>(num_vertices, handle.get_stream());
  thrust::tabulate(handle.get_thrust_policy(),
                   bins.begin(),
                   bins.end(),
                   cuda::proclaim_return_type<uint8_t>(
                     [offsets = raft::device_span<edge_t const>(
                        offsets.data(), offsets.size())] __device__(vertex_t major) {
                       auto degree = static_cast<size_t>(offsets[major + 1] - offsets[major]);
                       if (degree == 0) { return invalid_bin; }
                       if (degree > max_block_size) { return multi_block_bin; }
                       return static_cast<uint8_t>(cuda::std::bit_width(degree - 1));
                     }));

  auto majors = large_vertex_buffer_type
                  ? large_buffer_manager::allocate_memory_buffer<vertex_t>(num_vertices,
                                                                           handle.get_stream())
                  : rmm::device_uvector<vertex_t>(num_vertices, handle.get_stream());
  cugraph::sequence(handle.get_thrust_policy(), majors.begin(), majors.end(), vertex_t{0});
  thrust::sort_by_key(handle.get_thrust_policy(), bins.begin(), bins.end(), majors.begin());

  // majors in bin k (k <= max_bin) or with multi_block_bin (k = multi_block_bin) are in
  // [h_bin_offsets[k], h_bin_offsets[k + 1]), and degree 0 majors are in
  // [h_bin_offsets.back(), num_vertices)
  std::vector<vertex_t> h_bin_offsets(multi_block_bin + 2);
  {
    rmm::device_uvector<vertex_t> d_bin_offsets(h_bin_offsets.size(), handle.get_stream());
    thrust::lower_bound(handle.get_thrust_policy(),
                        bins.begin(),
                        bins.end(),
                        thrust::make_counting_iterator(uint8_t{0}),
                        thrust::make_counting_iterator(static_cast<uint8_t>(h_bin_offsets.size())),
                        d_bin_offsets.begin());
    raft::update_host(
      h_bin_offsets.data(), d_bin_offsets.data(), d_bin_offsets.size(), handle.get_stream());
    handle.sync_stream();
  }
  bins.resize(0, handle.get_stream());
  bins.shrink_to_fit(handle.get_stream());
  majors.resize(h_bin_offsets.back(), handle.get_stream());

  // multi-block majors are in [multi_block_first, majors.size())
  auto multi_block_first      = static_cast<size_t>(h_bin_offsets[multi_block_bin]);
  auto num_multi_block_majors = majors.size() - multi_block_first;

  std::vector<edge_t> h_multi_block_degrees(num_multi_block_majors);
  if (num_multi_block_majors > 0) {
    rmm::device_uvector<edge_t> d_multi_block_degrees(num_multi_block_majors, handle.get_stream());
    thrust::transform(
      handle.get_thrust_policy(),
      majors.begin() + multi_block_first,
      majors.end(),
      d_multi_block_degrees.begin(),
      cuda::proclaim_return_type<edge_t>(
        [offsets = raft::device_span<edge_t const>(offsets.data(), offsets.size())] __device__(
          vertex_t major) { return offsets[major + 1] - offsets[major]; }));
    raft::update_host(h_multi_block_degrees.data(),
                      d_multi_block_degrees.data(),
                      d_multi_block_degrees.size(),
                      handle.get_stream());
    handle.sync_stream();
  }

  dynamic::block_allocator_t allocator(dynamic_graph_max_elements_per_edge_data_slab);
  dynamic::block_storage_t<vertex_t> minors(
    dynamic_graph_max_elements_per_edge_data_slab, handle.get_stream(), large_edge_buffer_type);
  dynamic::block_allocator_t multi_block_metadata_allocator(
    dynamic_graph_max_elements_per_metadata_slab);
  dynamic::block_storage_t<uint64_t> multi_block_metadata(
    dynamic_graph_max_elements_per_metadata_slab, handle.get_stream());

  // (bin, slab ID) of every allocated minors slab, in allocation order
  std::vector<std::tuple<size_t, size_t>> h_minor_slabs{};
  auto allocate_neighbor_block_runs = [&handle, &allocator, &minors, &h_minor_slabs](
                                        size_t block_size, size_t count) {
    auto [runs, slab_ids] = allocator.allocate_runs(block_size, count);
    auto bin              = static_cast<size_t>(std::bit_width(block_size) - 1);
    for (auto slab_id : slab_ids) {
      minors.allocate_slab(bin, slab_id, handle.get_stream());
      h_minor_slabs.emplace_back(bin, slab_id);
    }
    return std::move(runs);
  };

  // the majors in [h_run_offsets[i], h_run_offsets[i + 1]) are assigned the consecutive blocks of
  // h_runs[i]; a single-block major's block stores its neighbors, and a multi-block major's block
  // stores its multi-block metadata words
  std::vector<dynamic::block_location_run_t> h_runs{};
  std::vector<size_t> h_run_offsets{0};
  for (size_t bin = 0; bin <= adjacency_metadata_word::max_bin; ++bin) {
    auto count = static_cast<size_t>(h_bin_offsets[bin + 1] - h_bin_offsets[bin]);
    if (count == 0) { continue; }
    for (auto const& run : allocate_neighbor_block_runs(size_t{1} << bin, count)) {
      h_runs.push_back(run);
      h_run_offsets.push_back(h_run_offsets.back() + run.num_blocks);
    }
  }

  // multi-block metadata words of the i'th multi-block major are in
  // [h_multi_block_metadata_offsets[i], h_multi_block_metadata_offsets[i + 1])
  std::vector<size_t> h_multi_block_metadata_offsets{0};
  for (size_t i = 0; i < num_multi_block_majors; ++i) {
    auto degree     = static_cast<size_t>(h_multi_block_degrees[i]);
    auto num_blocks = (degree + max_block_size - 1) / max_block_size;
    CUGRAPH_EXPECTS(num_blocks <= dynamic_graph_max_elements_per_metadata_slab,
                    "Invalid input argument: a local degree exceeds "
                    "dynamic_graph_max_elements_per_edge_data_slab * "
                    "dynamic_graph_max_elements_per_metadata_slab.");

    auto [metadata_block, metadata_slab_id] =
      multi_block_metadata_allocator.allocate(std::bit_ceil(num_blocks));
    if (metadata_slab_id) {
      multi_block_metadata.allocate_slab(
        metadata_block.bin, *metadata_slab_id, handle.get_stream());
    }
    h_runs.push_back(dynamic::block_location_run_t{
      metadata_block.bin, metadata_block.slab_id, metadata_block.block_index, size_t{1}});
    h_run_offsets.push_back(h_run_offsets.back() + 1);
    h_multi_block_metadata_offsets.push_back(h_multi_block_metadata_offsets.back() + num_blocks);
  }

  // the j'th multi-block metadata word addresses h_multi_block_neighbor_blocks[j]
  std::vector<dynamic::block_location_t> h_multi_block_neighbor_blocks{};
  h_multi_block_neighbor_blocks.reserve(h_multi_block_metadata_offsets.back());
  if (h_multi_block_metadata_offsets.back() > 0) {
    for (auto const& run :
         allocate_neighbor_block_runs(max_block_size, h_multi_block_metadata_offsets.back())) {
      for (size_t k = 0; k < run.num_blocks; ++k) {
        h_multi_block_neighbor_blocks.push_back(
          dynamic::block_location_t{run.bin, run.slab_id, run.first_block_index + k});
      }
    }
  }

  auto major_metadata = large_vertex_buffer_type
                          ? large_buffer_manager::allocate_memory_buffer<uint64_t>(
                              num_vertices, handle.get_stream())
                          : rmm::device_uvector<uint64_t>(num_vertices, handle.get_stream());
  cugraph::fill(handle.get_thrust_policy(),
                major_metadata.begin(),
                major_metadata.end(),
                adjacency_metadata_word::empty_word);

  if (majors.size() > 0) {
    rmm::device_uvector<dynamic::block_location_run_t> runs(h_runs.size(), handle.get_stream());
    rmm::device_uvector<size_t> run_offsets(h_run_offsets.size(), handle.get_stream());
    raft::update_device(runs.data(), h_runs.data(), h_runs.size(), handle.get_stream());
    raft::update_device(
      run_offsets.data(), h_run_offsets.data(), h_run_offsets.size(), handle.get_stream());
    thrust::for_each(
      handle.get_thrust_policy(),
      thrust::make_counting_iterator(size_t{0}),
      thrust::make_counting_iterator(majors.size()),
      [offsets = raft::device_span<edge_t const>(offsets.data(), offsets.size()),
       majors  = raft::device_span<vertex_t const>(majors.data(), majors.size()),
       runs    = raft::device_span<dynamic::block_location_run_t const>(runs.data(), runs.size()),
       run_offsets    = raft::device_span<size_t const>(run_offsets.data(), run_offsets.size()),
       major_metadata = major_metadata.data(),
       multi_block_first] __device__(size_t i) {
        auto run_idx = static_cast<size_t>(cuda::std::distance(
          run_offsets.begin() + 1,
          thrust::upper_bound(thrust::seq, run_offsets.begin() + 1, run_offsets.end(), i)));
        auto run     = runs[run_idx];
        auto block   = dynamic::block_location_t{
          run.bin, run.slab_id, run.first_block_index + (i - run_offsets[run_idx])};
        auto major  = majors[i];
        auto degree = static_cast<size_t>(offsets[major + 1] - offsets[major]);
        major_metadata[major] =
          (i < multi_block_first)
            ? encode_adjacency_metadata_word(
                adjacency_metadata_word::single_block_tag, block, degree)
            : encode_adjacency_metadata_word(adjacency_metadata_word::multi_block_tag,
                                             block,
                                             (degree + max_block_size - 1) / max_block_size);
      });
  }

  if (h_multi_block_neighbor_blocks.size() > 0) {
    rmm::device_uvector<size_t> multi_block_metadata_offsets(h_multi_block_metadata_offsets.size(),
                                                             handle.get_stream());
    rmm::device_uvector<dynamic::block_location_t> multi_block_neighbor_blocks(
      h_multi_block_neighbor_blocks.size(), handle.get_stream());
    raft::update_device(multi_block_metadata_offsets.data(),
                        h_multi_block_metadata_offsets.data(),
                        h_multi_block_metadata_offsets.size(),
                        handle.get_stream());
    raft::update_device(multi_block_neighbor_blocks.data(),
                        h_multi_block_neighbor_blocks.data(),
                        h_multi_block_neighbor_blocks.size(),
                        handle.get_stream());
    thrust::for_each(
      handle.get_thrust_policy(),
      thrust::make_counting_iterator(size_t{0}),
      thrust::make_counting_iterator(multi_block_neighbor_blocks.size()),
      [offsets            = raft::device_span<edge_t const>(offsets.data(), offsets.size()),
       multi_block_majors = raft::device_span<vertex_t const>(majors.data() + multi_block_first,
                                                              num_multi_block_majors),
       major_metadata     = major_metadata.data(),
       multi_block_metadata_offsets = raft::device_span<size_t const>(
         multi_block_metadata_offsets.data(), multi_block_metadata_offsets.size()),
       multi_block_neighbor_blocks = raft::device_span<dynamic::block_location_t const>(
         multi_block_neighbor_blocks.data(), multi_block_neighbor_blocks.size()),
       multi_block_metadata_ptrs = multi_block_metadata.slab_iterator_ptrs()] __device__(size_t j) {
        auto multi_block_idx = static_cast<size_t>(
          cuda::std::distance(multi_block_metadata_offsets.begin() + 1,
                              thrust::upper_bound(thrust::seq,
                                                  multi_block_metadata_offsets.begin() + 1,
                                                  multi_block_metadata_offsets.end(),
                                                  j)));
        auto k                     = j - multi_block_metadata_offsets[multi_block_idx];
        auto major                 = multi_block_majors[multi_block_idx];
        auto degree                = static_cast<size_t>(offsets[major + 1] - offsets[major]);
        auto remaining             = degree - k * max_block_size;
        auto size                  = (remaining < max_block_size) ? remaining : max_block_size;
        auto [bin, slab_id, first] = decode_block_location(major_metadata[major]);
        multi_block_metadata_ptrs[bin][slab_id][first + k] = encode_adjacency_metadata_word(
          adjacency_metadata_word::single_block_tag, multi_block_neighbor_blocks[j], size);
      });
  }
  majors.resize(0, handle.get_stream());
  majors.shrink_to_fit(handle.get_stream());

  auto num_edges = static_cast<edge_t>(indices.size());
  compressed_edge_to_neighbor_slot_t<vertex_t, edge_t> to_neighbor_slot{
    raft::device_span<edge_t const>(offsets.data(), offsets.size()),
    major_metadata.data(),
    multi_block_metadata.slab_iterator_ptrs()};

  thrust::for_each(handle.get_thrust_policy(),
                   thrust::make_counting_iterator(edge_t{0}),
                   thrust::make_counting_iterator(num_edges),
                   [indices    = raft::device_span<vertex_t const>(indices.data(), indices.size()),
                    minor_ptrs = minors.slab_iterator_ptrs(),
                    to_neighbor_slot] __device__(edge_t e) {
                     auto [bin, slab_id, offset]      = to_neighbor_slot(e);
                     minor_ptrs[bin][slab_id][offset] = indices[e];
                   });
  indices.resize(0, handle.get_stream());
  indices.shrink_to_fit(handle.get_stream());

  std::vector<edge_arithmetic_property_t<edge_t, true>> dynamic_edge_properties{};
  dynamic_edge_properties.reserve(edge_properties.size());
  for (auto& edge_property : edge_properties) {
    variant_type_dispatch(
      edge_property,
      [&handle,
       &h_minor_slabs,
       &dynamic_edge_properties,
       to_neighbor_slot,
       large_edge_buffer_type](auto& values) {
        dynamic_edge_properties.push_back(build_dynamic_edge_property(
          handle, std::move(values), h_minor_slabs, to_neighbor_slot, large_edge_buffer_type));
      });
  }
  offsets.resize(0, handle.get_stream());
  offsets.shrink_to_fit(handle.get_stream());

  return std::make_tuple(std::move(major_metadata),
                         std::move(allocator),
                         std::move(minors),
                         std::move(multi_block_metadata_allocator),
                         std::move(multi_block_metadata),
                         std::move(dynamic_edge_properties));
}

}  // namespace detail
}  // namespace cugraph
