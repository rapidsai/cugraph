/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "structure/detail/dynamic_graph_utils.cuh"

#include <cugraph/arithmetic_variant_types.hpp>
#include <cugraph/detail/decompress_edge_partition.cuh>
#include <cugraph/graph_functions.hpp>
#include <cugraph/graph_view.hpp>
#include <cugraph/large_buffer_manager.hpp>
#include <cugraph/partition_manager.hpp>
#include <cugraph/utilities/error.hpp>
#include <cugraph/utilities/graph_partition_utils.cuh>
#include <cugraph/utilities/mask_utils.cuh>
#include <cugraph/utilities/thrust_wrappers/scan.hpp>
#include <cugraph/utilities/thrust_wrappers/sequence.hpp>

#include <raft/core/handle.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/std/functional>
#include <cuda/std/iterator>
#include <cuda/std/tuple>
#include <thrust/binary_search.h>
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/gather.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/sort.h>
#include <thrust/tabulate.h>

#include <algorithm>
#include <numeric>
#include <optional>
#include <tuple>
#include <type_traits>
#include <vector>

namespace cugraph {

namespace {

// returns the major and the neighbor slot (the bin, the slab ID, and the offset within the slab) of
// the e'th decompressed edge
template <typename vertex_t, typename edge_t>
struct decompressed_edge_to_neighbor_slot_t {
  raft::device_span<uint64_t const> major_metadata{};
  raft::device_span<edge_t const> edge_offsets{};
  raft::device_span<vertex_t const> multi_block_majors{};
  raft::device_span<size_t const> block_word_offsets{};
  raft::device_span<edge_t const> block_edge_offsets{};
  raft::device_span<uint64_t* const* const> multi_block_metadata_slab_iterators{};

  __device__ cuda::std::tuple<vertex_t, cuda::std::tuple<size_t, size_t, size_t>> operator()(
    size_t e) const
  {
    auto major = static_cast<vertex_t>(cuda::std::distance(
      edge_offsets.begin() + 1,
      thrust::upper_bound(
        thrust::seq, edge_offsets.begin() + 1, edge_offsets.end(), static_cast<edge_t>(e))));
    auto k     = static_cast<edge_t>(e) - edge_offsets[major];
    auto word  = major_metadata[major];
    if ((word & detail::adjacency_metadata_word::tag_mask) ==
        detail::adjacency_metadata_word::single_block_tag) {
      auto [bin, slab_id, offset] = detail::decode_block_location(word);
      return cuda::std::make_tuple(
        major, cuda::std::make_tuple(bin, slab_id, offset + static_cast<size_t>(k)));
    } else {
      auto i     = static_cast<size_t>(cuda::std::distance(
        multi_block_majors.begin(),
        thrust::lower_bound(
          thrust::seq, multi_block_majors.begin(), multi_block_majors.end(), major)));
      auto first = block_edge_offsets.begin() + block_word_offsets[i];
      auto last  = block_edge_offsets.begin() + block_word_offsets[i + 1];
      auto pos   = *first + k;
      auto j     = static_cast<size_t>(
        cuda::std::distance(first + 1, thrust::upper_bound(thrust::seq, first + 1, last + 1, pos)));
      auto [bin, slab_id, offset]                   = detail::decode_block_location(word);
      auto [block_bin, block_slab_id, block_offset] = detail::decode_block_location(
        multi_block_metadata_slab_iterators[bin][slab_id][offset + j]);
      return cuda::std::make_tuple(
        major,
        cuda::std::make_tuple(
          block_bin, block_slab_id, block_offset + static_cast<size_t>(pos - first[j])));
    }
  }
};

template <typename vertex_t, typename edge_t, typename T>
rmm::device_uvector<T> gather_dynamic_edge_property(
  raft::handle_t const& handle,
  edge_property_view_t<edge_t, T const*, T, true> const& edge_property_view,
  decompressed_edge_to_neighbor_slot_t<vertex_t, edge_t> to_neighbor_slot,
  size_t num_edges,
  std::optional<large_buffer_type_t> large_buffer_type)
{
  auto values = large_buffer_type
                  ? large_buffer_manager::allocate_memory_buffer<T>(num_edges, handle.get_stream())
                  : rmm::device_uvector<T>(num_edges, handle.get_stream());
  thrust::tabulate(
    handle.get_thrust_policy(),
    values.begin(),
    values.end(),
    cuda::proclaim_return_type<T>([value_slab_iterators = edge_property_view.slab_value_firsts(),
                                   to_neighbor_slot] __device__(size_t e) {
      auto [major, slot]          = to_neighbor_slot(e);
      auto [bin, slab_id, offset] = slot;
      return value_slab_iterators[bin][slab_id][offset];
    }));
  return values;
}

// dynamic = true
template <typename vertex_t, typename edge_t, bool store_transposed>
std::tuple<rmm::device_uvector<vertex_t>,
           rmm::device_uvector<vertex_t>,
           std::vector<arithmetic_device_uvector_t>>
decompress_to_edgelist_impl(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, false, true> const& graph_view,
  std::vector<edge_arithmetic_property_view_t<edge_t, true>> const& edge_property_views,
  std::optional<vertex_property_view_t<vertex_t, vertex_t const*>> renumber_map,
  std::optional<large_buffer_type_t> large_buffer_type,
  bool do_expensive_check)
{
  CUGRAPH_EXPECTS(!large_buffer_type || cugraph::large_buffer_manager::memory_buffer_initialized(),
                  "Invalid input argument: large memory_buffer is not initialized.");
  CUGRAPH_EXPECTS(!graph_view.has_edge_mask(),
                  "Unimplemented: dynamic graphs do not support edge masks yet.");
  if (do_expensive_check) {
    if ((edge_property_views.size() > 0) && (graph_view.compute_number_of_edges(handle) > 0)) {
      auto minor_slab_iterators = graph_view.minor_slab_iterators();
      std::vector<typename decltype(minor_slab_iterators)::value_type> h_minor_slab_iterators(
        minor_slab_iterators.size());
      raft::update_host(h_minor_slab_iterators.data(),
                        minor_slab_iterators.data(),
                        minor_slab_iterators.size(),
                        handle.get_stream());
      handle.sync_stream();

      for (auto const& edge_property_view : edge_property_views) {
        variant_type_dispatch(
          edge_property_view, [&handle, &h_minor_slab_iterators](auto const& view) {
            auto value_slab_iterators = view.slab_value_firsts();
            CUGRAPH_EXPECTS(value_slab_iterators.size() == h_minor_slab_iterators.size(),
                            "Invalid input argument: edge_property_views should be views of edge "
                            "properties of the graph.");
            std::vector<typename decltype(value_slab_iterators)::value_type> h_value_slab_iterators(
              value_slab_iterators.size());
            raft::update_host(h_value_slab_iterators.data(),
                              value_slab_iterators.data(),
                              value_slab_iterators.size(),
                              handle.get_stream());
            handle.sync_stream();
            for (size_t bin = 0; bin < h_minor_slab_iterators.size(); ++bin) {
              CUGRAPH_EXPECTS(
                (h_minor_slab_iterators[bin] == nullptr) ||
                  (h_value_slab_iterators[bin] != nullptr),
                "Invalid input argument: edge_property_views should have a slab table for every "
                "bin of the graph's minors.");
            }
          });
      }
    }
  }

  auto major_metadata                      = graph_view.local_edge_partition_major_metadata();
  auto minor_slab_iterators                = graph_view.minor_slab_iterators();
  auto multi_block_metadata_slab_iterators = graph_view.multi_block_metadata_slab_iterators();

  auto is_multi_block = cuda::proclaim_return_type<bool>([] __device__(uint64_t word) {
    return (word & detail::adjacency_metadata_word::tag_mask) ==
           detail::adjacency_metadata_word::multi_block_tag;
  });

  // in ascending order
  rmm::device_uvector<vertex_t> multi_block_majors(
    thrust::count_if(
      handle.get_thrust_policy(), major_metadata.begin(), major_metadata.end(), is_multi_block),
    handle.get_stream());
  thrust::copy_if(handle.get_thrust_policy(),
                  thrust::make_counting_iterator(vertex_t{0}),
                  thrust::make_counting_iterator(static_cast<vertex_t>(major_metadata.size())),
                  major_metadata.begin(),
                  multi_block_majors.begin(),
                  is_multi_block);

  // the multi-block metadata words of multi_block_majors[i] are in
  // [block_word_offsets[i], block_word_offsets[i + 1])
  rmm::device_uvector<size_t> block_word_offsets(multi_block_majors.size() + 1,
                                                 handle.get_stream());
  block_word_offsets.set_element_to_zero_async(0, handle.get_stream());
  auto block_word_count_first = cuda::make_transform_iterator(
    multi_block_majors.begin(),
    cuda::proclaim_return_type<size_t>([major_metadata] __device__(vertex_t major) {
      return detail::decode_block_size(major_metadata[major]);
    }));
  cugraph::inclusive_scan(handle.get_thrust_policy(),
                          block_word_count_first,
                          block_word_count_first + multi_block_majors.size(),
                          block_word_offsets.begin() + 1);
  auto num_block_words = block_word_offsets.back_element(handle.get_stream());

  // the neighbors in the block addressed by the j'th multi-block metadata word are in
  // [block_edge_offsets[j], block_edge_offsets[j + 1])
  rmm::device_uvector<edge_t> block_edge_offsets(num_block_words + 1, handle.get_stream());
  block_edge_offsets.set_element_to_zero_async(0, handle.get_stream());
  auto block_size_first = cuda::make_transform_iterator(
    thrust::make_counting_iterator(size_t{0}),
    cuda::proclaim_return_type<edge_t>([major_metadata,
                                        multi_block_majors = raft::device_span<vertex_t const>(
                                          multi_block_majors.data(), multi_block_majors.size()),
                                        block_word_offsets = raft::device_span<size_t const>(
                                          block_word_offsets.data(), block_word_offsets.size()),
                                        multi_block_metadata_slab_iterators] __device__(size_t j) {
      auto i = static_cast<size_t>(cuda::std::distance(
        block_word_offsets.begin() + 1,
        thrust::upper_bound(
          thrust::seq, block_word_offsets.begin() + 1, block_word_offsets.end(), j)));
      auto [bin, slab_id, offset] =
        detail::decode_block_location(major_metadata[multi_block_majors[i]]);
      return static_cast<edge_t>(detail::decode_block_size(
        multi_block_metadata_slab_iterators[bin][slab_id][offset + (j - block_word_offsets[i])]));
    }));
  cugraph::inclusive_scan(handle.get_thrust_policy(),
                          block_size_first,
                          block_size_first + num_block_words,
                          block_edge_offsets.begin() + 1);

  // the neighbors of a major are in [edge_offsets[major], edge_offsets[major + 1])
  rmm::device_uvector<edge_t> edge_offsets(major_metadata.size() + 1, handle.get_stream());
  edge_offsets.set_element_to_zero_async(0, handle.get_stream());
  auto degree_first = cuda::make_transform_iterator(
    thrust::make_counting_iterator(vertex_t{0}),
    cuda::proclaim_return_type<edge_t>(
      [major_metadata,
       multi_block_majors =
         raft::device_span<vertex_t const>(multi_block_majors.data(), multi_block_majors.size()),
       block_word_offsets =
         raft::device_span<size_t const>(block_word_offsets.data(), block_word_offsets.size()),
       block_edge_offsets = raft::device_span<edge_t const>(
         block_edge_offsets.data(), block_edge_offsets.size())] __device__(vertex_t major) {
        auto word = major_metadata[major];
        auto tag  = word & detail::adjacency_metadata_word::tag_mask;
        if (tag == detail::adjacency_metadata_word::empty_tag) {
          return edge_t{0};
        } else if (tag == detail::adjacency_metadata_word::single_block_tag) {
          return static_cast<edge_t>(detail::decode_block_size(word));
        } else {
          auto i = static_cast<size_t>(cuda::std::distance(
            multi_block_majors.begin(),
            thrust::lower_bound(
              thrust::seq, multi_block_majors.begin(), multi_block_majors.end(), major)));
          return block_edge_offsets[block_word_offsets[i + 1]] -
                 block_edge_offsets[block_word_offsets[i]];
        }
      }));
  cugraph::inclusive_scan(handle.get_thrust_policy(),
                          degree_first,
                          degree_first + major_metadata.size(),
                          edge_offsets.begin() + 1);
  auto num_edges = static_cast<size_t>(edge_offsets.back_element(handle.get_stream()));

  auto edgelist_majors =
    large_buffer_type
      ? large_buffer_manager::allocate_memory_buffer<vertex_t>(num_edges, handle.get_stream())
      : rmm::device_uvector<vertex_t>(num_edges, handle.get_stream());
  auto edgelist_minors =
    large_buffer_type
      ? large_buffer_manager::allocate_memory_buffer<vertex_t>(num_edges, handle.get_stream())
      : rmm::device_uvector<vertex_t>(num_edges, handle.get_stream());

  decompressed_edge_to_neighbor_slot_t<vertex_t, edge_t> to_neighbor_slot{
    major_metadata,
    raft::device_span<edge_t const>(edge_offsets.data(), edge_offsets.size()),
    raft::device_span<vertex_t const>(multi_block_majors.data(), multi_block_majors.size()),
    raft::device_span<size_t const>(block_word_offsets.data(), block_word_offsets.size()),
    raft::device_span<edge_t const>(block_edge_offsets.data(), block_edge_offsets.size()),
    multi_block_metadata_slab_iterators};

  thrust::tabulate(handle.get_thrust_policy(),
                   thrust::make_zip_iterator(edgelist_majors.begin(), edgelist_minors.begin()),
                   thrust::make_zip_iterator(edgelist_majors.end(), edgelist_minors.end()),
                   cuda::proclaim_return_type<cuda::std::tuple<vertex_t, vertex_t>>(
                     [minor_slab_iterators, to_neighbor_slot] __device__(size_t e) {
                       auto [major, slot]          = to_neighbor_slot(e);
                       auto [bin, slab_id, offset] = slot;
                       return cuda::std::make_tuple(major,
                                                    minor_slab_iterators[bin][slab_id][offset]);
                     }));

  std::vector<arithmetic_device_uvector_t> edgelist_edge_properties{};
  edgelist_edge_properties.reserve(edge_property_views.size());
  for (auto const& edge_property_view : edge_property_views) {
    variant_type_dispatch(edge_property_view, [&](auto const& view) {
      edgelist_edge_properties.push_back(
        gather_dynamic_edge_property(handle, view, to_neighbor_slot, num_edges, large_buffer_type));
    });
  }

  auto& edgelist_srcs = store_transposed ? edgelist_minors : edgelist_majors;
  auto& edgelist_dsts = store_transposed ? edgelist_majors : edgelist_minors;

  if (renumber_map) {
    std::tie(edgelist_srcs, edgelist_dsts) = unrenumber_local_int_edges(
      handle, graph_view, std::move(edgelist_srcs), std::move(edgelist_dsts), *renumber_map);
  }

  return std::make_tuple(
    std::move(edgelist_srcs), std::move(edgelist_dsts), std::move(edgelist_edge_properties));
}

// dynamic = false
template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
std::tuple<rmm::device_uvector<vertex_t>,
           rmm::device_uvector<vertex_t>,
           std::vector<arithmetic_device_uvector_t>>
decompress_to_edgelist_impl(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  std::vector<edge_arithmetic_property_view_t<edge_t>> const& edge_property_views,
  std::optional<vertex_property_view_t<vertex_t, vertex_t const*>> renumber_map,
  std::optional<large_buffer_type_t> large_buffer_type,
  bool do_expensive_check)
{
  CUGRAPH_EXPECTS(!large_buffer_type || cugraph::large_buffer_manager::memory_buffer_initialized(),
                  "Invalid input argument: large memory_buffer is not initialized.");

  if (do_expensive_check) { /* currently, nothing to do */
  }

  std::vector<size_t> edgelist_edge_counts(graph_view.number_of_local_edge_partitions(), size_t{0});
  for (size_t i = 0; i < edgelist_edge_counts.size(); ++i) {
    edgelist_edge_counts[i] = graph_view.local_edge_partition_view(i).number_of_edges();
    if (graph_view.has_edge_mask()) {
      edgelist_edge_counts[i] = count_set_bits(handle.get_thrust_policy(),
                                               graph_view.edge_mask_view()->value_firsts()[i],
                                               edgelist_edge_counts[i]);
    }
  }
  std::vector<size_t> edgelist_partition_offsets(edgelist_edge_counts.size() + 1, size_t{0});
  std::inclusive_scan(edgelist_edge_counts.begin(),
                      edgelist_edge_counts.end(),
                      edgelist_partition_offsets.begin() + 1);

  auto edgelist_majors =
    large_buffer_type
      ? large_buffer_manager::allocate_memory_buffer<vertex_t>(edgelist_partition_offsets.back(),
                                                               handle.get_stream())
      : rmm::device_uvector<vertex_t>(edgelist_partition_offsets.back(), handle.get_stream());
  auto edgelist_minors =
    large_buffer_type
      ? large_buffer_manager::allocate_memory_buffer<vertex_t>(edgelist_partition_offsets.back(),
                                                               handle.get_stream())
      : rmm::device_uvector<vertex_t>(edgelist_partition_offsets.back(), handle.get_stream());
  std::vector<arithmetic_device_uvector_t> edgelist_edge_properties{};
  edgelist_edge_properties.reserve(edge_property_views.size());
  for (auto view : edge_property_views) {
    edgelist_edge_properties.push_back(variant_type_dispatch(view, [&](auto& v) {
      using T = typename std::remove_reference_t<decltype(v)>::value_type;
      return arithmetic_device_uvector_t(
        large_buffer_type
          ? large_buffer_manager::allocate_memory_buffer<T>(edgelist_partition_offsets.back(),
                                                            handle.get_stream())
          : rmm::device_uvector<T>(edgelist_partition_offsets.back(), handle.get_stream()));
    }));
  }

  for (size_t i = 0; i < edgelist_edge_counts.size(); ++i) {
    auto edge_partition = edge_partition_device_view_t<vertex_t, edge_t, multi_gpu>(
      graph_view.local_edge_partition_view(i));
    auto edge_partition_mask_view =
      graph_view.has_edge_mask()
        ? std::make_optional<
            detail::edge_partition_edge_property_device_view_t<edge_t, uint32_t const*, bool>>(
            *(graph_view.edge_mask_view()), i)
        : std::nullopt;
    auto copy_edge_values = [&handle, &edge_partition, &edge_partition_mask_view](
                              auto input_first, auto output_first) {
      if (edge_partition_mask_view) {
        cugraph::copy_if_mask_set(handle,
                                  input_first,
                                  input_first + edge_partition.number_of_edges(),
                                  edge_partition_mask_view->value_first(),
                                  output_first);
      } else {
        thrust::copy(handle.get_thrust_policy(),
                     input_first,
                     input_first + edge_partition.number_of_edges(),
                     output_first);
      }
    };

    detail::decompress_edge_partition_to_fill_edgelist_majors(
      handle,
      edge_partition,
      edge_partition_mask_view,
      raft::device_span<vertex_t>(edgelist_majors.data() + edgelist_partition_offsets[i],
                                  edgelist_edge_counts[i]),
      graph_view.local_edge_partition_segment_offsets(i));
    copy_edge_values(edge_partition.indices(),
                     edgelist_minors.begin() + edgelist_partition_offsets[i]);
    for (size_t j = 0; j < edge_property_views.size(); ++j) {
      auto view = edge_property_views[j];
      variant_type_dispatch(view, [&](auto& v) {
        using T = typename std::remove_reference_t<decltype(v)>::value_type;
        copy_edge_values(v.value_firsts()[i],
                         std::get<rmm::device_uvector<T>>(edgelist_edge_properties[j]).begin() +
                           edgelist_partition_offsets[i]);
      });
    }
  }

  auto& edgelist_srcs = store_transposed ? edgelist_minors : edgelist_majors;
  auto& edgelist_dsts = store_transposed ? edgelist_majors : edgelist_minors;

  if (renumber_map) {
    if constexpr (multi_gpu) {
      auto& major_comm = handle.get_subcomm(cugraph::partition_manager::major_comm_name());
      auto const major_comm_rank = major_comm.get_rank();
      auto const major_comm_size = major_comm.get_size();
      auto& minor_comm = handle.get_subcomm(cugraph::partition_manager::minor_comm_name());
      auto const minor_comm_rank = minor_comm.get_rank();
      auto const minor_comm_size = minor_comm.get_size();

      std::vector<vertex_t> h_thresholds(major_comm_size - 1, vertex_t{0});
      for (int i = 0; i < major_comm_size - 1; ++i) {
        auto minor_range_vertex_partition_id =
          detail::compute_local_edge_partition_minor_range_vertex_partition_id_t{
            major_comm_size, minor_comm_size, major_comm_rank, minor_comm_rank}(i);
        h_thresholds[i] = graph_view.vertex_partition_range_last(minor_range_vertex_partition_id);
      }
      rmm::device_uvector<vertex_t> d_thresholds(h_thresholds.size(), handle.get_stream());
      raft::update_device(
        d_thresholds.data(), h_thresholds.data(), h_thresholds.size(), handle.get_stream());

      auto edgelist_intra_partition_segment_offsets =
        std::make_optional<std::vector<std::vector<size_t>>>(
          edgelist_edge_counts.size(), std::vector<size_t>(major_comm_size + 1, size_t{0}));
      for (size_t i = 0; i < edgelist_edge_counts.size(); ++i) {
        auto major_ptr = edgelist_majors.data() + edgelist_partition_offsets[i];
        auto minor_ptr = edgelist_minors.data() + edgelist_partition_offsets[i];

        if (edgelist_edge_properties.empty()) {
          thrust::sort_by_key(
            handle.get_thrust_policy(), minor_ptr, minor_ptr + edgelist_edge_counts[i], major_ptr);
        } else {
          auto positions = large_buffer_type ? large_buffer_manager::allocate_memory_buffer<size_t>(
                                                 edgelist_edge_counts[i], handle.get_stream())
                                             : rmm::device_uvector<size_t>(edgelist_edge_counts[i],
                                                                           handle.get_stream());
          cugraph::sequence(
            handle.get_thrust_policy(), positions.begin(), positions.end(), size_t{0});
          thrust::sort_by_key(handle.get_thrust_policy(),
                              minor_ptr,
                              minor_ptr + edgelist_edge_counts[i],
                              thrust::make_zip_iterator(major_ptr, positions.begin()));
          for (auto& property : edgelist_edge_properties) {
            variant_type_dispatch(property, [&](auto& p) {
              using T  = typename std::remove_reference_t<decltype(p)>::value_type;
              auto tmp = large_buffer_type
                           ? large_buffer_manager::allocate_memory_buffer<T>(positions.size(),
                                                                             handle.get_stream())
                           : rmm::device_uvector<T>(positions.size(), handle.get_stream());
              thrust::gather(handle.get_thrust_policy(),
                             positions.begin(),
                             positions.end(),
                             p.begin() + edgelist_partition_offsets[i],
                             tmp.begin());
              thrust::copy(handle.get_thrust_policy(),
                           tmp.begin(),
                           tmp.end(),
                           p.begin() + edgelist_partition_offsets[i]);
            });
          }
        }

        rmm::device_uvector<size_t> d_segment_offsets(d_thresholds.size(), handle.get_stream());
        thrust::lower_bound(handle.get_thrust_policy(),
                            minor_ptr,
                            minor_ptr + edgelist_edge_counts[i],
                            d_thresholds.begin(),
                            d_thresholds.end(),
                            d_segment_offsets.begin(),
                            cuda::std::less<vertex_t>{});
        (*edgelist_intra_partition_segment_offsets)[i][0]     = size_t{0};
        (*edgelist_intra_partition_segment_offsets)[i].back() = edgelist_edge_counts[i];
        raft::update_host((*edgelist_intra_partition_segment_offsets)[i].data() + 1,
                          d_segment_offsets.data(),
                          d_segment_offsets.size(),
                          handle.get_stream());
        handle.sync_stream();
      }

      std::tie(edgelist_srcs, edgelist_dsts) =
        unrenumber_local_int_edges(handle,
                                   graph_view,
                                   std::move(edgelist_srcs),
                                   std::move(edgelist_dsts),
                                   edgelist_partition_offsets,
                                   *renumber_map,
                                   edgelist_intra_partition_segment_offsets);
    } else {
      std::tie(edgelist_srcs, edgelist_dsts) = unrenumber_local_int_edges(
        handle, graph_view, std::move(edgelist_srcs), std::move(edgelist_dsts), *renumber_map);
    }
  }

  return std::make_tuple(
    std::move(edgelist_srcs), std::move(edgelist_dsts), std::move(edgelist_edge_properties));
}

}  // namespace

template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu, bool dynamic>
std::tuple<rmm::device_uvector<vertex_t>,
           rmm::device_uvector<vertex_t>,
           std::vector<arithmetic_device_uvector_t>>
decompress_to_edgelist(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu, dynamic> const& graph_view,
  std::vector<edge_arithmetic_property_view_t<edge_t, dynamic>> const& edge_property_views,
  std::optional<vertex_property_view_t<vertex_t, vertex_t const*>> renumber_map,
  std::optional<large_buffer_type_t> large_buffer_type,
  bool do_expensive_check)
{
  static_assert(!dynamic || !multi_gpu,
                "Unimplemented: multi-GPU dynamic graphs are not supported yet.");
  return decompress_to_edgelist_impl(
    handle, graph_view, edge_property_views, renumber_map, large_buffer_type, do_expensive_check);
}

template <typename vertex_t,
          typename edge_t,
          typename weight_t,
          typename edge_type_t,
          bool store_transposed,
          bool multi_gpu>
std::tuple<rmm::device_uvector<vertex_t>,
           rmm::device_uvector<vertex_t>,
           std::optional<rmm::device_uvector<weight_t>>,
           std::optional<rmm::device_uvector<edge_t>>,
           std::optional<rmm::device_uvector<edge_type_t>>>
decompress_to_edgelist(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  std::optional<edge_property_view_t<edge_t, weight_t const*>> edge_weight_view,
  std::optional<edge_property_view_t<edge_t, edge_t const*>> edge_id_view,
  std::optional<edge_property_view_t<edge_t, edge_type_t const*>> edge_type_view,
  std::optional<raft::device_span<vertex_t const>> renumber_map,
  std::optional<large_buffer_type_t> large_buffer_type,
  bool do_expensive_check)
{
  std::vector<edge_arithmetic_property_view_t<edge_t>> edge_property_views{};
  if (edge_weight_view) { edge_property_views.push_back(*edge_weight_view); }
  if (edge_id_view) { edge_property_views.push_back(*edge_id_view); }
  if (edge_type_view) { edge_property_views.push_back(*edge_type_view); }

  auto [srcs, dsts, edge_properties] =
    decompress_to_edgelist<vertex_t, edge_t, store_transposed, multi_gpu>(
      handle,
      graph_view,
      edge_property_views,
      renumber_map ? std::make_optional(vertex_property_view_t<vertex_t, vertex_t const*>(
                       renumber_map->data(), static_cast<vertex_t>(renumber_map->size())))
                   : std::nullopt,
      large_buffer_type,
      do_expensive_check);

  size_t j{0};
  auto weights =
    edge_weight_view
      ? std::make_optional(std::move(std::get<rmm::device_uvector<weight_t>>(edge_properties[j++])))
      : std::nullopt;
  auto ids =
    edge_id_view
      ? std::make_optional(std::move(std::get<rmm::device_uvector<edge_t>>(edge_properties[j++])))
      : std::nullopt;
  auto types = edge_type_view ? std::make_optional(std::move(
                                  std::get<rmm::device_uvector<edge_type_t>>(edge_properties[j++])))
                              : std::nullopt;

  return std::make_tuple(
    std::move(srcs), std::move(dsts), std::move(weights), std::move(ids), std::move(types));
}

}  // namespace cugraph
