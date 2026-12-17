/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cugraph/algorithms.hpp>
#include <cugraph/detail/utility_wrappers.hpp>
#include <cugraph/graph_view.hpp>
#include <cugraph/utilities/collect_comm.cuh>
#include <cugraph/utilities/error.hpp>
#include <cugraph/utilities/graph_partition_utils.cuh>
#include <cugraph/utilities/host_scalar_comm.hpp>
#include <cugraph/utilities/shuffle_comm.cuh>
#include <cugraph/utilities/thrust_wrappers/fill.hpp>
#include <cugraph/vertex_partition_device_view.cuh>
#include <cugraph/vertex_property.hpp>
#include <cugraph/vertex_property_device_view.cuh>

#include <raft/core/handle.hpp>

#include <rmm/exec_policy.hpp>

#include <cuda/std/algorithm.max.h>
#include <cuda/std/functional>
#include <cuda/std/iterator>
#include <cuda/std/tuple>
#include <thrust/binary_search.h>
#include <thrust/count.h>
#include <thrust/extrema.h>
#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/remove.h>
#include <thrust/tabulate.h>
#include <thrust/transform.h>
#include <thrust/transform_reduce.h>

#include <limits>

namespace cugraph {

namespace detail {

template <typename vertex_t>
struct compute_max {
  vertex_t __device__ operator()(vertex_t lhs, vertex_t rhs)
  {
    return cuda::std::max<vertex_t>(lhs, rhs);
  }
};

template <typename vertex_t, bool is_multi_gpu>
struct compute_max_distance {
  vertex_partition_device_view_t<vertex_t, is_multi_gpu> vertex_partition_;
  vertex_property_device_view_t<vertex_t, vertex_t const*> predecessors_;
  vertex_property_device_view_t<vertex_t, vertex_t const*> distances_;
  vertex_t invalid_vertex_;

  vertex_t __device__ operator()(vertex_t v)
  {
    auto offset = vertex_partition_.local_vertex_partition_offset_from_vertex_nocheck(v);

    return (predecessors_.get(offset) == invalid_vertex_) ? vertex_t{0} : distances_.get(offset);
  }
};

template <typename vertex_t, bool is_multi_gpu>
struct map_index_to_path_offset {
  vertex_partition_device_view_t<vertex_t, is_multi_gpu> vertex_partition_;
  vertex_property_device_view_t<vertex_t, vertex_t const*> predecessors_;
  vertex_property_device_view_t<vertex_t, vertex_t const*> distances_;
  raft::device_span<vertex_t const> destinations_;
  vertex_t max_path_length_;
  vertex_t invalid_vertex_;

  // must agree with compute_max_distance, otherwise the offset can exceed the paths buffer
  size_t __device__ operator()(size_t idx)
  {
    auto offset = vertex_partition_.local_vertex_partition_offset_from_vertex_nocheck(
      destinations_[idx]);

    return (idx * max_path_length_) +
           ((predecessors_.get(offset) == invalid_vertex_) ? vertex_t{0}
                                                            : distances_.get(offset));
  }
};

template <typename vertex_t, bool is_multi_gpu>
struct mask_unreachable_destination {
  vertex_partition_device_view_t<vertex_t, is_multi_gpu> vertex_partition_;
  vertex_property_device_view_t<vertex_t, vertex_t const*> distances_;
  vertex_t invalid_distance_;
  vertex_t invalid_vertex_;

  vertex_t __device__ operator()(vertex_t v)
  {
    auto offset = vertex_partition_.local_vertex_partition_offset_from_vertex_nocheck(v);

    return (distances_.get(offset) == invalid_distance_) ? invalid_vertex_ : v;
  }
};

template <typename vertex_t>
struct update_paths {
  raft::device_span<vertex_t> paths_;
  vertex_t invalid_vertex_;

  void __device__ operator()(cuda::std::tuple<vertex_t, size_t> tuple)
  {
    auto next_v = cuda::std::get<0>(tuple);
    auto offset = cuda::std::get<1>(tuple);

    if (next_v != invalid_vertex_) paths_[offset] = next_v;
  }
};

template <typename vertex_t>
struct sg_lookup_predecessor {
  vertex_property_device_view_t<vertex_t, vertex_t const*> predecessors_;

  vertex_t __device__ operator()(vertex_t v) { return predecessors_.get(v); }
};

struct decrement_position {
  size_t __device__ operator()(size_t offset) { return offset - 1; }
};

template <typename vertex_t>
std::tuple<rmm::device_uvector<vertex_t>, rmm::device_uvector<size_t>> shrink_extraction_list(
  raft::handle_t const& handle,
  rmm::device_uvector<vertex_t>&& vertex_list,
  rmm::device_uvector<size_t>&& path_offset)
{
  auto constexpr invalid_vertex = invalid_vertex_id<vertex_t>::value;

  auto begin_iter = thrust::make_zip_iterator(vertex_list.begin(), path_offset.begin());

  auto end_iter = thrust::remove_if(
    handle.get_thrust_policy(),
    begin_iter,
    begin_iter + vertex_list.size(),
    [invalid_vertex] __device__(auto p) { return cuda::std::get<0>(p) == invalid_vertex; });

  size_t new_size = cuda::std::distance(begin_iter, end_iter);
  vertex_list.resize(new_size, handle.get_stream());
  path_offset.resize(new_size, handle.get_stream());

  return std::make_tuple(std::move(vertex_list), std::move(path_offset));
}

}  // namespace detail

template <typename vertex_t, typename edge_t, bool multi_gpu>
std::tuple<rmm::device_uvector<vertex_t>, vertex_t> extract_bfs_paths(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, false, multi_gpu> const& graph_view,
  vertex_property_view_t<vertex_t, vertex_t const*> distances,
  vertex_property_view_t<vertex_t, vertex_t const*> predecessors,
  raft::device_span<vertex_t const> destinations,
  bool do_expensive_check)
{
  if (do_expensive_check) { /* currently, nothing to do */
  }

  vertex_partition_device_view_t<vertex_t, multi_gpu> vertex_partition(
    graph_view.local_vertex_partition_view());

  CUGRAPH_EXPECTS(
    0 == thrust::count_if(handle.get_thrust_policy(),
                          destinations.begin(),
                          destinations.end(),
                          [vertex_partition] __device__(auto v) {
                            return !(vertex_partition.is_valid_vertex(v) &&
                                     vertex_partition.in_local_vertex_partition_range_nocheck(v));
                          }),
    multi_gpu ? "Invalid input argument: destinations must be valid and partitioned on the correct GPU"
              : "Invalid input argument: destinations contain invalid vertex IDs.");

  //
  //  Now what we want to do is to walk back the paths.
  //
  auto constexpr invalid_vertex   = invalid_vertex_id<vertex_t>::value;
  auto constexpr invalid_distance = std::numeric_limits<vertex_t>::max();

  vertex_t max_path_length =
    1 + thrust::transform_reduce(handle.get_thrust_policy(),
                                 destinations.begin(),
                                 destinations.end(),
                                 detail::compute_max_distance<vertex_t, multi_gpu>{
                                   vertex_partition,
                                   detail::vertex_property_device_view_t{predecessors},
                                   detail::vertex_property_device_view_t{distances},
                                   invalid_vertex},
                                 vertex_t{0},
                                 detail::compute_max<vertex_t>{});

  if constexpr (multi_gpu) {
    max_path_length = cugraph::host_scalar_allreduce(
      handle.get_comms(), max_path_length, raft::comms::op_t::MAX, handle.get_stream());
  }

  rmm::device_uvector<vertex_t> paths(destinations.size() * max_path_length, handle.get_stream());
  rmm::device_uvector<vertex_t> current_frontier(destinations.size(), handle.get_stream());
  rmm::device_uvector<size_t> current_position(destinations.size(), handle.get_stream());

  cugraph::fill(handle.get_thrust_policy(), paths.begin(), paths.end(), invalid_vertex);
  // unreachable destinations are dropped so that their paths stay filled with invalid_vertex
  thrust::transform(handle.get_thrust_policy(),
                    destinations.begin(),
                    destinations.end(),
                    current_frontier.begin(),
                    detail::mask_unreachable_destination<vertex_t, multi_gpu>{
                      vertex_partition,
                      detail::vertex_property_device_view_t{distances},
                      invalid_distance,
                      invalid_vertex});

  auto h_vertex_partition_range_lasts = graph_view.vertex_partition_range_lasts();

  thrust::tabulate(handle.get_thrust_policy(),
                   current_position.begin(),
                   current_position.end(),
                   detail::map_index_to_path_offset<vertex_t, multi_gpu>{
                     vertex_partition,
                     detail::vertex_property_device_view_t{predecessors},
                     detail::vertex_property_device_view_t{distances},
                     destinations,
                     max_path_length,
                     invalid_vertex});

  std::tie(current_frontier, current_position) = detail::shrink_extraction_list(
    handle, std::move(current_frontier), std::move(current_position));

  thrust::for_each_n(handle.get_thrust_policy(),
                     thrust::make_zip_iterator(
                       cuda::std::make_tuple(current_frontier.begin(), current_position.begin())),
                     current_frontier.size(),
                     detail::update_paths<vertex_t>{
                       raft::device_span<vertex_t>(paths.data(), paths.size()), invalid_vertex});

  for (vertex_t count = 0; count < max_path_length; ++count) {
    thrust::transform(handle.get_thrust_policy(),
                      current_position.begin(),
                      current_position.end(),
                      current_position.data(),
                      detail::decrement_position{});

    if constexpr (multi_gpu) {
      auto& comm = handle.get_comms();
      current_frontier =
        collect_values_for_int_vertices(handle,
                                        current_frontier.begin(),
                                        current_frontier.end(),
                                        predecessors.value_first(),
                                        h_vertex_partition_range_lasts,
                                        graph_view.local_vertex_partition_range_first());
    } else {
      thrust::transform(handle.get_thrust_policy(),
                        current_frontier.begin(),
                        current_frontier.end(),
                        current_frontier.data(),
                        detail::sg_lookup_predecessor<vertex_t>{
                          detail::vertex_property_device_view_t{predecessors}});
    }

    std::tie(current_frontier, current_position) = detail::shrink_extraction_list(
      handle, std::move(current_frontier), std::move(current_position));

    thrust::for_each_n(handle.get_thrust_policy(),
                       thrust::make_zip_iterator(
                         cuda::std::make_tuple(current_frontier.begin(), current_position.begin())),
                       current_frontier.size(),
                       detail::update_paths<vertex_t>{
                         raft::device_span<vertex_t>(paths.data(), paths.size()), invalid_vertex});
  }

  return std::make_tuple(std::move(paths), max_path_length);
}

template <typename vertex_t, typename edge_t, bool multi_gpu>
std::tuple<rmm::device_uvector<vertex_t>, vertex_t> extract_bfs_paths(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, false, multi_gpu> const& graph_view,
  vertex_t const* distances,
  vertex_t const* predecessors,
  vertex_t const* destinations,
  size_t n_destinations)
{
  CUGRAPH_EXPECTS((graph_view.local_vertex_partition_range_size() == 0) || (distances != nullptr),
                  "Invalid input argument: distances cannot be null");
  CUGRAPH_EXPECTS(
    (graph_view.local_vertex_partition_range_size() == 0) || (predecessors != nullptr),
    "Invalid input argument: predecessors cannot be null");

  CUGRAPH_EXPECTS((n_destinations == 0) || (destinations != nullptr),
                  "Invalid input argument: destinations cannot be null");

  return extract_bfs_paths(handle,
                           graph_view,
                           vertex_property_view_t<vertex_t, vertex_t const*>(
                             distances, graph_view.local_vertex_partition_range_size()),
                           vertex_property_view_t<vertex_t, vertex_t const*>(
                             predecessors, graph_view.local_vertex_partition_range_size()),
                           raft::device_span<vertex_t const>(destinations, n_destinations));
}

}  // namespace cugraph
