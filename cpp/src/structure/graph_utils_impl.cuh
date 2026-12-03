/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cugraph/edge_partition_device_view.cuh>
#include <cugraph/edge_partition_edge_property_device_view.cuh>
#include <cugraph/edge_src_dst_property.hpp>
#include <cugraph/graph_functions.hpp>
#include <cugraph/graph_view.hpp>
#include <cugraph/partition_manager.hpp>
#include <cugraph/prims/count_if_e.cuh>
#include <cugraph/prims/per_v_transform_reduce_incoming_outgoing_e.cuh>
#include <cugraph/prims/reduce_op.cuh>
#include <cugraph/prims/transform_reduce_e.cuh>
#include <cugraph/utilities/atomic_ops.cuh>
#include <cugraph/utilities/device_comm.hpp>
#include <cugraph/utilities/device_functors.cuh>
#include <cugraph/utilities/error.hpp>
#include <cugraph/utilities/error_check_utils.cuh>
#include <cugraph/utilities/host_scalar_comm.hpp>
#include <cugraph/utilities/mask_utils.cuh>
#include <cugraph/utilities/thrust_wrappers/fill.hpp>
#include <cugraph/utilities/thrust_wrappers/sequence.hpp>
#include <cugraph/utilities/thrust_wrappers/sort.hpp>

#include <raft/core/handle.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>

#include <cub/block/block_reduce.cuh>
#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/std/optional>
#include <cuda/std/tuple>
#include <thrust/binary_search.h>
#include <thrust/extrema.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/permutation_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/tabulate.h>
#include <thrust/transform.h>
#include <thrust/transform_reduce.h>

#include <algorithm>
#include <optional>
#include <tuple>
#include <type_traits>
#include <vector>

namespace cugraph {

namespace {

template <typename vertex_t,
          typename edge_t,
          bool multi_gpu,
          typename EdgePartitionView,
          typename EdgeMaskOptional>
struct has_edge_op_t {
  EdgePartitionView edge_partition{};
  EdgeMaskOptional edge_partition_e_mask{};

  __device__ bool operator()(auto e) const
  {
    auto major = cuda::std::get<0>(e);
    auto minor = cuda::std::get<1>(e);
    if constexpr (multi_gpu) {
      auto major_idx = edge_partition.major_idx_from_major_nocheck(major);
      if (major_idx) {
        vertex_t const* indices{nullptr};
        edge_t local_edge_offset{};
        edge_t local_degree{};
        cuda::std::tie(indices, local_edge_offset, local_degree) =
          edge_partition.local_edges(*major_idx);
        auto it = thrust::lower_bound(thrust::seq, indices, indices + local_degree, minor);
        if ((it != indices + local_degree) && *it == minor) {
          if (edge_partition_e_mask) {
            return edge_partition_e_mask->get(local_edge_offset + cuda::std::distance(indices, it));
          } else {
            return true;
          }
        } else {
          return false;
        }
      } else {
        return false;
      }
    } else {
      auto major_offset = edge_partition.major_offset_from_major_nocheck(major);
      vertex_t const* indices{nullptr};
      edge_t local_edge_offset{};
      edge_t local_degree{};
      cuda::std::tie(indices, local_edge_offset, local_degree) =
        edge_partition.local_edges(major_offset);
      auto it = thrust::lower_bound(thrust::seq, indices, indices + local_degree, minor);
      if ((it != indices + local_degree) && *it == minor) {
        if (edge_partition_e_mask) {
          return edge_partition_e_mask->get(local_edge_offset + cuda::std::distance(indices, it));
        } else {
          return true;
        }
      } else {
        return false;
      }
    }
  }
};

// compute out-degrees (if we are internally storing edges in the sparse 2D matrix using sources as
// major indices) or in-degrees (otherwise)
template <typename vertex_t, typename edge_t, bool store_transposed>
rmm::device_uvector<edge_t> compute_major_degrees(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, true> const& graph_view)
{
  auto& major_comm           = handle.get_subcomm(cugraph::partition_manager::major_comm_name());
  auto const major_comm_rank = major_comm.get_rank();
  auto const major_comm_size = major_comm.get_size();
  auto& minor_comm           = handle.get_subcomm(cugraph::partition_manager::minor_comm_name());
  auto const minor_comm_rank = minor_comm.get_rank();
  auto const minor_comm_size = minor_comm.get_size();

  auto use_dcs        = graph_view.use_dcs();
  auto edge_mask_view = graph_view.edge_mask_view();

  rmm::device_uvector<edge_t> local_degrees(
    0, handle.get_stream());  // excluding globally 0 degree vertices
  rmm::device_uvector<edge_t> degrees(0, handle.get_stream());

  vertex_t max_num_local_degrees{0};
  for (int i = 0; i < minor_comm_size; ++i) {
    auto major_range_vertex_partition_id =
      detail::compute_local_edge_partition_major_range_vertex_partition_id_t{
        major_comm_size, minor_comm_size, major_comm_rank, minor_comm_rank}(i);
    auto major_range_vertex_partition_size =
      graph_view.vertex_partition_range_size(major_range_vertex_partition_id);
    auto segment_offsets   = *(graph_view.local_edge_partition_segment_offsets(i));
    auto num_local_degrees = segment_offsets[segment_offsets.size() - 2];
    max_num_local_degrees  = std::max(max_num_local_degrees, num_local_degrees);
    if (i == minor_comm_rank) {
      degrees.resize(major_range_vertex_partition_size, handle.get_stream());
      cugraph::fill(
        handle.get_thrust_policy(), degrees.begin() + num_local_degrees, degrees.end(), edge_t{0});
    }
  }
  local_degrees.resize(max_num_local_degrees, handle.get_stream());
  for (int i = 0; i < minor_comm_size; ++i) {
    auto major_range_vertex_partition_id =
      detail::compute_local_edge_partition_major_range_vertex_partition_id_t{
        major_comm_size, minor_comm_size, major_comm_rank, minor_comm_rank}(i);
    auto major_range_first =
      graph_view.vertex_partition_range_first(major_range_vertex_partition_id);

    auto offsets = graph_view.local_edge_partition_offsets(i);
    cuda::std::optional<raft::device_span<uint32_t const>> masks{cuda::std::nullopt};
    if (edge_mask_view) {
      masks = raft::device_span<uint32_t const>(edge_mask_view->value_firsts()[i],
                                                edge_mask_view->edge_counts()[i]);
    }
    auto segment_offsets   = *(graph_view.local_edge_partition_segment_offsets(i));
    auto num_local_degrees = segment_offsets[segment_offsets.size() - 2];
    auto major_hypersparse_first =
      use_dcs
        ? major_range_first + segment_offsets[detail::num_sparse_segments_per_vertex_partition]
        : major_range_first + num_local_degrees;
    auto execution_policy = handle.get_thrust_policy();
    thrust::transform(execution_policy,
                      thrust::make_counting_iterator(vertex_t{0}),
                      thrust::make_counting_iterator(major_hypersparse_first - major_range_first),
                      local_degrees.begin(),
                      cuda::proclaim_return_type<edge_t>([offsets, masks] __device__(auto i) {
                        auto local_degree = offsets[i + 1] - offsets[i];
                        if (masks) {
                          local_degree = static_cast<edge_t>(
                            count_set_bits(masks->begin(), offsets[i], local_degree));
                        }
                        return local_degree;
                      }));
    if (use_dcs) {
      auto dcs_nzd_vertices = *(graph_view.local_edge_partition_view(i).dcs_nzd_vertices());
      cugraph::fill(execution_policy,
                    local_degrees.begin() + (major_hypersparse_first - major_range_first),
                    local_degrees.begin() + num_local_degrees,
                    edge_t{0});
      thrust::for_each(
        execution_policy,
        thrust::make_counting_iterator(vertex_t{0}),
        thrust::make_counting_iterator(static_cast<vertex_t>(dcs_nzd_vertices.size())),
        [offsets,
         dcs_nzd_vertices,
         masks,
         major_range_first,
         major_hypersparse_first,
         local_degrees = local_degrees.data()] __device__(auto i) {
          auto major_idx    = (major_hypersparse_first - major_range_first) + i;
          auto local_degree = offsets[major_idx + 1] - offsets[major_idx];
          if (masks) {
            local_degree =
              static_cast<edge_t>(count_set_bits(masks->begin(), offsets[major_idx], local_degree));
          }
          auto v                               = dcs_nzd_vertices[i];
          local_degrees[v - major_range_first] = local_degree;
        });
    }
    minor_comm.reduce(local_degrees.data(),
                      i == minor_comm_rank ? degrees.data() : static_cast<edge_t*>(nullptr),
                      static_cast<size_t>(num_local_degrees),
                      raft::comms::op_t::SUM,
                      i,
                      handle.get_stream().get());
  }

  return degrees;
}

// compute out-degrees (if we are internally storing edges in the sparse 2D matrix using sources as
// major indices) or in-degrees (otherwise)
template <typename vertex_t, typename edge_t, bool store_transposed>
rmm::device_uvector<edge_t> compute_major_degrees(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, false> const& graph_view)
{
  auto offsets        = graph_view.local_edge_partition_offsets();
  auto edge_mask_view = graph_view.edge_mask_view();
  cuda::std::optional<raft::device_span<uint32_t const>> masks{cuda::std::nullopt};
  if (edge_mask_view) {
    masks = raft::device_span<uint32_t const>(edge_mask_view->value_firsts()[0],
                                              edge_mask_view->edge_counts()[0]);
  }

  rmm::device_uvector<edge_t> degrees(graph_view.local_vertex_partition_range_size(),
                                      handle.get_stream());
  thrust::tabulate(handle.get_thrust_policy(),
                   degrees.begin(),
                   degrees.end(),
                   [offsets, masks] __device__(auto i) {
                     auto local_degree = offsets[i + 1] - offsets[i];
                     if (masks) {
                       local_degree = static_cast<edge_t>(
                         count_set_bits(masks->begin(), offsets[i], local_degree));
                     }
                     return local_degree;
                   });
  return degrees;
}

template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
rmm::device_uvector<edge_t> compute_minor_degrees(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view)
{
  rmm::device_uvector<edge_t> minor_degrees(graph_view.local_vertex_partition_range_size(),
                                            handle.get_stream());
  if (store_transposed) {
    per_v_transform_reduce_outgoing_e(
      handle,
      graph_view,
      edge_src_dummy_property_t{}.view(),
      edge_dst_dummy_property_t{}.view(),
      edge_dummy_property_t{}.view(),
      [] __device__(vertex_t, vertex_t, auto, auto, auto) { return edge_t{1}; },
      edge_t{0},
      reduce_op::plus<edge_t>{},
      vertex_property_view_t{minor_degrees.data(), graph_view.local_vertex_partition_range_size()});
  } else {
    per_v_transform_reduce_incoming_e(
      handle,
      graph_view,
      edge_src_dummy_property_t{}.view(),
      edge_dst_dummy_property_t{}.view(),
      edge_dummy_property_t{}.view(),
      [] __device__(vertex_t, vertex_t, auto, auto, auto) { return edge_t{1}; },
      edge_t{0},
      reduce_op::plus<edge_t>{},
      vertex_property_view_t{minor_degrees.data(), graph_view.local_vertex_partition_range_size()});
  }

  return minor_degrees;
}

template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
rmm::device_uvector<edge_t> compute_in_degrees_impl(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view)
{
  if constexpr (store_transposed) {
    return compute_major_degrees(handle, graph_view);
  } else {
    return compute_minor_degrees(handle, graph_view);
  }
}

template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
rmm::device_uvector<edge_t> compute_out_degrees_impl(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view)
{
  if constexpr (store_transposed) {
    return compute_minor_degrees(handle, graph_view);
  } else {
    return compute_major_degrees(handle, graph_view);
  }
}

template <typename edge_t, bool multi_gpu>
edge_t compute_max_degree(raft::handle_t const& handle, rmm::device_uvector<edge_t> const& degrees)
{
  auto it = thrust::max_element(handle.get_thrust_policy(), degrees.begin(), degrees.end());
  if constexpr (multi_gpu) {
    rmm::device_scalar<edge_t> ret(handle.get_stream());
    ret.set_value_to_zero_async(handle.get_stream());
    device_allreduce(handle.get_comms(),
                     it != degrees.end() ? it : ret.data(),
                     ret.data(),
                     1,
                     raft::comms::op_t::MAX,
                     handle.get_stream());
    return ret.value(handle.get_stream());
  } else {
    edge_t ret{0};
    if (it != degrees.end()) { raft::update_host(&ret, it, 1, handle.get_stream()); }
    handle.sync_stream();
    return ret;
  }
}

// FIXME: block size requires tuning
int32_t constexpr count_edge_partition_multi_edges_block_size = 1024;

template <typename vertex_t, typename edge_t, bool multi_gpu>
__global__ static void for_all_major_for_all_nbr_mid_degree(
  edge_partition_device_view_t<vertex_t, edge_t, multi_gpu> edge_partition,
  vertex_t major_range_first,
  vertex_t major_range_last,
  edge_t* count)
{
  auto const tid = threadIdx.x + blockIdx.x * blockDim.x;
  static_assert(count_edge_partition_multi_edges_block_size % raft::warp_size() == 0);
  auto const lane_id = tid % raft::warp_size();
  auto major_start_offset =
    static_cast<size_t>(major_range_first - edge_partition.major_range_first());
  size_t idx = static_cast<size_t>(tid / raft::warp_size());

  using BlockReduce = cub::BlockReduce<edge_t, count_edge_partition_multi_edges_block_size>;
  __shared__ typename BlockReduce::TempStorage temp_storage;
  property_op<edge_t, cuda::std::plus> edge_property_add{};
  edge_t count_sum{0};
  while (idx < static_cast<size_t>(major_range_last - major_range_first)) {
    auto major_offset = static_cast<vertex_t>(major_start_offset + idx);
    vertex_t const* indices{nullptr};
    [[maybe_unused]] edge_t edge_offset{};
    edge_t local_degree{};
    cuda::std::tie(indices, edge_offset, local_degree) = edge_partition.local_edges(major_offset);
    for (edge_t i = lane_id; i < local_degree; i += raft::warp_size()) {
      if ((i != 0) && (indices[i - 1] == indices[i])) { ++count_sum; }
    }
    idx += gridDim.x * (blockDim.x / raft::warp_size());
  }

  count_sum = BlockReduce(temp_storage).Reduce(count_sum, edge_property_add);
  if (threadIdx.x == 0) { atomic_add(count, count_sum); }
}

template <typename vertex_t, typename edge_t, bool multi_gpu>
__global__ static void for_all_major_for_all_nbr_high_degree(
  edge_partition_device_view_t<vertex_t, edge_t, multi_gpu> edge_partition,
  vertex_t major_range_first,
  vertex_t major_range_last,
  edge_t* count)
{
  auto major_start_offset =
    static_cast<size_t>(major_range_first - edge_partition.major_range_first());
  size_t idx = static_cast<size_t>(blockIdx.x);

  using BlockReduce = cub::BlockReduce<edge_t, count_edge_partition_multi_edges_block_size>;
  __shared__ typename BlockReduce::TempStorage temp_storage;
  property_op<edge_t, cuda::std::plus> edge_property_add{};
  edge_t count_sum{0};
  while (idx < static_cast<size_t>(major_range_last - major_range_first)) {
    auto major_offset = major_start_offset + idx;
    vertex_t const* indices{nullptr};
    [[maybe_unused]] edge_t edge_offset{};
    edge_t local_degree{};
    cuda::std::tie(indices, edge_offset, local_degree) =
      edge_partition.local_edges(static_cast<vertex_t>(major_offset));
    for (edge_t i = threadIdx.x; i < local_degree; i += blockDim.x) {
      if ((i != 0) && (indices[i - 1] == indices[i])) { ++count_sum; }
    }
    idx += gridDim.x;
  }

  count_sum = BlockReduce(temp_storage).Reduce(count_sum, edge_property_add);
  if (threadIdx.x == 0) { atomic_add(count, count_sum); }
}

template <typename vertex_t, typename edge_t, bool multi_gpu>
edge_t count_edge_partition_multi_edges(
  raft::handle_t const& handle,
  edge_partition_device_view_t<vertex_t, edge_t, multi_gpu> edge_partition,
  std::optional<std::vector<vertex_t>> const& segment_offsets)
{
  auto execution_policy = handle.get_thrust_policy();
  if (segment_offsets) {
    rmm::device_scalar<edge_t> count(handle.get_stream());
    count.set_value_to_zero_async(handle.get_stream());
    // FIXME: we may further improve performance by 1) concurrently running kernels on different
    // segments; 2) individually tuning block sizes for different segments; and 3) adding one more
    // segment for very high degree vertices and running segmented reduction
    static_assert(detail::num_sparse_segments_per_vertex_partition == 3);
    if ((*segment_offsets)[1] > 0) {
      raft::grid_1d_block_t update_grid((*segment_offsets)[1],
                                        count_edge_partition_multi_edges_block_size,
                                        handle.get_device_properties().maxGridSize[0]);

      cugraph::for_all_major_for_all_nbr_high_degree<<<update_grid.num_blocks,
                                                       update_grid.block_size,
                                                       0,
                                                       handle.get_stream().get()>>>(
        edge_partition,
        edge_partition.major_range_first(),
        edge_partition.major_range_first() + (*segment_offsets)[1],
        count.data());
    }
    if ((*segment_offsets)[2] - (*segment_offsets)[1] > 0) {
      raft::grid_1d_warp_t update_grid((*segment_offsets)[2] - (*segment_offsets)[1],
                                       count_edge_partition_multi_edges_block_size,
                                       handle.get_device_properties().maxGridSize[0]);

      cugraph::for_all_major_for_all_nbr_mid_degree<<<update_grid.num_blocks,
                                                      update_grid.block_size,
                                                      0,
                                                      handle.get_stream().get()>>>(
        edge_partition,
        edge_partition.major_range_first() + (*segment_offsets)[1],
        edge_partition.major_range_first() + (*segment_offsets)[2],
        count.data());
    }
    auto ret = count.value(handle.get_stream());
    if ((*segment_offsets)[3] - (*segment_offsets)[2] > 0) {
      ret += thrust::transform_reduce(
        execution_policy,
        thrust::make_counting_iterator(edge_partition.major_range_first()) + (*segment_offsets)[2],
        thrust::make_counting_iterator(edge_partition.major_range_first()) + (*segment_offsets)[3],
        cuda::proclaim_return_type<edge_t>([edge_partition] __device__(auto major) -> edge_t {
          auto major_offset = edge_partition.major_offset_from_major_nocheck(major);
          vertex_t const* indices{nullptr};
          [[maybe_unused]] edge_t edge_offset{};
          edge_t local_degree{};
          cuda::std::tie(indices, edge_offset, local_degree) =
            edge_partition.local_edges(major_offset);
          edge_t count{0};
          for (edge_t i = 1; i < local_degree; ++i) {  // assumes neighbors are sorted
            if (indices[i - 1] == indices[i]) { ++count; }
          }
          return count;
        }),
        edge_t{0},
        cuda::std::plus<edge_t>{});
    }
    if (edge_partition.dcs_nzd_vertex_count() && (*(edge_partition.dcs_nzd_vertex_count()) > 0)) {
      ret += thrust::transform_reduce(
        execution_policy,
        thrust::make_counting_iterator(vertex_t{0}),
        thrust::make_counting_iterator(*(edge_partition.dcs_nzd_vertex_count())),
        cuda::proclaim_return_type<edge_t>(
          [edge_partition,
           major_start_offset = (*segment_offsets)[3]] __device__(auto idx) -> edge_t {
            auto major_idx =
              major_start_offset + idx;  // major_offset != major_idx in the hypersparse region
            vertex_t const* indices{nullptr};
            [[maybe_unused]] edge_t edge_offset{};
            edge_t local_degree{};
            cuda::std::tie(indices, edge_offset, local_degree) =
              edge_partition.local_edges(major_idx);
            edge_t count{0};
            for (edge_t i = 1; i < local_degree; ++i) {  // assumes neighbors are sorted
              if (indices[i - 1] == indices[i]) { ++count; }
            }
            return count;
          }),
        edge_t{0},
        cuda::std::plus<edge_t>{});
    }

    return ret;
  } else {
    return thrust::transform_reduce(
      execution_policy,
      thrust::make_counting_iterator(edge_partition.major_range_first()),
      thrust::make_counting_iterator(edge_partition.major_range_first()) +
        edge_partition.major_range_size(),
      cuda::proclaim_return_type<edge_t>([edge_partition] __device__(auto major) -> edge_t {
        auto major_offset = edge_partition.major_offset_from_major_nocheck(major);
        vertex_t const* indices{nullptr};
        [[maybe_unused]] edge_t edge_offset{};
        edge_t local_degree{};
        cuda::std::tie(indices, edge_offset, local_degree) =
          edge_partition.local_edges(major_offset);
        edge_t count{0};
        for (edge_t i = 1; i < local_degree; ++i) {  // assumes neighbors are sorted
          if (indices[i - 1] == indices[i]) { ++count; }
        }
        return count;
      }),
      edge_t{0},
      cuda::std::plus<edge_t>{});
  }
}

template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
std::tuple<rmm::device_uvector<size_t>, std::vector<size_t>>
compute_edge_indices_and_edge_partition_offsets(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  raft::device_span<vertex_t const> edge_majors,
  raft::device_span<vertex_t const> edge_minors)
{
  auto edge_first = thrust::make_zip_iterator(edge_majors.begin(), edge_minors.begin());

  rmm::device_uvector<size_t> edge_indices(edge_majors.size(), handle.get_stream());
  cugraph::sequence(
    handle.get_thrust_policy(), edge_indices.begin(), edge_indices.end(), size_t{0});
  cugraph::sort(handle.get_thrust_policy(),
                edge_indices.begin(),
                edge_indices.end(),
                [edge_first] __device__(size_t lhs, size_t rhs) {
                  return *(edge_first + lhs) < *(edge_first + rhs);
                });

  std::vector<size_t> h_major_range_lasts(graph_view.number_of_local_edge_partitions());
  for (size_t i = 0; i < h_major_range_lasts.size(); ++i) {
    if constexpr (store_transposed) {
      h_major_range_lasts[i] = graph_view.local_edge_partition_dst_range_last(i);
    } else {
      h_major_range_lasts[i] = graph_view.local_edge_partition_src_range_last(i);
    }
  }
  rmm::device_uvector<size_t> d_major_range_lasts(h_major_range_lasts.size(), handle.get_stream());
  raft::update_device(d_major_range_lasts.data(),
                      h_major_range_lasts.data(),
                      h_major_range_lasts.size(),
                      handle.get_stream());
  rmm::device_uvector<size_t> d_lower_bounds(d_major_range_lasts.size(), handle.get_stream());
  auto major_first        = edge_majors.begin();
  auto sorted_major_first = cuda::make_transform_iterator(
    edge_indices.begin(),
    cugraph::detail::indirection_t<size_t, decltype(major_first)>{major_first});
  thrust::lower_bound(handle.get_thrust_policy(),
                      sorted_major_first,
                      sorted_major_first + edge_indices.size(),
                      d_major_range_lasts.begin(),
                      d_major_range_lasts.end(),
                      d_lower_bounds.begin());
  std::vector<size_t> edge_partition_offsets(d_lower_bounds.size() + 1, 0);
  raft::update_host(edge_partition_offsets.data() + 1,
                    d_lower_bounds.data(),
                    d_lower_bounds.size(),
                    handle.get_stream());
  handle.sync_stream();

  return std::make_tuple(std::move(edge_indices), edge_partition_offsets);
}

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
  return vertex_property_t<vertex_t, edge_t>(compute_in_degrees_impl(handle, graph_view),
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
  return vertex_property_t<vertex_t, edge_t>(compute_out_degrees_impl(handle, graph_view),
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
  return compute_max_degree<edge_t, multi_gpu>(handle, compute_in_degrees_impl(handle, graph_view));
}

template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
edge_t compute_max_out_degree(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  bool do_expensive_check)
{
  if (do_expensive_check) { /* currently, nothing to do */
  }
  return compute_max_degree<edge_t, multi_gpu>(handle,
                                               compute_out_degrees_impl(handle, graph_view));
}

template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
edge_t count_self_loops(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  bool do_expensive_check)
{
  if (do_expensive_check) { /* currently, nothing to do */
  }
  return count_if_e(
    handle,
    graph_view,
    edge_src_dummy_property_t{}.view(),
    edge_dst_dummy_property_t{}.view(),
    edge_dummy_property_t{}.view(),
    [] __device__(vertex_t src, vertex_t dst, auto, auto, auto) { return src == dst; });
}

template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
edge_t count_multi_edges(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  bool do_expensive_check)
{
  if (do_expensive_check) { /* currently, nothing to do */
  }
  if (!graph_view.is_multigraph()) { return edge_t{0}; }

  edge_t count{0};
  for (size_t i = 0; i < graph_view.number_of_local_edge_partitions(); ++i) {
    count +=
      count_edge_partition_multi_edges(handle,
                                       edge_partition_device_view_t<vertex_t, edge_t, multi_gpu>(
                                         graph_view.local_edge_partition_view(i)),
                                       graph_view.local_edge_partition_segment_offsets(i));
  }
  if constexpr (multi_gpu) {
    count =
      host_scalar_allreduce(handle.get_comms(), count, raft::comms::op_t::SUM, handle.get_stream());
  }
  return count;
}

template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
rmm::device_uvector<bool> query_edge_existence(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  raft::device_span<vertex_t const> edge_srcs,
  raft::device_span<vertex_t const> edge_dsts,
  bool do_expensive_check)
{
  CUGRAPH_EXPECTS(
    edge_srcs.size() == edge_dsts.size(),
    "Invalid input arguments: edge_srcs.size() does not coincide with edge_dsts.size().");

  auto edge_first =
    thrust::make_zip_iterator(store_transposed ? edge_dsts.begin() : edge_srcs.begin(),
                              store_transposed ? edge_srcs.begin() : edge_dsts.begin());

  if (do_expensive_check) {
    auto num_invalids = detail::count_invalid_vertex_pairs(
      handle, graph_view, edge_first, edge_first + edge_srcs.size());
    CUGRAPH_EXPECTS(num_invalids == 0,
                    "Invalid input argument: there are invalid edge (src, dst) pairs.");
  }

  auto edge_mask_view = graph_view.edge_mask_view();

  rmm::device_uvector<bool> ret(edge_srcs.size(), handle.get_stream());

  if constexpr (multi_gpu) {
    auto [edge_indices, edge_partition_offsets] =
      compute_edge_indices_and_edge_partition_offsets(handle,
                                                      graph_view,
                                                      store_transposed ? edge_dsts : edge_srcs,
                                                      store_transposed ? edge_srcs : edge_dsts);

    auto sorted_edge_first = cuda::make_transform_iterator(
      edge_indices.begin(),
      cugraph::detail::indirection_t<size_t, decltype(edge_first)>{edge_first});

    for (size_t i = 0; i < graph_view.number_of_local_edge_partitions(); ++i) {
      auto edge_partition = edge_partition_device_view_t<vertex_t, edge_t, true>(
        graph_view.local_edge_partition_view(i));
      auto edge_partition_e_mask =
        edge_mask_view
          ? cuda::std::make_optional<
              detail::edge_partition_edge_property_device_view_t<edge_t, uint32_t const*, bool>>(
              *edge_mask_view, i)
          : cuda::std::nullopt;
      thrust::transform(
        handle.get_thrust_policy(),
        sorted_edge_first + edge_partition_offsets[i],
        sorted_edge_first + edge_partition_offsets[i + 1],
        thrust::make_permutation_iterator(ret.begin(),
                                          edge_indices.begin() + edge_partition_offsets[i]),
        has_edge_op_t<vertex_t,
                      edge_t,
                      true,
                      decltype(edge_partition),
                      decltype(edge_partition_e_mask)>{edge_partition, edge_partition_e_mask});
    }
  } else {
    auto edge_partition =
      edge_partition_device_view_t<vertex_t, edge_t, false>(graph_view.local_edge_partition_view());
    auto edge_partition_e_mask =
      edge_mask_view
        ? cuda::std::make_optional<
            detail::edge_partition_edge_property_device_view_t<edge_t, uint32_t const*, bool>>(
            *edge_mask_view, 0)
        : cuda::std::nullopt;
    thrust::transform(
      handle.get_thrust_policy(),
      edge_first,
      edge_first + edge_srcs.size(),
      ret.begin(),
      has_edge_op_t<vertex_t,
                    edge_t,
                    false,
                    decltype(edge_partition),
                    decltype(edge_partition_e_mask)>{edge_partition, edge_partition_e_mask});
  }

  return ret;
}

template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
rmm::device_uvector<edge_t> compute_edge_multiplicities(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  raft::device_span<vertex_t const> edge_srcs,
  raft::device_span<vertex_t const> edge_dsts,
  bool do_expensive_check)
{
  CUGRAPH_EXPECTS(graph_view.is_multigraph(),
                  "Use query_edge_existence() instead for non-multigraphs.");
  CUGRAPH_EXPECTS(
    edge_srcs.size() == edge_dsts.size(),
    "Invalid input arguments: edge_srcs.size() does not coincide with edge_dsts.size().");

  auto edge_first =
    thrust::make_zip_iterator(store_transposed ? edge_dsts.begin() : edge_srcs.begin(),
                              store_transposed ? edge_srcs.begin() : edge_dsts.begin());

  if (do_expensive_check) {
    auto num_invalids = detail::count_invalid_vertex_pairs(
      handle, graph_view, edge_first, edge_first + edge_srcs.size());
    CUGRAPH_EXPECTS(num_invalids == 0,
                    "Invalid input argument: there are invalid edge (src, dst) pairs.");
  }

  auto edge_mask_view = graph_view.edge_mask_view();

  rmm::device_uvector<edge_t> ret(edge_srcs.size(), handle.get_stream());

  if constexpr (multi_gpu) {
    auto [edge_indices, edge_partition_offsets] =
      compute_edge_indices_and_edge_partition_offsets(handle,
                                                      graph_view,
                                                      store_transposed ? edge_dsts : edge_srcs,
                                                      store_transposed ? edge_srcs : edge_dsts);

    auto sorted_edge_first = cuda::make_transform_iterator(
      edge_indices.begin(),
      cugraph::detail::indirection_t<size_t, decltype(edge_first)>{edge_first});

    for (size_t i = 0; i < graph_view.number_of_local_edge_partitions(); ++i) {
      auto edge_partition = edge_partition_device_view_t<vertex_t, edge_t, true>(
        graph_view.local_edge_partition_view(i));
      auto edge_partition_e_mask =
        edge_mask_view
          ? cuda::std::make_optional<
              detail::edge_partition_edge_property_device_view_t<edge_t, uint32_t const*, bool>>(
              *edge_mask_view, i)
          : cuda::std::nullopt;
      thrust::transform(
        handle.get_thrust_policy(),
        sorted_edge_first + edge_partition_offsets[i],
        sorted_edge_first + edge_partition_offsets[i + 1],
        thrust::make_permutation_iterator(ret.begin(),
                                          edge_indices.begin() + edge_partition_offsets[i]),
        [edge_partition, edge_partition_e_mask] __device__(auto e) {
          auto major     = cuda::std::get<0>(e);
          auto minor     = cuda::std::get<1>(e);
          auto major_idx = edge_partition.major_idx_from_major_nocheck(major);
          if (major_idx) {
            vertex_t const* indices{nullptr};
            edge_t local_edge_offset{};
            edge_t local_degree{};
            cuda::std::tie(indices, local_edge_offset, local_degree) =
              edge_partition.local_edges(*major_idx);
            auto lower_it =
              thrust::lower_bound(thrust::seq, indices, indices + local_degree, minor);
            auto upper_it =
              thrust::upper_bound(thrust::seq, indices, indices + local_degree, minor);
            auto multiplicity = static_cast<edge_t>(cuda::std::distance(lower_it, upper_it));
            if (edge_partition_e_mask && (multiplicity > 0)) {
              multiplicity = static_cast<edge_t>(count_set_bits(
                edge_partition_e_mask->value_first(),
                static_cast<size_t>(local_edge_offset + cuda::std::distance(indices, lower_it)),
                static_cast<size_t>(multiplicity)));
            }
            return multiplicity;
          } else {
            return edge_t{0};
          }
        });
    }
  } else {
    auto edge_partition =
      edge_partition_device_view_t<vertex_t, edge_t, false>(graph_view.local_edge_partition_view());
    auto edge_partition_e_mask =
      edge_mask_view
        ? cuda::std::make_optional<
            detail::edge_partition_edge_property_device_view_t<edge_t, uint32_t const*, bool>>(
            *edge_mask_view, 0)
        : cuda::std::nullopt;
    thrust::transform(
      handle.get_thrust_policy(),
      edge_first,
      edge_first + edge_srcs.size(),
      ret.begin(),
      [edge_partition, edge_partition_e_mask] __device__(auto e) {
        auto major        = cuda::std::get<0>(e);
        auto minor        = cuda::std::get<1>(e);
        auto major_offset = edge_partition.major_offset_from_major_nocheck(major);
        vertex_t const* indices{nullptr};
        edge_t local_edge_offset{};
        edge_t local_degree{};
        cuda::std::tie(indices, local_edge_offset, local_degree) =
          edge_partition.local_edges(major_offset);
        auto lower_it = thrust::lower_bound(thrust::seq, indices, indices + local_degree, minor);
        auto upper_it = thrust::upper_bound(thrust::seq, indices, indices + local_degree, minor);
        auto multiplicity = static_cast<edge_t>(cuda::std::distance(lower_it, upper_it));
        if (edge_partition_e_mask && (multiplicity > 0)) {
          multiplicity = static_cast<edge_t>(count_set_bits(
            edge_partition_e_mask->value_first(),
            static_cast<size_t>(local_edge_offset + cuda::std::distance(indices, lower_it)),
            static_cast<size_t>(multiplicity)));
        }
        return multiplicity;
      });
  }

  return ret;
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
