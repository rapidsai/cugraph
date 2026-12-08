/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cugraph/export.hpp>
#include <cugraph/graph_view.hpp>
#include <cugraph/utilities/device_functors.cuh>
#include <cugraph/utilities/error.hpp>
#include <cugraph/utilities/host_scalar_comm.hpp>
#include <cugraph/utilities/packed_bool_utils.hpp>
#include <cugraph/utilities/thrust_wrappers/scatter.hpp>
#include <cugraph/vertex_property_device_view.cuh>

#include <raft/core/handle.hpp>

#include <rmm/exec_policy.hpp>

#include <cuda/iterator>
#include <cuda/std/iterator>
#include <thrust/count.h>
#include <thrust/distance.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>

namespace CUGRAPH_EXPORT cugraph {

/**
 * @brief Scatter input values to a vertex property.
 *
 * This function is inspired by thrust::scatter(). The value at position `i` in [@p input_first, @p
 * input_last) is written to the vertex property of the vertex at position `i` in the range
 * beginning at @p vertex_first. Vertices must be local to this GPU.
 *
 * @tparam GraphViewType Type of the passed non-owning graph object.
 * @tparam InputIterator Type of the iterator for input values.
 * @tparam VertexIterator Type of the iterator for input vertex IDs.
 * @tparam VertexValueOutputWrapper Type of the wrapper for output vertex property values.
 * @param handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param graph_view Non-owning graph object.
 * @param input_first Beginning of the values to scatter.
 * @param input_last End of the values to scatter.
 * @param vertex_first Beginning of the vertex IDs. [@p vertex_first, @p vertex_first +
 * cuda::std::distance(@p input_first, @p input_last)) must be local vertices of this GPU.
 * @param vertex_value_output Wrapper used to store output vertex property values (for the vertices
 * assigned to this process in multi-GPU). Use `vertex_property_t::mutable_view()`.
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 */
template <typename GraphViewType,
          typename InputIterator,
          typename VertexIterator,
          typename VertexValueOutputWrapper>
void scatter_v(raft::handle_t const& handle,
               GraphViewType const& graph_view,
               InputIterator input_first,
               InputIterator input_last,
               VertexIterator vertex_first,
               VertexValueOutputWrapper vertex_value_output,
               bool do_expensive_check = false)
{
  using vertex_t = typename GraphViewType::vertex_type;

  if (do_expensive_check) {
    auto num_invalids = thrust::count_if(
      handle.get_thrust_policy(),
      vertex_first,
      vertex_first + cuda::std::distance(input_first, input_last),
      detail::check_out_of_range_t<vertex_t>{graph_view.local_vertex_partition_range_first(),
                                             graph_view.local_vertex_partition_range_last()});
    if constexpr (GraphViewType::is_multi_gpu) {
      num_invalids = host_scalar_allreduce(
        handle.get_comms(), num_invalids, raft::comms::op_t::SUM, handle.get_stream());
    }
    CUGRAPH_EXPECTS(num_invalids == 0,
                    "Invalid input argument: invalid or non-local vertices in [vertex_first, "
                    "vertex_first + cuda::std::distance(input_first, input_last)).");
  }

  if constexpr (cugraph::has_packed_bool_element<typename VertexValueOutputWrapper::value_iterator,
                                                 typename VertexValueOutputWrapper::value_type>()) {
    auto num_values  = static_cast<size_t>(thrust::distance(input_first, input_last));
    auto device_view = detail::vertex_property_device_view_t{vertex_value_output};
    thrust::for_each(handle.get_thrust_policy(),
                     thrust::make_counting_iterator(size_t{0}),
                     thrust::make_counting_iterator(num_values),
                     [device_view,
                      v_first = graph_view.local_vertex_partition_range_first(),
                      input_first,
                      vertex_first] __device__(size_t i) {
                       device_view.set(*(vertex_first + i) - v_first, *(input_first + i));
                     });
  } else {
    auto map_first = cuda::make_transform_iterator(
      vertex_first,
      detail::shift_left_t<vertex_t>{graph_view.local_vertex_partition_range_first()});
    cugraph::scatter(handle.get_thrust_policy(),
                     input_first,
                     input_last,
                     map_first,
                     vertex_value_output.value_first());
  }
}

}  // namespace CUGRAPH_EXPORT cugraph
