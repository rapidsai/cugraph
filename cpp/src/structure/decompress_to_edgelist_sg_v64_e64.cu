/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "structure/decompress_to_edgelist_impl.cuh"

#include <cugraph/export.hpp>

namespace cugraph {

// SG instantiation

template CUGRAPH_EXPORT std::tuple<rmm::device_uvector<int64_t>,
                                   rmm::device_uvector<int64_t>,
                                   std::optional<rmm::device_uvector<float>>,
                                   std::optional<rmm::device_uvector<int64_t>>,
                                   std::optional<rmm::device_uvector<int32_t>>>
decompress_to_edgelist<int64_t, int64_t, float, int32_t, false, false>(
  raft::handle_t const& handle,
  graph_view_t<int64_t, int64_t, false, false> const& graph_view,
  std::optional<edge_property_view_t<int64_t, float const*>> edge_weight_view,
  std::optional<edge_property_view_t<int64_t, int64_t const*>> edge_id_view,
  std::optional<edge_property_view_t<int64_t, int32_t const*>> edge_type_view,
  std::optional<raft::device_span<int64_t const>> renumber_map,
  std::optional<large_buffer_type_t> large_buffer_type,
  bool do_expensive_check);

template CUGRAPH_EXPORT std::tuple<rmm::device_uvector<int64_t>,
                                   rmm::device_uvector<int64_t>,
                                   std::optional<rmm::device_uvector<float>>,
                                   std::optional<rmm::device_uvector<int64_t>>,
                                   std::optional<rmm::device_uvector<int32_t>>>
decompress_to_edgelist<int64_t, int64_t, float, int32_t, true, false>(
  raft::handle_t const& handle,
  graph_view_t<int64_t, int64_t, true, false> const& graph_view,
  std::optional<edge_property_view_t<int64_t, float const*>> edge_weight_view,
  std::optional<edge_property_view_t<int64_t, int64_t const*>> edge_id_view,
  std::optional<edge_property_view_t<int64_t, int32_t const*>> edge_type_view,
  std::optional<raft::device_span<int64_t const>> renumber_map,
  std::optional<large_buffer_type_t> large_buffer_type,
  bool do_expensive_check);

template CUGRAPH_EXPORT std::tuple<rmm::device_uvector<int64_t>,
                                   rmm::device_uvector<int64_t>,
                                   std::optional<rmm::device_uvector<double>>,
                                   std::optional<rmm::device_uvector<int64_t>>,
                                   std::optional<rmm::device_uvector<int32_t>>>
decompress_to_edgelist<int64_t, int64_t, double, int32_t, false, false>(
  raft::handle_t const& handle,
  graph_view_t<int64_t, int64_t, false, false> const& graph_view,
  std::optional<edge_property_view_t<int64_t, double const*>> edge_weight_view,
  std::optional<edge_property_view_t<int64_t, int64_t const*>> edge_id_view,
  std::optional<edge_property_view_t<int64_t, int32_t const*>> edge_type_view,
  std::optional<raft::device_span<int64_t const>> renumber_map,
  std::optional<large_buffer_type_t> large_buffer_type,
  bool do_expensive_check);

template CUGRAPH_EXPORT std::tuple<rmm::device_uvector<int64_t>,
                                   rmm::device_uvector<int64_t>,
                                   std::optional<rmm::device_uvector<double>>,
                                   std::optional<rmm::device_uvector<int64_t>>,
                                   std::optional<rmm::device_uvector<int32_t>>>
decompress_to_edgelist<int64_t, int64_t, double, int32_t, true, false>(
  raft::handle_t const& handle,
  graph_view_t<int64_t, int64_t, true, false> const& graph_view,
  std::optional<edge_property_view_t<int64_t, double const*>> edge_weight_view,
  std::optional<edge_property_view_t<int64_t, int64_t const*>> edge_id_view,
  std::optional<edge_property_view_t<int64_t, int32_t const*>> edge_type_view,
  std::optional<raft::device_span<int64_t const>> renumber_map,
  std::optional<large_buffer_type_t> large_buffer_type,
  bool do_expensive_check);

template CUGRAPH_EXPORT std::tuple<rmm::device_uvector<int64_t>,
                                   rmm::device_uvector<int64_t>,
                                   std::vector<arithmetic_device_uvector_t>>
decompress_to_edgelist<int64_t, int64_t, false, false>(
  raft::handle_t const& handle,
  graph_view_t<int64_t, int64_t, false, false> const& graph_view,
  std::vector<edge_arithmetic_property_view_t<int64_t>> const& edge_property_views,
  std::optional<vertex_property_view_t<int64_t, int64_t const*>> renumber_map,
  std::optional<large_buffer_type_t> large_buffer_type,
  bool do_expensive_check);

template CUGRAPH_EXPORT std::tuple<rmm::device_uvector<int64_t>,
                                   rmm::device_uvector<int64_t>,
                                   std::vector<arithmetic_device_uvector_t>>
decompress_to_edgelist<int64_t, int64_t, true, false>(
  raft::handle_t const& handle,
  graph_view_t<int64_t, int64_t, true, false> const& graph_view,
  std::vector<edge_arithmetic_property_view_t<int64_t>> const& edge_property_views,
  std::optional<vertex_property_view_t<int64_t, int64_t const*>> renumber_map,
  std::optional<large_buffer_type_t> large_buffer_type,
  bool do_expensive_check);

template CUGRAPH_EXPORT std::tuple<rmm::device_uvector<int64_t>,
                                   rmm::device_uvector<int64_t>,
                                   std::vector<arithmetic_device_uvector_t>>
decompress_to_edgelist<int64_t, int64_t, false, false, true>(
  raft::handle_t const& handle,
  graph_view_t<int64_t, int64_t, false, false, true> const& graph_view,
  std::vector<edge_arithmetic_property_view_t<int64_t, true>> const& edge_property_views,
  std::optional<vertex_property_view_t<int64_t, int64_t const*>> renumber_map,
  std::optional<large_buffer_type_t> large_buffer_type,
  bool do_expensive_check);

template CUGRAPH_EXPORT std::tuple<rmm::device_uvector<int64_t>,
                                   rmm::device_uvector<int64_t>,
                                   std::vector<arithmetic_device_uvector_t>>
decompress_to_edgelist<int64_t, int64_t, true, false, true>(
  raft::handle_t const& handle,
  graph_view_t<int64_t, int64_t, true, false, true> const& graph_view,
  std::vector<edge_arithmetic_property_view_t<int64_t, true>> const& edge_property_views,
  std::optional<vertex_property_view_t<int64_t, int64_t const*>> renumber_map,
  std::optional<large_buffer_type_t> large_buffer_type,
  bool do_expensive_check);

}  // namespace cugraph
