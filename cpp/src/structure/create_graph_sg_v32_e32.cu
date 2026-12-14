/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "create_graph_impl.cuh"

#include <cugraph/export.hpp>

namespace cugraph {

// explicit instantiations

template CUGRAPH_EXPORT std::tuple<graph_t<int32_t, int32_t, false, false>,
                                   std::vector<edge_arithmetic_property_t<int32_t>>,
                                   std::optional<vertex_property_t<int32_t, int32_t>>>
create_graph<int32_t, int32_t, false, false>(
  raft::handle_t const& handle,
  std::optional<rmm::device_uvector<int32_t>>&& vertices,
  rmm::device_uvector<int32_t>&& edgelist_srcs,
  rmm::device_uvector<int32_t>&& edgelist_dsts,
  std::vector<arithmetic_device_uvector_t>&& edgelist_edge_properties,
  graph_properties_t graph_properties,
  bool renumber,
  std::optional<large_buffer_type_t> large_vertex_buffer_type,
  std::optional<large_buffer_type_t> large_edge_buffer_type,
  bool do_expensive_check);

template CUGRAPH_EXPORT std::tuple<graph_t<int32_t, int32_t, true, false>,
                                   std::vector<edge_arithmetic_property_t<int32_t>>,
                                   std::optional<vertex_property_t<int32_t, int32_t>>>
create_graph<int32_t, int32_t, true, false>(
  raft::handle_t const& handle,
  std::optional<rmm::device_uvector<int32_t>>&& vertices,
  rmm::device_uvector<int32_t>&& edgelist_srcs,
  rmm::device_uvector<int32_t>&& edgelist_dsts,
  std::vector<arithmetic_device_uvector_t>&& edgelist_edge_properties,
  graph_properties_t graph_properties,
  bool renumber,
  std::optional<large_buffer_type_t> large_vertex_buffer_type,
  std::optional<large_buffer_type_t> large_edge_buffer_type,
  bool do_expensive_check);

template CUGRAPH_EXPORT std::tuple<graph_t<int32_t, int32_t, false, false>,
                                   std::vector<edge_arithmetic_property_t<int32_t>>,
                                   std::optional<vertex_property_t<int32_t, int32_t>>>
create_graph<int32_t, int32_t, false, false>(
  raft::handle_t const& handle,
  std::optional<rmm::device_uvector<int32_t>>&& vertices,
  std::vector<rmm::device_uvector<int32_t>>&& edgelist_srcs,
  std::vector<rmm::device_uvector<int32_t>>&& edgelist_dsts,
  std::vector<std::vector<arithmetic_device_uvector_t>>&& edgelist_edge_properties,
  graph_properties_t graph_properties,
  bool renumber,
  std::optional<large_buffer_type_t> large_vertex_buffer_type,
  std::optional<large_buffer_type_t> large_edge_buffer_type,
  bool do_expensive_check);

template CUGRAPH_EXPORT std::tuple<graph_t<int32_t, int32_t, true, false>,
                                   std::vector<edge_arithmetic_property_t<int32_t>>,
                                   std::optional<vertex_property_t<int32_t, int32_t>>>
create_graph<int32_t, int32_t, true, false>(
  raft::handle_t const& handle,
  std::optional<rmm::device_uvector<int32_t>>&& vertices,
  std::vector<rmm::device_uvector<int32_t>>&& edgelist_srcs,
  std::vector<rmm::device_uvector<int32_t>>&& edgelist_dsts,
  std::vector<std::vector<arithmetic_device_uvector_t>>&& edgelist_edge_properties,
  graph_properties_t graph_properties,
  bool renumber,
  std::optional<large_buffer_type_t> large_vertex_buffer_type,
  std::optional<large_buffer_type_t> large_edge_buffer_type,
  bool do_expensive_check);

template CUGRAPH_EXPORT std::tuple<graph_t<int32_t, int32_t, false, false, true>,
                                   std::vector<edge_arithmetic_property_t<int32_t, true>>,
                                   std::optional<vertex_property_t<int32_t, int32_t>>>
create_graph<int32_t, int32_t, false, false, true>(
  raft::handle_t const& handle,
  std::optional<rmm::device_uvector<int32_t>>&& vertices,
  rmm::device_uvector<int32_t>&& edgelist_srcs,
  rmm::device_uvector<int32_t>&& edgelist_dsts,
  std::vector<arithmetic_device_uvector_t>&& edgelist_edge_properties,
  graph_properties_t graph_properties,
  bool renumber,
  std::optional<large_buffer_type_t> large_vertex_buffer_type,
  std::optional<large_buffer_type_t> large_edge_buffer_type,
  bool do_expensive_check);

template CUGRAPH_EXPORT std::tuple<graph_t<int32_t, int32_t, true, false, true>,
                                   std::vector<edge_arithmetic_property_t<int32_t, true>>,
                                   std::optional<vertex_property_t<int32_t, int32_t>>>
create_graph<int32_t, int32_t, true, false, true>(
  raft::handle_t const& handle,
  std::optional<rmm::device_uvector<int32_t>>&& vertices,
  rmm::device_uvector<int32_t>&& edgelist_srcs,
  rmm::device_uvector<int32_t>&& edgelist_dsts,
  std::vector<arithmetic_device_uvector_t>&& edgelist_edge_properties,
  graph_properties_t graph_properties,
  bool renumber,
  std::optional<large_buffer_type_t> large_vertex_buffer_type,
  std::optional<large_buffer_type_t> large_edge_buffer_type,
  bool do_expensive_check);

template CUGRAPH_EXPORT std::tuple<graph_t<int32_t, int32_t, false, false, true>,
                                   std::vector<edge_arithmetic_property_t<int32_t, true>>,
                                   std::optional<vertex_property_t<int32_t, int32_t>>>
create_graph<int32_t, int32_t, false, false, true>(
  raft::handle_t const& handle,
  std::optional<rmm::device_uvector<int32_t>>&& vertices,
  std::vector<rmm::device_uvector<int32_t>>&& edgelist_srcs,
  std::vector<rmm::device_uvector<int32_t>>&& edgelist_dsts,
  std::vector<std::vector<arithmetic_device_uvector_t>>&& edgelist_edge_properties,
  graph_properties_t graph_properties,
  bool renumber,
  std::optional<large_buffer_type_t> large_vertex_buffer_type,
  std::optional<large_buffer_type_t> large_edge_buffer_type,
  bool do_expensive_check);

template CUGRAPH_EXPORT std::tuple<graph_t<int32_t, int32_t, true, false, true>,
                                   std::vector<edge_arithmetic_property_t<int32_t, true>>,
                                   std::optional<vertex_property_t<int32_t, int32_t>>>
create_graph<int32_t, int32_t, true, false, true>(
  raft::handle_t const& handle,
  std::optional<rmm::device_uvector<int32_t>>&& vertices,
  std::vector<rmm::device_uvector<int32_t>>&& edgelist_srcs,
  std::vector<rmm::device_uvector<int32_t>>&& edgelist_dsts,
  std::vector<std::vector<arithmetic_device_uvector_t>>&& edgelist_edge_properties,
  graph_properties_t graph_properties,
  bool renumber,
  std::optional<large_buffer_type_t> large_vertex_buffer_type,
  std::optional<large_buffer_type_t> large_edge_buffer_type,
  bool do_expensive_check);

template CUGRAPH_EXPORT std::tuple<graph_t<int32_t, int32_t, false, false>,
                                   std::vector<edge_arithmetic_property_t<int32_t>>,
                                   std::optional<rmm::device_uvector<int32_t>>>
create_graph_from_edgelist<int32_t, int32_t, false, false>(
  raft::handle_t const& handle,
  std::optional<rmm::device_uvector<int32_t>>&& vertices,
  rmm::device_uvector<int32_t>&& edgelist_srcs,
  rmm::device_uvector<int32_t>&& edgelist_dsts,
  std::vector<arithmetic_device_uvector_t>&& edgelist_edge_properties,
  graph_properties_t graph_properties,
  bool renumber,
  std::optional<large_buffer_type_t> large_vertex_buffer_type,
  std::optional<large_buffer_type_t> large_edge_buffer_type,
  bool do_expensive_check);

template CUGRAPH_EXPORT std::tuple<graph_t<int32_t, int32_t, true, false>,
                                   std::vector<edge_arithmetic_property_t<int32_t>>,
                                   std::optional<rmm::device_uvector<int32_t>>>
create_graph_from_edgelist<int32_t, int32_t, true, false>(
  raft::handle_t const& handle,
  std::optional<rmm::device_uvector<int32_t>>&& vertices,
  rmm::device_uvector<int32_t>&& edgelist_srcs,
  rmm::device_uvector<int32_t>&& edgelist_dsts,
  std::vector<arithmetic_device_uvector_t>&& edgelist_edge_properties,
  graph_properties_t graph_properties,
  bool renumber,
  std::optional<large_buffer_type_t> large_vertex_buffer_type,
  std::optional<large_buffer_type_t> large_edge_buffer_type,
  bool do_expensive_check);

template CUGRAPH_EXPORT std::tuple<graph_t<int32_t, int32_t, false, false>,
                                   std::vector<edge_arithmetic_property_t<int32_t>>,
                                   std::optional<rmm::device_uvector<int32_t>>>
create_graph_from_edgelist<int32_t, int32_t, false, false>(
  raft::handle_t const& handle,
  std::optional<rmm::device_uvector<int32_t>>&& vertices,
  std::vector<rmm::device_uvector<int32_t>>&& edgelist_srcs,
  std::vector<rmm::device_uvector<int32_t>>&& edgelist_dsts,
  std::vector<std::vector<arithmetic_device_uvector_t>>&& edgelist_edge_properties,
  graph_properties_t graph_properties,
  bool renumber,
  std::optional<large_buffer_type_t> large_vertex_buffer_type,
  std::optional<large_buffer_type_t> large_edge_buffer_type,
  bool do_expensive_check);

template CUGRAPH_EXPORT std::tuple<graph_t<int32_t, int32_t, true, false>,
                                   std::vector<edge_arithmetic_property_t<int32_t>>,
                                   std::optional<rmm::device_uvector<int32_t>>>
create_graph_from_edgelist<int32_t, int32_t, true, false>(
  raft::handle_t const& handle,
  std::optional<rmm::device_uvector<int32_t>>&& vertices,
  std::vector<rmm::device_uvector<int32_t>>&& edgelist_srcs,
  std::vector<rmm::device_uvector<int32_t>>&& edgelist_dsts,
  std::vector<std::vector<arithmetic_device_uvector_t>>&& edgelist_edge_properties,
  graph_properties_t graph_properties,
  bool renumber,
  std::optional<large_buffer_type_t> large_vertex_buffer_type,
  std::optional<large_buffer_type_t> large_edge_buffer_type,
  bool do_expensive_check);

}  // namespace cugraph
