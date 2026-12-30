/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "structure/detail/structure_utils.cuh"

#include <cugraph/graph.hpp>
#include <cugraph/graph_functions.hpp>
#include <cugraph/utilities/error.hpp>

#include <raft/core/handle.hpp>

#include <rmm/device_uvector.hpp>

#include <cassert>
#include <optional>
#include <tuple>
#include <variant>
#include <vector>

namespace cugraph {

namespace {

template <typename vertex_t,
          typename edge_t,
          typename weight_t,
          bool store_transposed,
          bool multi_gpu>
std::tuple<graph_t<vertex_t, edge_t, store_transposed, multi_gpu>,
           std::optional<edge_property_t<edge_t, weight_t>>,
           std::optional<vertex_property_t<vertex_t, vertex_t>>>
symmetrize_graph_impl(raft::handle_t const& handle,
                      rmm::device_uvector<vertex_t>&& vertices,
                      rmm::device_uvector<vertex_t>&& edgelist_srcs,
                      rmm::device_uvector<vertex_t>&& edgelist_dsts,
                      std::vector<arithmetic_device_uvector_t>&& edgelist_edge_properties,
                      bool is_multigraph,
                      bool renumber,
                      bool reciprocal,
                      bool do_expensive_check)
{
  std::optional<rmm::device_uvector<weight_t>> edgelist_weights{std::nullopt};
  assert(edgelist_edge_properties.empty() ||
         ((edgelist_edge_properties.size() == 1) &&
          std::holds_alternative<rmm::device_uvector<weight_t>>(edgelist_edge_properties[0])));
  if (!edgelist_edge_properties.empty()) {
    edgelist_weights =
      std::move(std::get<rmm::device_uvector<weight_t>>(edgelist_edge_properties[0]));
  }
  std::tie(edgelist_srcs,
           edgelist_dsts,
           edgelist_weights,
           std::ignore,
           std::ignore,
           std::ignore,
           std::ignore) =
    symmetrize_edgelist<vertex_t, edge_t, weight_t, int32_t, int32_t, store_transposed, multi_gpu>(
      handle,
      std::move(edgelist_srcs),
      std::move(edgelist_dsts),
      std::move(edgelist_weights),
      std::nullopt,
      std::nullopt,
      std::nullopt,
      std::nullopt,
      reciprocal,
      do_expensive_check);
  if (edgelist_weights) { edgelist_edge_properties[0] = std::move(*edgelist_weights); }

  auto [new_graph, new_edge_properties, new_renumber_map] =
    create_graph<vertex_t, edge_t, store_transposed, multi_gpu>(
      handle,
      std::make_optional(std::move(vertices)),
      std::move(edgelist_srcs),
      std::move(edgelist_dsts),
      std::move(edgelist_edge_properties),
      graph_properties_t{true, is_multigraph},
      renumber,
      std::nullopt,
      std::nullopt,
      do_expensive_check);

  return std::make_tuple(std::move(new_graph),
                         !new_edge_properties.empty()
                           ? std::make_optional<edge_property_t<edge_t, weight_t>>(std::move(
                               std::get<edge_property_t<edge_t, weight_t>>(new_edge_properties[0])))
                           : std::nullopt,
                         std::move(new_renumber_map));
}

}  // namespace

template <typename vertex_t,
          typename edge_t,
          typename weight_t,
          bool store_transposed,
          bool multi_gpu>
std::tuple<graph_t<vertex_t, edge_t, store_transposed, multi_gpu>,
           std::optional<edge_property_t<edge_t, weight_t>>,
           std::optional<vertex_property_t<vertex_t, vertex_t>>>
symmetrize_graph(raft::handle_t const& handle,
                 graph_t<vertex_t, edge_t, store_transposed, multi_gpu>&& graph,
                 std::optional<edge_property_t<edge_t, weight_t>>&& edge_weights,
                 std::optional<vertex_property_t<vertex_t, vertex_t>>&& renumber_map,
                 bool renumber,
                 bool reciprocal,
                 bool do_expensive_check)
{
  CUGRAPH_EXPECTS(renumber || !multi_gpu,
                  "Invalid input argument: renumber should be true if multi-GPU.");

  if (graph.is_symmetric() && (renumber == renumber_map.has_value())) {
    return std::make_tuple(std::move(graph), std::move(edge_weights), std::move(renumber_map));
  }

  auto graph_view        = graph.view();
  auto is_multigraph     = graph_view.is_multigraph();
  auto renumber_map_view = renumber_map ? std::make_optional(renumber_map->view()) : std::nullopt;
  auto [edgelist_srcs, edgelist_dsts, edgelist_edge_properties] = decompress_to_edgelist(
    handle,
    graph_view,
    edge_weights ? std::vector<edge_arithmetic_property_view_t<edge_t>>{edge_weights->view()}
                 : std::vector<edge_arithmetic_property_view_t<edge_t>>{},
    renumber_map_view);
  auto vertices = detail::retrieve_vertex_list(handle, graph_view, renumber_map_view);
  graph         = graph_t<vertex_t, edge_t, store_transposed, multi_gpu>(handle);
  edge_weights  = std::nullopt;
  renumber_map  = std::nullopt;

  return symmetrize_graph_impl<vertex_t, edge_t, weight_t, store_transposed, multi_gpu>(
    handle,
    std::move(vertices),
    std::move(edgelist_srcs),
    std::move(edgelist_dsts),
    std::move(edgelist_edge_properties),
    is_multigraph,
    renumber,
    reciprocal,
    do_expensive_check);
}

template <typename vertex_t,
          typename edge_t,
          typename weight_t,
          bool store_transposed,
          bool multi_gpu>
std::tuple<graph_t<vertex_t, edge_t, store_transposed, multi_gpu>,
           std::optional<edge_property_t<edge_t, weight_t>>,
           std::optional<vertex_property_t<vertex_t, vertex_t>>>
symmetrize_graph(raft::handle_t const& handle,
                 graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
                 std::optional<edge_property_view_t<edge_t, weight_t const*>> edge_weight_view,
                 std::optional<vertex_property_view_t<vertex_t, vertex_t const*>> renumber_map,
                 bool renumber,
                 bool reciprocal,
                 bool do_expensive_check)
{
  CUGRAPH_EXPECTS(renumber || !multi_gpu,
                  "Invalid input argument: renumber should be true if multi-GPU.");

  auto [edgelist_srcs, edgelist_dsts, edgelist_edge_properties] = decompress_to_edgelist(
    handle,
    graph_view,
    edge_weight_view ? std::vector<edge_arithmetic_property_view_t<edge_t>>{*edge_weight_view}
                     : std::vector<edge_arithmetic_property_view_t<edge_t>>{},
    renumber_map);
  auto vertices = detail::retrieve_vertex_list(handle, graph_view, renumber_map);

  return symmetrize_graph_impl<vertex_t, edge_t, weight_t, store_transposed, multi_gpu>(
    handle,
    std::move(vertices),
    std::move(edgelist_srcs),
    std::move(edgelist_dsts),
    std::move(edgelist_edge_properties),
    graph_view.is_multigraph(),
    renumber,
    reciprocal,
    do_expensive_check);
}

template <typename vertex_t,
          typename edge_t,
          typename weight_t,
          bool store_transposed,
          bool multi_gpu>
std::tuple<graph_t<vertex_t, edge_t, store_transposed, multi_gpu>,
           std::optional<edge_property_t<edge_t, weight_t>>,
           std::optional<rmm::device_uvector<vertex_t>>>
symmetrize_graph(raft::handle_t const& handle,
                 graph_t<vertex_t, edge_t, store_transposed, multi_gpu>&& graph,
                 std::optional<edge_property_t<edge_t, weight_t>>&& edge_weights,
                 std::optional<rmm::device_uvector<vertex_t>>&& renumber_map,
                 bool reciprocal,
                 bool do_expensive_check)
{
  auto renumber = renumber_map.has_value();
  auto [new_graph, new_edge_weights, new_renumber_map] =
    symmetrize_graph<vertex_t, edge_t, weight_t, store_transposed, multi_gpu>(
      handle,
      std::move(graph),
      std::move(edge_weights),
      renumber_map ? std::make_optional(vertex_property_t<vertex_t, vertex_t>(
                       std::move(*renumber_map), static_cast<vertex_t>(renumber_map->size())))
                   : std::nullopt,
      renumber,
      reciprocal,
      do_expensive_check);
  return std::make_tuple(
    std::move(new_graph),
    std::move(new_edge_weights),
    new_renumber_map ? std::make_optional(new_renumber_map->release_buffer()) : std::nullopt);
}

}  // namespace cugraph
