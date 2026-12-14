/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/*
 * Leiden community detection.
 *
 * Leiden reads a graph stored with store_transposed=false and declared symmetric
 * (is_symmetric=true at create_graph), and always runs with edge weights. A
 * missing weight property is replaced by an all-ones float32 property, matching the C API. The
 * flattened clustering is requested with compact_cluster_ids=true, so the labels are a dense range
 * [0, number of clusters) and never expose the internal (renumbered) vertex IDs.
 */
#include "cugraph_python.hpp"

#include <raft/util/cudart_utils.hpp>

#include <thrust/fill.h>

#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace cugraph_python {
namespace {

using leiden_result_t = std::tuple<device_array_t, device_array_t, std::size_t, double>;

template <typename weight_t,
          typename vertex_t,
          typename edge_t,
          bool store_transposed,
          bool multi_gpu>
leiden_result_t leiden_with_weights(
  graph_instance_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph,
  rng_state_t& rng_state,
  std::optional<cugraph::edge_property_view_t<edge_t, weight_t const*>> edge_weight_view,
  std::size_t max_level,
  double resolution,
  double theta,
  bool do_expensive_check)
{
  static_assert(!store_transposed, "leiden reads a graph stored with store_transposed=false");

  auto& handle           = graph.context->handle;
  auto stream            = handle.get_stream();
  auto view              = graph.native.view();
  auto const& number_map = *graph.number_map;

  auto [clustering, num_levels, modularity] =
    cugraph::leiden<vertex_t, edge_t, weight_t, multi_gpu>(handle,
                                                           rng_state.state(),
                                                           view,
                                                           std::move(edge_weight_view),
                                                           /*compact_cluster_ids=*/true,
                                                           max_level,
                                                           static_cast<weight_t>(resolution),
                                                           static_cast<weight_t>(theta),
                                                           do_expensive_check);

  auto vertices = std::make_shared<rmm::device_uvector<vertex_t>>(number_map.size(), stream);
  raft::copy(vertices->data(), number_map.data(), number_map.size(), stream);

  auto clusters = std::make_shared<rmm::device_uvector<vertex_t>>(clustering.release_buffer());

  handle.sync_stream();
  return {device_array_t{std::move(vertices)},
          device_array_t{std::move(clusters)},
          num_levels,
          static_cast<double>(modularity)};
}

// Leiden has no unweighted overload: give it a constant weight of one on every edge.
template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
leiden_result_t leiden_unweighted(
  graph_instance_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph,
  rng_state_t& rng_state,
  std::size_t max_level,
  double resolution,
  double theta,
  bool do_expensive_check)
{
  auto& handle = graph.context->handle;
  auto view    = graph.native.view();

  rmm::device_uvector<float> ones(
    static_cast<std::size_t>(view.local_edge_partition_view(0).number_of_edges()),
    handle.get_stream());
  thrust::fill(handle.get_thrust_policy(), ones.begin(), ones.end(), 1.0f);
  std::vector<rmm::device_uvector<float>> buffers;
  buffers.push_back(std::move(ones));
  cugraph::edge_property_t<edge_t, float> property(std::move(buffers));

  return leiden_with_weights<float>(
    graph,
    rng_state,
    std::make_optional(property.view()),
    max_level,
    resolution,
    theta,
    do_expensive_check);
}

template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
leiden_result_t leiden_impl(
  graph_instance_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph,
  rng_state_t& rng_state,
  std::optional<edge_property_t> const& weights,
  std::size_t max_level,
  double resolution,
  double theta,
  bool do_expensive_check)
{
  if constexpr (store_transposed) {
    throw std::invalid_argument("leiden: requires a graph created with store_transposed=false");
  } else {
    // Leiden is defined for undirected graphs. Whether the edge list really is symmetric is
    // create_graph's job (do_expensive_check); here the user's declaration is trusted.
    if (!graph.native.view().is_symmetric()) {
      throw std::invalid_argument(
        "leiden: requires a graph created with is_symmetric=True (an undirected graph, with every "
        "edge listed in both directions)");
    }
    if (max_level < 1) { throw std::invalid_argument("leiden: max_level must be at least 1"); }
    if (!(resolution > 0.0) || !std::isfinite(resolution)) {
      throw std::invalid_argument("leiden: resolution must be positive and finite");
    }
    if (!(theta > 0.0) || !std::isfinite(theta)) {
      throw std::invalid_argument("leiden: theta must be positive and finite");
    }
    if (!graph.number_map) {
      throw std::logic_error("leiden: graph has no number map (renumbering disabled)");
    }
    if (!weights) { return leiden_unweighted(
        graph, rng_state, max_level, resolution, theta, do_expensive_check); }

    auto const* handle = std::get_if<edge_property_handle_t<edge_t>>(&weights->impl);
    if (handle == nullptr) {
      throw std::invalid_argument("leiden: edge property type does not match the graph");
    }
    if (handle->state->graph_id != graph.graph_id) {
      throw std::invalid_argument("leiden: edge property was created for a different graph");
    }
    return std::visit(
      [&](auto const& property) -> leiden_result_t {
        using property_t = std::decay_t<decltype(property)>;
        if constexpr (std::is_same_v<property_t, std::monostate>) {
          throw std::invalid_argument("leiden: edge property is empty");
        } else {
          using weight_t = typename property_t::value_type;
          if constexpr (std::is_same_v<weight_t, float> || std::is_same_v<weight_t, double>) {
            return leiden_with_weights<weight_t>(graph,
                                                 rng_state,
                                                 std::make_optional(property.view()),
                                                 max_level,
                                                 resolution,
                                                 theta,
                                                 do_expensive_check);
          } else {
            throw std::invalid_argument("leiden: edge weights must be float32 or float64");
          }
        }
      },
      handle->state->values[handle->index]);
  }
}

}  // namespace

std::tuple<device_array_t, device_array_t, std::size_t, double> leiden(
  graph_t const& graph,
  rng_state_t& rng_state,
  std::optional<edge_property_t> weights,
  std::size_t max_level,
  double resolution,
  double theta,
  bool do_expensive_check)
{
  return std::visit(
    [&](auto const& instance) -> leiden_result_t {
      return leiden_impl(
        instance, rng_state, weights, max_level, resolution, theta, do_expensive_check);
    },
    graph.impl);
}

}  // namespace cugraph_python
