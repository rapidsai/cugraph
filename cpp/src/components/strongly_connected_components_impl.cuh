/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
 */
#pragma once

#include <cugraph/algorithms.hpp>
#include <cugraph/arithmetic_variant_types.hpp>
#include <cugraph/edge_property.hpp>
#include <cugraph/edge_src_dst_property.hpp>
#include <cugraph/graph.hpp>
#include <cugraph/graph_functions.hpp>
#include <cugraph/graph_view.hpp>
#include <cugraph/prims/extract_transform_if_v.cuh>
#include <cugraph/prims/fill_v.cuh>
#include <cugraph/prims/gather_v.cuh>
#include <cugraph/prims/make_initialized_edge_property.cuh>
#include <cugraph/prims/reduce_op.cuh>
#include <cugraph/prims/scatter_v.cuh>
#include <cugraph/prims/transform_e.cuh>
#include <cugraph/prims/transform_reduce_if_v_frontier_outgoing_e_by_dst.cuh>
#include <cugraph/prims/transform_reduce_v.cuh>
#include <cugraph/prims/transform_v.cuh>
#include <cugraph/prims/update_edge_src_dst_property.cuh>
#include <cugraph/prims/update_v_frontier.cuh>
#include <cugraph/prims/vertex_frontier.cuh>
#include <cugraph/shuffle_functions.hpp>
#include <cugraph/utilities/collect_comm.cuh>
#include <cugraph/utilities/error.hpp>
#include <cugraph/utilities/host_scalar_comm.hpp>
#include <cugraph/utilities/thrust_wrappers/sequence.hpp>
#include <cugraph/utilities/thrust_wrappers/sort.hpp>
#include <cugraph/vertex_property.hpp>
#include <cugraph/vertex_property_device_view.cuh>

#include <raft/core/device_span.hpp>
#include <raft/core/handle.hpp>

#include <rmm/device_uvector.hpp>

#include <cuda/std/iterator>
#include <cuda/std/optional>
#include <cuda/std/tuple>
#include <thrust/copy.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/partition.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace cugraph {
namespace detail {

// Gather arbitrary internal vertex IDs, including remote owners in MG. Every
// rank must participate even if its local query range is empty.
template <typename GraphViewType, typename VertexIterator, typename VertexValueInputWrapper>
rmm::device_uvector<typename VertexValueInputWrapper::value_type> collect_vertex_values(
  raft::handle_t const& handle,
  GraphViewType const& graph_view,
  VertexIterator vertex_first,
  VertexIterator vertex_last,
  VertexValueInputWrapper values)
{
  if constexpr (GraphViewType::is_multi_gpu) {
    return collect_values_for_int_vertices(handle,
                                           vertex_first,
                                           vertex_last,
                                           values.value_first(),
                                           graph_view.vertex_partition_range_lasts(),
                                           graph_view.local_vertex_partition_range_first());
  } else {
    rmm::device_uvector<typename VertexValueInputWrapper::value_type> result(
      cuda::std::distance(vertex_first, vertex_last), handle.get_stream());
    gather_v(handle, graph_view, vertex_first, vertex_last, values, result.begin());
    return result;
  }
}

// Return a mask that keeps only the currently unmasked edges for which keep_op returns true.
template <typename GraphViewType, typename VertexValueInputWrapper, typename KeepOp>
edge_property_t<typename GraphViewType::edge_type, bool> cut_edges(raft::handle_t const& handle,
                                                                   GraphViewType const& graph_view,
                                                                   VertexValueInputWrapper values,
                                                                   KeepOp keep_op)
{
  using vertex_t     = typename GraphViewType::vertex_type;
  using value_t      = typename VertexValueInputWrapper::value_type;
  auto new_edge_mask = make_initialized_edge_property(handle, graph_view, false);
  if constexpr (GraphViewType::is_multi_gpu) {
    edge_src_property_t<vertex_t, value_t> source_values(handle, graph_view);
    edge_dst_property_t<vertex_t, value_t> destination_values(handle, graph_view);
    update_edge_src_property(handle, graph_view, values, source_values.mutable_view());
    update_edge_dst_property(handle, graph_view, values, destination_values.mutable_view());
    transform_e(handle,
                graph_view,
                source_values.view(),
                destination_values.view(),
                edge_dummy_property_t{}.view(),
                keep_op,
                new_edge_mask.mutable_view());
  } else {
    transform_e(handle,
                graph_view,
                make_edge_src_property_view(graph_view, values),
                make_edge_dst_property_view(graph_view, values),
                edge_dummy_property_t{}.view(),
                keep_op,
                new_edge_mask.mutable_view());
  }
  return new_edge_mask;
}

// Cache endpoint signatures for one round; subsequent steps publish only changed owner signatures.
template <typename GraphViewType>
struct edge_src_dst_sig_cache_t {
  using vertex_t = typename GraphViewType::vertex_type;
  edge_src_property_t<vertex_t, vertex_t> edge_src_sigs;
  edge_dst_property_t<vertex_t, vertex_t> edge_dst_sigs;
  bool initialized{false};

  edge_src_dst_sig_cache_t(raft::handle_t const& handle, GraphViewType const& graph_view)
    : edge_src_sigs(GraphViewType::is_multi_gpu
                      ? edge_src_property_t<vertex_t, vertex_t>(handle, graph_view)
                      : edge_src_property_t<vertex_t, vertex_t>(handle)),
      edge_dst_sigs(GraphViewType::is_multi_gpu
                      ? edge_dst_property_t<vertex_t, vertex_t>(handle, graph_view)
                      : edge_dst_property_t<vertex_t, vertex_t>(handle))
  {
  }
};

// Push each frontier vertex's signature along unmasked edges to neighbors with a smaller signature.
// Each vertex keeps the largest received value, and the vertices that changed form the next
// frontier.
template <typename GraphViewType, typename FrontierType>
void propagate_frontier(
  raft::handle_t const& handle,
  GraphViewType const& graph_view,
  FrontierType& frontier,
  vertex_property_t<typename GraphViewType::vertex_type, typename GraphViewType::vertex_type>& sigs,
  edge_src_dst_sig_cache_t<GraphViewType>& cache)
{
  using vertex_t = typename GraphViewType::vertex_type;
  if constexpr (GraphViewType::is_multi_gpu) {
    if (!cache.initialized) {
      update_edge_src_property(handle, graph_view, sigs.view(), cache.edge_src_sigs.mutable_view());
      update_edge_dst_property(handle, graph_view, sigs.view(), cache.edge_dst_sigs.mutable_view());
      cache.initialized = true;
    } else {
      auto& bucket = frontier.bucket(0);
      // The frontier contains every owner improved by the preceding traversal.
      // Load signatures here, after pointer jumping has updated those same owners.
      auto sig_first = thrust::make_transform_iterator(
        bucket.begin(),
        [sigs    = detail::vertex_property_device_view_t(sigs.view()),
         v_first = graph_view.local_vertex_partition_range_first()] __device__(vertex_t v)
          -> vertex_t { return sigs.get(v - v_first); });
      // Every rank participates, including ranks with an empty local frontier.
      update_edge_src_property(handle,
                               graph_view,
                               bucket.begin(),
                               bucket.end(),
                               sig_first,
                               cache.edge_src_sigs.mutable_view());
      update_edge_dst_property(handle,
                               graph_view,
                               bucket.begin(),
                               bucket.end(),
                               sig_first,
                               cache.edge_dst_sigs.mutable_view());
    }
  }
  auto [vertices, values] = cugraph::transform_reduce_if_v_frontier_outgoing_e_by_dst(
    handle,
    graph_view,
    frontier.bucket(0),
    GraphViewType::is_multi_gpu ? cache.edge_src_sigs.view()
                                : make_edge_src_property_view(graph_view, sigs.view()),
    GraphViewType::is_multi_gpu ? cache.edge_dst_sigs.view()
                                : make_edge_dst_property_view(graph_view, sigs.view()),
    edge_dummy_property_t{}.view(),
    [] __device__(auto, auto, vertex_t src_sig, auto, auto) -> vertex_t { return src_sig; },
    reduce_op::maximum<vertex_t>{},
    [] __device__(auto, auto, vertex_t src_sig, vertex_t dst_sig, auto) -> bool {
      return src_sig > dst_sig;
    });
  std::array<size_t, 1> next_buckets{1};
  cugraph::update_v_frontier(
    handle,
    graph_view,
    std::move(vertices),
    std::move(values),
    frontier,
    raft::host_span<size_t const>(next_buckets.data(), next_buckets.size()),
    vertex_dummy_property_t{}.view(),
    sigs.mutable_view(),
    [] __device__(auto, auto, vertex_t candidate)
      -> cuda::std::tuple<cuda::std::optional<size_t>, cuda::std::optional<vertex_t>> {
      return {size_t{1}, candidate};
    });
  frontier.bucket(0).clear();
  frontier.swap_buckets(0, 1);
}

// Pointer jumping on the forward graph: sigs[v] = sigs[sigs[v]].
template <typename GraphViewType>
void forward_shortcut(
  raft::handle_t const& handle,
  GraphViewType const& graph_view,
  raft::device_span<typename GraphViewType::vertex_type const> active,
  vertex_property_t<typename GraphViewType::vertex_type, typename GraphViewType::vertex_type>& sigs)
{
  using vertex_t   = typename GraphViewType::vertex_type;
  auto query_first = thrust::make_transform_iterator(
    active.begin(),
    [sigs    = detail::vertex_property_device_view_t(sigs.view()),
     v_first = graph_view.local_vertex_partition_range_first()] __device__(vertex_t v) -> vertex_t {
      return sigs.get(v - v_first);
    });
  auto shortcuts = collect_vertex_values(
    handle, graph_view, query_first, query_first + active.size(), sigs.view());
  scatter_v(
    handle, graph_view, shortcuts.begin(), shortcuts.end(), active.begin(), sigs.mutable_view());
}

// Pointer jumping on the backward graph. Signatures are forward-graph IDs, so each signature is
// translated to its backward-graph vertex before looking up that vertex's signature.
template <typename GraphViewType>
void backward_shortcut(
  raft::handle_t const& handle,
  GraphViewType const& graph_view,
  GraphViewType const& backward_graph_view,
  raft::device_span<typename GraphViewType::vertex_type const> active,
  vertex_property_t<typename GraphViewType::vertex_type, typename GraphViewType::vertex_type>& sigs,
  vertex_property_view_t<typename GraphViewType::vertex_type,
                         typename GraphViewType::vertex_type const*>
    forward_to_backward_renumber_map)
{
  using vertex_t   = typename GraphViewType::vertex_type;
  auto query_first = thrust::make_transform_iterator(
    active.begin(),
    [sigs    = detail::vertex_property_device_view_t(sigs.view()),
     v_first = backward_graph_view.local_vertex_partition_range_first()] __device__(vertex_t v)
      -> vertex_t { return sigs.get(v - v_first); });
  auto backward_queries = collect_vertex_values(
    handle, graph_view, query_first, query_first + active.size(), forward_to_backward_renumber_map);
  auto shortcuts = collect_vertex_values(
    handle, backward_graph_view, backward_queries.begin(), backward_queries.end(), sigs.view());
  scatter_v(handle,
            backward_graph_view,
            shortcuts.begin(),
            shortcuts.end(),
            active.begin(),
            sigs.mutable_view());
}

template <typename GraphViewType>
vertex_property_t<typename GraphViewType::vertex_type, typename GraphViewType::vertex_type>
strongly_connected_components_impl(raft::handle_t const& handle,
                                   GraphViewType const& graph_view,
                                   bool do_expensive_check)
{
  // This first runs forward and backward BFS from a high-degree seed (likely in the largest SCC) to
  // resolve the seed's SCC (Fleischer et al., IPDPS Workshops 2000), then resolves the remaining
  // SCCs with the ECL-SCC algorithm (Alabandi et al., SC 2023).

  // FIXME: Constructing the backward graph and running the forward and backward BFS dominate the
  // execution time. On a single GPU, backward graph construction takes 59% (LiveJournal), 82%
  // (R-MAT scale 26), and 16% (a circuit graph) of the total time, and the BFS calls take 15%, 5%,
  // and 71%, respectively. We defer further optimizations as the current performance is sufficient
  // for our major use cases, but we can revisit them once SCC becomes a performance bottleneck in
  // critical applications. Possible starting points:
  // 1. Optimize the backward graph construction.
  // 2. Compute reachability instead of BFS distances. Reachability does not need level-synchronous
  // traversal, which can expose more parallelism on large-diameter graphs.
  // 3. Run the ECL-SCC phase (steps 5-8) on the forward graph only, pulling with
  // per_v_transform_reduce_(if_)incoming_e. In our experiments, this reduced the main loop (step 8)
  // time by 40-55% when the seed's SCC is large and only a small number of vertices remain
  // unresolved. This can be slower on large-diameter graphs and if there is no giant SCC (or the
  // seed is not in the giant SCC).

  using vertex_t           = typename GraphViewType::vertex_type;
  using edge_t             = typename GraphViewType::edge_type;
  constexpr bool multi_gpu = GraphViewType::is_multi_gpu;

  static_assert(std::is_integral_v<vertex_t>);
  static_assert(!GraphViewType::is_storage_transposed, "SCC requires push storage.");

  // 1. Check input arguments

  CUGRAPH_EXPECTS(!graph_view.is_symmetric(),
                  "Invalid input argument: graph_view should be asymmetric (call "
                  "weakly_connected_components instead for symmetric graphs).");

  vertex_property_t<vertex_t, vertex_t> components(handle, graph_view);

  if (graph_view.number_of_vertices() == 0) { return components; }

  // 2. Construct backward graph

  graph_t<vertex_t, edge_t, false, multi_gpu> backward_graph(handle);
  std::optional<vertex_property_t<vertex_t, vertex_t>> backward_to_forward_renumber_map{
    std::nullopt};
  std::tie(backward_graph, std::ignore, backward_to_forward_renumber_map) =
    transpose_graph<vertex_t, edge_t, float, false, multi_gpu>(
      handle, graph_view, std::nullopt, std::nullopt, true, do_expensive_check);
  auto backward_graph_view = backward_graph.view();

  // 3. Build forward-to-backward map and pick a seed

  vertex_property_t<vertex_t, vertex_t> forward_to_backward_renumber_map(handle, graph_view);
  vertex_t seed{};
  {
    // 3.1. Compute in-degrees and forward_to_backward_renumber_map. Route backward IDs and backward
    // out-degrees to the corresponding forward owners to compute both simultaneously.

    vertex_property_t<vertex_t, edge_t> in_degrees(handle, graph_view);
    auto backward_out_degrees = compute_out_degrees(handle, backward_graph_view).release_buffer();
    if constexpr (multi_gpu) {
      rmm::device_uvector<vertex_t> forward_vs(
        backward_graph_view.local_vertex_partition_range_size(), handle.get_stream());
      rmm::device_uvector<vertex_t> backward_vs(
        backward_graph_view.local_vertex_partition_range_size(), handle.get_stream());
      thrust::copy(handle.get_thrust_policy(),
                   backward_to_forward_renumber_map->view().value_first(),
                   backward_to_forward_renumber_map->view().value_first() +
                     backward_to_forward_renumber_map->view().range_size(),
                   forward_vs.begin());
      cugraph::sequence(handle.get_thrust_policy(),
                        backward_vs.begin(),
                        backward_vs.end(),
                        backward_graph_view.local_vertex_partition_range_first());
      std::vector<arithmetic_device_uvector_t> properties;
      properties.push_back(std::move(backward_vs));
      properties.push_back(std::move(backward_out_degrees));
      std::tie(forward_vs, properties) =
        shuffle_int_vertices(handle,
                             std::move(forward_vs),
                             std::move(properties),
                             graph_view.vertex_partition_range_lasts());
      auto value_first =
        thrust::make_zip_iterator(std::get<rmm::device_uvector<vertex_t>>(properties[0]).begin(),
                                  std::get<rmm::device_uvector<edge_t>>(properties[1]).begin());
      scatter_v(
        handle,
        graph_view,
        value_first,
        value_first + forward_vs.size(),
        forward_vs.begin(),
        view_concat(forward_to_backward_renumber_map.mutable_view(), in_degrees.mutable_view()));
    } else {
      auto value_first = thrust::make_zip_iterator(thrust::make_counting_iterator(vertex_t{0}),
                                                   backward_out_degrees.begin());
      scatter_v(
        handle,
        graph_view,
        value_first,
        value_first + backward_graph_view.local_vertex_partition_range_size(),
        backward_to_forward_renumber_map->view().value_first(),
        view_concat(forward_to_backward_renumber_map.mutable_view(), in_degrees.mutable_view()));
    }

    // 3.2. Compute out-degrees and pick the vertex with the largest in-degree x out-degree as seed

    auto out_degrees = compute_out_degrees(handle, graph_view);
    seed             = cuda::std::get<1>(transform_reduce_v(
      handle,
      graph_view,
      view_concat(in_degrees.view(), out_degrees.view()),
      [] __device__(vertex_t v, auto pair) -> cuda::std::tuple<double, vertex_t> {
        return {static_cast<double>(cuda::std::get<0>(pair)) *
                  static_cast<double>(cuda::std::get<1>(pair)),
                v};
      },
      cuda::std::tuple<double, vertex_t>{std::numeric_limits<double>::lowest(),
                                                     std::numeric_limits<vertex_t>::lowest()},
      reduce_op::maximum<cuda::std::tuple<double, vertex_t>>{}));
  }

  // 4. Resolve the seed's SCC with forward and backward BFS. The vertices reached in both
  // directions form the seed's SCC. Every other SCC lies entirely within the vertices reached only
  // in the forward direction, only in the backward direction, or in neither, so cut the edges
  // between these partitions and the edges incident to the seed's SCC.

  auto forward_graph_view = graph_view;
  edge_property_t<edge_t, bool> forward_edge_mask(handle);
  edge_property_t<edge_t, bool> backward_edge_mask(handle);
  {
    rmm::device_uvector<vertex_t> sources(
      graph_view.in_local_vertex_partition_range_nocheck(seed) ? size_t{1} : size_t{0},
      handle.get_stream());
    if (sources.size() > 0) { sources.set_element(0, seed, handle.get_stream()); }
    rmm::device_uvector<vertex_t> backward_sources(sources.size(), handle.get_stream());
    gather_v(handle,
             graph_view,
             sources.begin(),
             sources.end(),
             forward_to_backward_renumber_map.view(),
             backward_sources.begin());
    if constexpr (multi_gpu) {
      std::tie(backward_sources, std::ignore) =
        shuffle_int_vertices(handle,
                             std::move(backward_sources),
                             std::vector<arithmetic_device_uvector_t>{},
                             backward_graph_view.vertex_partition_range_lasts());
    }

    auto distances = std::get<0>(
      bfs(handle, graph_view, raft::device_span<vertex_t const>(sources.data(), sources.size())));
    auto backward_distances = std::get<0>(
      bfs(handle,
          backward_graph_view,
          raft::device_span<vertex_t const>(backward_sources.data(), backward_sources.size())));

    // Partition IDs (F: forward-reached vertices, B: backward-reached vertices)
    // 0b00: V - (F | B)
    // 0b01: F - (F & B)
    // 0b10: B - (F & B)
    // 0b11: F & B (the seed's SCC)
    constexpr auto unreached = std::numeric_limits<vertex_t>::max();
    constexpr uint8_t forward_reached{0b01};
    constexpr uint8_t backward_reached{0b10};
    constexpr uint8_t both_reached{forward_reached | backward_reached};

    vertex_property_t<vertex_t, uint8_t> partitions(handle, graph_view);
    transform_v(
      handle,
      graph_view,
      distances.view(),
      [] __device__(vertex_t, vertex_t d) -> uint8_t {
        return (d != unreached ? forward_reached : uint8_t{0}) | backward_reached;
      },
      partitions.mutable_view());
    {
      rmm::device_uvector<vertex_t> unreached_vs(
        backward_graph_view.local_vertex_partition_range_size(), handle.get_stream());
      unreached_vs.resize(
        cuda::std::distance(
          unreached_vs.begin(),
          thrust::copy_if(handle.get_thrust_policy(),
                          backward_to_forward_renumber_map->view().value_first(),
                          backward_to_forward_renumber_map->view().value_first() +
                            backward_to_forward_renumber_map->view().range_size(),
                          backward_distances.view().value_first(),
                          unreached_vs.begin(),
                          [] __device__(vertex_t d) -> bool { return d == unreached; })),
        handle.get_stream());
      if constexpr (multi_gpu) {
        std::tie(unreached_vs, std::ignore) =
          shuffle_int_vertices(handle,
                               std::move(unreached_vs),
                               std::vector<arithmetic_device_uvector_t>{},
                               graph_view.vertex_partition_range_lasts());
      }
      thrust::for_each(
        handle.get_thrust_policy(),
        unreached_vs.begin(),
        unreached_vs.end(),
        [partitions = detail::vertex_property_device_view_t(partitions.mutable_view()),
         v_first    = graph_view.local_vertex_partition_range_first()] __device__(vertex_t v) {
          partitions.set(v - v_first, partitions.get(v - v_first) & ~backward_reached);
        });
    }

    transform_v(
      handle,
      graph_view,
      partitions.view(),
      [seed] __device__(vertex_t, uint8_t p) -> vertex_t {
        return p == both_reached ? seed : invalid_component_id<vertex_t>::value;
      },
      components.mutable_view());

    auto same_unresolved_partition =
      [] __device__(auto, auto, uint8_t src_partition, uint8_t dst_partition, auto) -> bool {
      return src_partition == dst_partition && src_partition != both_reached;
    };
    {
      auto new_edge_mask =
        cut_edges(handle, forward_graph_view, partitions.view(), same_unresolved_partition);
      forward_graph_view.clear_edge_mask();
      forward_edge_mask = std::move(new_edge_mask);
      forward_graph_view.attach_edge_mask(forward_edge_mask.view());
    }
    vertex_property_t<vertex_t, uint8_t> backward_partitions(
      collect_vertex_values(handle,
                            graph_view,
                            backward_to_forward_renumber_map->view().value_first(),
                            backward_to_forward_renumber_map->view().value_first() +
                              backward_to_forward_renumber_map->view().range_size(),
                            partitions.view()),
      backward_graph_view.local_vertex_partition_range_size());
    {
      auto new_backward_edge_mask = cut_edges(
        handle, backward_graph_view, backward_partitions.view(), same_unresolved_partition);
      backward_graph_view.clear_edge_mask();
      backward_edge_mask = std::move(new_backward_edge_mask);
      backward_graph_view.attach_edge_mask(backward_edge_mask.view());
    }
  }

  // 5. Resolve unresolved vertices with zero in-degree or out-degree in the masked graph as
  // singleton SCCs, and cut the edges incident to them. This is one pass, without iterative
  // peeling.

  {
    auto in_degrees  = compute_in_degrees(handle, forward_graph_view);
    auto out_degrees = compute_out_degrees(handle, forward_graph_view);
    transform_v(
      handle,
      graph_view,
      view_concat(components.view(), in_degrees.view(), out_degrees.view()),
      [] __device__(vertex_t v, cuda::std::tuple<vertex_t, edge_t, edge_t> triplet) -> vertex_t {
        auto label = cuda::std::get<0>(triplet);
        return (label == invalid_component_id<vertex_t>::value &&
                (cuda::std::get<1>(triplet) == 0 || cuda::std::get<2>(triplet) == 0))
                 ? v
                 : label;
      },
      components.mutable_view());
  }
  {
    auto both_unresolved = [] __device__(
                             auto, auto, vertex_t src_label, vertex_t dst_label, auto) -> bool {
      return src_label == invalid_component_id<vertex_t>::value &&
             dst_label == invalid_component_id<vertex_t>::value;
    };
    {
      auto new_edge_mask =
        cut_edges(handle, forward_graph_view, components.view(), both_unresolved);
      forward_graph_view.clear_edge_mask();
      forward_edge_mask = std::move(new_edge_mask);
      forward_graph_view.attach_edge_mask(forward_edge_mask.view());
    }
    vertex_property_t<vertex_t, vertex_t> backward_labels(
      collect_vertex_values(handle,
                            graph_view,
                            backward_to_forward_renumber_map->view().value_first(),
                            backward_to_forward_renumber_map->view().value_first() +
                              backward_to_forward_renumber_map->view().range_size(),
                            components.view()),
      backward_graph_view.local_vertex_partition_range_size());
    {
      auto new_backward_edge_mask =
        cut_edges(handle, backward_graph_view, backward_labels.view(), both_unresolved);
      backward_graph_view.clear_edge_mask();
      backward_edge_mask = std::move(new_backward_edge_mask);
      backward_graph_view.attach_edge_mask(backward_edge_mask.view());
    }
  }

  // 6. Initialize active frontier

  auto active = extract_transform_if_v(
    handle,
    graph_view,
    components.view(),
    [] __device__(vertex_t v, vertex_t) -> vertex_t { return v; },
    [] __device__(vertex_t, vertex_t label) -> bool {
      return label == invalid_component_id<vertex_t>::value;
    });

  // 7. Initialize signature vectors. 8.2 and 8.3 set the signatures of active vertices, and the
  // signatures of the other vertices are never read as their edges are cut.

  vertex_property_t<vertex_t, vertex_t> in_sigs(handle, graph_view);
  vertex_property_t<vertex_t, vertex_t> out_sigs(handle, backward_graph_view);
  fill_v(handle, graph_view, in_sigs.mutable_view(), invalid_component_id<vertex_t>::value);
  fill_v(
    handle, backward_graph_view, out_sigs.mutable_view(), invalid_component_id<vertex_t>::value);

  // 8. Main loop

  while (true) {
    // 8.1. Terminate if no unresolved vertex remains

    auto num_active = active.size();
    if constexpr (multi_gpu) {
      num_active = host_scalar_allreduce(
        handle.get_comms(), num_active, raft::comms::op_t::SUM, handle.get_stream());
    }
    if (num_active == 0) { break; }

    // 8.2. Update forward_frontier and in_sigs

    vertex_frontier_t<vertex_t, void, multi_gpu, true> forward_frontier(handle, 2);
    forward_frontier.bucket(0).insert(active.begin(), active.end());
    scatter_v(
      handle, graph_view, active.begin(), active.end(), active.begin(), in_sigs.mutable_view());

    // 8.3. Update backward_frontier and out_sigs

    vertex_frontier_t<vertex_t, void, multi_gpu, true> backward_frontier(handle, 2);
    {
      rmm::device_uvector<vertex_t> backward_active(active.size(), handle.get_stream());
      gather_v(handle,
               graph_view,
               active.begin(),
               active.end(),
               forward_to_backward_renumber_map.view(),
               backward_active.begin());
      rmm::device_uvector<vertex_t> backward_active_sigs(active.size(), handle.get_stream());
      thrust::copy(
        handle.get_thrust_policy(), active.begin(), active.end(), backward_active_sigs.begin());
      if constexpr (multi_gpu) {
        std::vector<arithmetic_device_uvector_t> properties{};
        properties.push_back(std::move(backward_active_sigs));
        std::tie(backward_active, properties) =
          shuffle_int_vertices(handle,
                               std::move(backward_active),
                               std::move(properties),
                               backward_graph_view.vertex_partition_range_lasts());
        backward_active_sigs = std::move(std::get<rmm::device_uvector<vertex_t>>(properties[0]));
      }
      auto pair_first =
        thrust::make_zip_iterator(backward_active.begin(), backward_active_sigs.begin());
      cugraph::sort(handle.get_thrust_policy(), pair_first, pair_first + backward_active.size());
      scatter_v(handle,
                backward_graph_view,
                backward_active_sigs.begin(),
                backward_active_sigs.end(),
                backward_active.begin(),
                out_sigs.mutable_view());
      backward_frontier.bucket(0) =
        key_bucket_t<vertex_t, void, multi_gpu, true>(handle, std::move(backward_active));
    }

    // 8.4. Propagate frontiers and shortcut

    // Reinitialize caches after each split; retain them across inner steps.
    edge_src_dst_sig_cache_t<GraphViewType> forward_cache(handle, forward_graph_view);
    edge_src_dst_sig_cache_t<GraphViewType> backward_cache(handle, backward_graph_view);
    while (true) {
      auto forward_size  = forward_frontier.bucket(0).aggregate_size();
      auto backward_size = backward_frontier.bucket(0).aggregate_size();
      if (forward_size == 0 && backward_size == 0) break;
      if (forward_size > 0) {
        propagate_frontier(handle, forward_graph_view, forward_frontier, in_sigs, forward_cache);
        if (forward_frontier.bucket(0).aggregate_size() > 0) {
          auto& next = forward_frontier.bucket(0);
          forward_shortcut(handle,
                           graph_view,
                           raft::device_span<vertex_t const>(next.begin(), next.size()),
                           in_sigs);
        }
      }
      if (backward_size > 0) {
        propagate_frontier(
          handle, backward_graph_view, backward_frontier, out_sigs, backward_cache);
        if (backward_frontier.bucket(0).aggregate_size() > 0) {
          auto& next = backward_frontier.bucket(0);
          backward_shortcut(handle,
                            graph_view,
                            backward_graph_view,
                            raft::device_span<vertex_t const>(next.begin(), next.size()),
                            out_sigs,
                            forward_to_backward_renumber_map.view());
        }
      }
    }

    // 8.5. Cut the edges between different partitions and the edges incident to resolved vertices.
    // Both endpoints of every unmasked edge are active, so the aligned signatures are needed only
    // for active vertices.

    rmm::device_uvector<vertex_t> active_out_sigs(0, handle.get_stream());
    {
      // Endpoints are in the same partition if their (in_sigs, out_sigs) value pairs match; a
      // vertex is unresolved if its in_sigs and out_sigs values differ.
      auto same_unresolved_partition = [] __device__(auto,
                                                     auto,
                                                     cuda::std::tuple<vertex_t, vertex_t> src_sig,
                                                     cuda::std::tuple<vertex_t, vertex_t> dst_sig,
                                                     auto) -> bool {
        return src_sig == dst_sig && cuda::std::get<0>(src_sig) != cuda::std::get<1>(src_sig);
      };
      rmm::device_uvector<vertex_t> backward_active(active.size(), handle.get_stream());
      gather_v(handle,
               graph_view,
               active.begin(),
               active.end(),
               forward_to_backward_renumber_map.view(),
               backward_active.begin());
      active_out_sigs = collect_vertex_values(handle,
                                              backward_graph_view,
                                              backward_active.begin(),
                                              backward_active.end(),
                                              out_sigs.view());
      {
        vertex_property_t<vertex_t, vertex_t> aligned_out_sigs(handle, graph_view);
        fill_v(handle,
               graph_view,
               aligned_out_sigs.mutable_view(),
               invalid_component_id<vertex_t>::value);
        scatter_v(handle,
                  graph_view,
                  active_out_sigs.begin(),
                  active_out_sigs.end(),
                  active.begin(),
                  aligned_out_sigs.mutable_view());
        auto new_edge_mask = cut_edges(handle,
                                       forward_graph_view,
                                       view_concat(in_sigs.view(), aligned_out_sigs.view()),
                                       same_unresolved_partition);
        forward_graph_view.clear_edge_mask();
        forward_edge_mask = std::move(new_edge_mask);
        forward_graph_view.attach_edge_mask(forward_edge_mask.view());
      }
      {
        rmm::device_uvector<vertex_t> active_in_sigs(active.size(), handle.get_stream());
        gather_v(
          handle, graph_view, active.begin(), active.end(), in_sigs.view(), active_in_sigs.begin());
        if constexpr (multi_gpu) {
          std::vector<arithmetic_device_uvector_t> properties{};
          properties.push_back(std::move(active_in_sigs));
          std::tie(backward_active, properties) =
            shuffle_int_vertices(handle,
                                 std::move(backward_active),
                                 std::move(properties),
                                 backward_graph_view.vertex_partition_range_lasts());
          active_in_sigs = std::move(std::get<rmm::device_uvector<vertex_t>>(properties[0]));
        }
        vertex_property_t<vertex_t, vertex_t> aligned_in_sigs(handle, backward_graph_view);
        fill_v(handle,
               backward_graph_view,
               aligned_in_sigs.mutable_view(),
               invalid_component_id<vertex_t>::value);
        scatter_v(handle,
                  backward_graph_view,
                  active_in_sigs.begin(),
                  active_in_sigs.end(),
                  backward_active.begin(),
                  aligned_in_sigs.mutable_view());
        auto new_backward_edge_mask =
          cut_edges(handle,
                    backward_graph_view,
                    view_concat(aligned_in_sigs.view(), out_sigs.view()),
                    same_unresolved_partition);
        backward_graph_view.clear_edge_mask();
        backward_edge_mask = std::move(new_backward_edge_mask);
        backward_graph_view.attach_edge_mask(backward_edge_mask.view());
      }
    }

    // 8.6. Update labels and remove resolved vertices from active

    {
      auto pair_first     = thrust::make_zip_iterator(active.begin(), active_out_sigs.begin());
      auto num_unresolved = static_cast<size_t>(cuda::std::distance(
        pair_first,
        thrust::stable_partition(
          handle.get_thrust_policy(),
          pair_first,
          pair_first + active.size(),
          [in_sigs = detail::vertex_property_device_view_t(in_sigs.view()),
           v_first =
             graph_view.local_vertex_partition_range_first()] __device__(auto pair) -> bool {
            return in_sigs.get(cuda::std::get<0>(pair) - v_first) != cuda::std::get<1>(pair);
          })));
      scatter_v(handle,
                graph_view,
                active_out_sigs.begin() + num_unresolved,
                active_out_sigs.end(),
                active.begin() + num_unresolved,
                components.mutable_view());
      active.resize(num_unresolved, handle.get_stream());
    }
  }

  return components;
}

}  // namespace detail

template <typename vertex_t, typename edge_t, bool multi_gpu>
rmm::device_uvector<vertex_t> strongly_connected_components(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, false, multi_gpu> const& graph_view,
  bool do_expensive_check)
{
  return detail::strongly_connected_components_impl(handle, graph_view, do_expensive_check)
    .release_buffer();
}

}  // namespace cugraph
