/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cugraph/arithmetic_variant_types.hpp>
#include <cugraph/edge_property.hpp>
#include <cugraph/export.hpp>
#include <cugraph/graph.hpp>
#include <cugraph/graph_view.hpp>
#include <cugraph/large_buffer_manager.hpp>
#include <cugraph/vertex_property.hpp>

#include <raft/core/device_span.hpp>
#include <raft/core/handle.hpp>
#include <raft/core/host_span.hpp>
#include <raft/random/rng_state.hpp>

#include <rmm/device_uvector.hpp>

#include <memory>
#include <optional>
#include <tuple>
#include <vector>

/** @defgroup graph_functions_cpp C++ Graph Functions
 */

namespace CUGRAPH_EXPORT cugraph {

template <typename vertex_t, typename edge_t, bool multi_gpu, typename Enable = void>
struct renumber_meta_t;

template <typename vertex_t, typename edge_t, bool multi_gpu>
struct renumber_meta_t<vertex_t, edge_t, multi_gpu, std::enable_if_t<multi_gpu>> {
  vertex_t number_of_vertices{};
  edge_t number_of_edges{};
  partition_t<vertex_t> partition{};
  std::vector<vertex_t> edge_partition_segment_offsets{};
  std::optional<std::vector<vertex_t>> edge_partition_hypersparse_degree_offsets{};
};

template <typename vertex_t, typename edge_t, bool multi_gpu>
struct renumber_meta_t<vertex_t, edge_t, multi_gpu, std::enable_if_t<!multi_gpu>> {
  std::vector<vertex_t> segment_offsets{};
};

/**
 * @ingroup graph_functions_cpp
 * @brief renumber edgelist (multi-GPU)
 *
 * @deprecated This API is deprecated and replaced by `renumber_edgelist` taking @p edgelist_srcs
 * and @p edgelist_dsts in `std::vector`s of `rmm::device_uvector`s (without @p
 * edgelist_edge_counts) and returning the renumbered edge sources and destinations.
 *
 * This function assumes that vertices are pre-shuffled to their target processes and edges are
 * pre-shuffled to their target processes and edge partitions using compute_gpu_id_from_vertex_t
 * and compute_gpu_id_from_ext_edge_endpoints_t & compute_partition_id_from_ext_edge_endpoints_t
 * functors, respectively.
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t Type of edge identifiers. Needs to be an integral type.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @param handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param local_vertices If valid, part of the entire set of vertices in the graph to be renumbered.
 * This parameter can be used to include isolated vertices. Applying the
 * compute_gpu_id_from_vertex_t to every vertex should return the local GPU ID for this function to
 * work (vertices should be pre-shuffled).
 * @param edgelist_srcs Pointers (one pointer per local edge partition assigned to this process) to
 * edge source vertex IDs. Source IDs are updated in-place ([INOUT] parameter). Applying the
 * compute_gpu_id_from_ext_edge_endpoints_t functor to every (destination ID, source ID) pair (if
 * store_transposed = true) or (source ID, destination ID) pair (if store_transposed = false) should
 * return the local GPU ID for this function to work (edges should be pre-shuffled). Applying the
 * compute_partition_id_from_ext_edge_endpoints_t to every (destination ID, source ID) pair (if
 * store_transposed = true) or (source ID, destination ID) pair (if store_transposed = false) should
 * also return the corresponding edge partition ID. The best way to enforce this is to use
 * shuffle_ext_vertex_pairs_to_local_gpu_by_edge_partitioning &
 * groupby_and_count_edgelist_by_local_partition_id.
 * @param edgelist_dsts Pointers (one pointer per local edge partition assigned to this process) to
 * edge destination vertex IDs. Destination IDs are updated in-place ([INOUT] parameter).
 * @param edgelist_edge_counts Edge counts (one count per local edge partition assigned to this
 * process).
 * @param edgelist_intra_partition_segment_offsets If valid, store segment offsets within a local
 * edge partition; a local edge partition can be further segmented by applying the
 * compute_gpu_id_from_vertex_t function to edge minor vertex IDs. This optinoal information is used
 * for further memory footprint optimization if provided.
 * @param store_transposed Should be true if renumbered edges will be used to create a graph with
 * store_transposed = true. Should be false if the edges will be used to create a graph with
 * store_transposed = false.
 * @param large_vertex_buffer_type Flag indicating the large buffer type to use when we need to
 * create a per-vertex device-accessible vector object (if the value is std::nullopt, the default
 * RMM per-device memory resource is used). The returned renumber map (storing vertex IDs before
 * renumbering) will also be stored in the buffer type dictated by this parameter.
 * @param large_edge_buffer_type Flag indicating the large buffer type to use when we need to create
 * a per-edge device-accessible vector object (if the value is std::nullopt, the default RMM
 * per-device memory resource is used).
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return std::tuple<rmm::device_uvector<vertex_t>, renumber_meta_t<vertex_t, edge_t, multi_gpu>>
 * Tuple of labels (vertex IDs before renumbering) for the entire set of vertices (assigned to this
 * process in multi-GPU) and meta-data collected while renumbering. The meta-data includes total
 * number of vertices, total number of edges, partition_t object storing graph partitioning
 * information, vertex partition segment offsets (a vertex partition is partitioned to multiple
 * segments based on vertex degrees), and the number of local unique edge major & minor vertex IDs.
 * This meta-data is expected to be used in graph construction & graph primitives.
 */
template <typename vertex_t, typename edge_t, bool multi_gpu>
std::enable_if_t<
  multi_gpu,
  std::tuple<rmm::device_uvector<vertex_t>, renumber_meta_t<vertex_t, edge_t, multi_gpu>>>
renumber_edgelist(
  raft::handle_t const& handle,
  std::optional<rmm::device_uvector<vertex_t>>&& local_vertices,
  std::vector<vertex_t*> const& edgelist_srcs /* [INOUT] */,
  std::vector<vertex_t*> const& edgelist_dsts /* [INOUT] */,
  std::vector<edge_t> const& edgelist_edge_counts,
  std::optional<std::vector<std::vector<edge_t>>> const& edgelist_intra_partition_segment_offsets,
  bool store_transposed,
  std::optional<large_buffer_type_t> large_vertex_buffer_type = std::nullopt,
  std::optional<large_buffer_type_t> large_edge_buffer_type   = std::nullopt,
  bool do_expensive_check                                     = false);

/**
 * @ingroup graph_functions_cpp
 * @brief renumber edgelist (multi-GPU)
 *
 * This function assumes that vertices are pre-shuffled to their target processes and edges are
 * pre-shuffled to their target processes and edge partitions using compute_gpu_id_from_vertex_t
 * and compute_gpu_id_from_ext_edge_endpoints_t & compute_partition_id_from_ext_edge_endpoints_t
 * functors, respectively.
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t Type of edge identifiers. Needs to be an integral type.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @param handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param local_vertices If valid, part of the entire set of vertices in the graph to be renumbered.
 * This parameter can be used to include isolated vertices. Applying the
 * compute_gpu_id_from_vertex_t to every vertex should return the local GPU ID for this function to
 * work (vertices should be pre-shuffled).
 * @param edgelist_srcs Vectors (one vector per local edge partition assigned to this process) of
 * edge source vertex IDs. Applying the
 * compute_gpu_id_from_ext_edge_endpoints_t functor to every (destination ID, source ID) pair (if
 * store_transposed = true) or (source ID, destination ID) pair (if store_transposed = false) should
 * return the local GPU ID for this function to work (edges should be pre-shuffled). Applying the
 * compute_partition_id_from_ext_edge_endpoints_t to every (destination ID, source ID) pair (if
 * store_transposed = true) or (source ID, destination ID) pair (if store_transposed = false) should
 * also return the corresponding edge partition ID. The best way to enforce this is to use
 * shuffle_ext_vertex_pairs_to_local_gpu_by_edge_partitioning &
 * groupby_and_count_edgelist_by_local_partition_id.
 * @param edgelist_dsts Vectors (one vector per local edge partition assigned to this process) of
 * edge destination vertex IDs.
 * @param edgelist_intra_partition_segment_offsets If valid, store segment offsets within a local
 * edge partition; a local edge partition can be further segmented by applying the
 * compute_gpu_id_from_vertex_t function to edge minor vertex IDs. This optinoal information is used
 * for further memory footprint optimization if provided.
 * @param store_transposed Should be true if renumbered edges will be used to create a graph with
 * store_transposed = true. Should be false if the edges will be used to create a graph with
 * store_transposed = false.
 * @param large_vertex_buffer_type Flag indicating the large buffer type to use when we need to
 * create a per-vertex device-accessible vector object (if the value is std::nullopt, the default
 * RMM per-device memory resource is used). The returned renumber map (storing vertex IDs before
 * renumbering) will also be stored in the buffer type dictated by this parameter.
 * @param large_edge_buffer_type Flag indicating the large buffer type to use when we need to create
 * a per-edge device-accessible vector object (if the value is std::nullopt, the default RMM
 * per-device memory resource is used).
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return Tuple of labels (vertex IDs before renumbering) for the entire set of vertices assigned
 * to this process, renumbered edge sources and destinations (one vector per local edge partition
 * assigned to this process), and meta-data collected while renumbering. The meta-data includes
 * total number of vertices, total number of edges, partition_t object storing graph partitioning
 * information, vertex partition segment offsets (a vertex partition is partitioned to multiple
 * segments based on vertex degrees), and the number of local unique edge major & minor vertex IDs.
 * This meta-data is expected to be used in graph construction & graph primitives.
 */
template <typename vertex_t, typename edge_t, bool multi_gpu>
std::enable_if_t<multi_gpu,
                 std::tuple<rmm::device_uvector<vertex_t>,
                            std::vector<rmm::device_uvector<vertex_t>>,
                            std::vector<rmm::device_uvector<vertex_t>>,
                            renumber_meta_t<vertex_t, edge_t, multi_gpu>>>
renumber_edgelist(
  raft::handle_t const& handle,
  std::optional<rmm::device_uvector<vertex_t>>&& local_vertices,
  std::vector<rmm::device_uvector<vertex_t>>&& edgelist_srcs,
  std::vector<rmm::device_uvector<vertex_t>>&& edgelist_dsts,
  std::optional<std::vector<std::vector<edge_t>>> const& edgelist_intra_partition_segment_offsets,
  bool store_transposed,
  std::optional<large_buffer_type_t> large_vertex_buffer_type = std::nullopt,
  std::optional<large_buffer_type_t> large_edge_buffer_type   = std::nullopt,
  bool do_expensive_check                                     = false);

/**
 * @ingroup graph_functions_cpp
 * @brief renumber edgelist (single-GPU)
 *
 * @deprecated This API is deprecated and replaced by `renumber_edgelist` taking @p edgelist_srcs
 * and @p edgelist_dsts in `rmm::device_uvector`s (without @p num_edgelist_edges) and returning the
 * renumbered edge sources and destinations.
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t Type of edge identifiers. Needs to be an integral type.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @param handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param vertices If valid, vertices in the graph to be renumbered. This parameter can be used to
 * include isolated vertices.
 * @param edgelist_srcs A pointer to edge source vertex IDs. Source IDs are updated in-place
 * ([INOUT] parameter).
 * @param edgelist_dsts A pointer to edge destination vertex IDs. Destination IDs are updated
 * in-place ([INOUT] parameter).
 * @param num_edgelist_edges Number of edges in the edgelist.
 * @param store_transposed Should be true if renumbered edges will be used to create a graph with
 * store_transposed = true. Should be false if the edges will be used to create a graph with
 * store_transposed = false.
 * @param large_vertex_buffer_type Flag indicating the large buffer type to use when we need to
 * create a per-vertex device-accessible vector object (if the value is std::nullopt, the default
 * RMM per-device memory resource is used). The returned renumber map (storing vertex IDs before
 * renumbering) will also be stored in the buffer type dictated by this parameter.
 * @param large_edge_buffer_type Flag indicating the large buffer type to use when we need to create
 * a per-edge device-accessible vector object (if the value is std::nullopt, the default RMM
 * per-device memory resource is used).
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return std::tuple<rmm::device_uvector<vertex_t>, renumber_meta_t<vertex_t, edge_t, multi_gpu>>
 * Tuple of labels (vertex IDs before renumbering) for the entire set of vertices and meta-data
 * collected while renumbering. The meta-data includes vertex partition segment offsets (a vertex
 * partition is partitioned to multiple segments based on vertex degrees). This meta-data is
 * expected to be used in graph construction & graph primitives.
 */
template <typename vertex_t, typename edge_t, bool multi_gpu>
std::enable_if_t<
  !multi_gpu,
  std::tuple<rmm::device_uvector<vertex_t>, renumber_meta_t<vertex_t, edge_t, multi_gpu>>>
renumber_edgelist(raft::handle_t const& handle,
                  std::optional<rmm::device_uvector<vertex_t>>&& vertices,
                  vertex_t* edgelist_srcs /* [INOUT] */,
                  vertex_t* edgelist_dsts /* [INOUT] */,
                  edge_t num_edgelist_edges,
                  bool store_transposed,
                  std::optional<large_buffer_type_t> large_vertex_buffer_type = std::nullopt,
                  std::optional<large_buffer_type_t> large_edge_buffer_type   = std::nullopt,
                  bool do_expensive_check                                     = false);

/**
 * @ingroup graph_functions_cpp
 * @brief renumber edgelist (single-GPU)
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t Type of edge identifiers. Needs to be an integral type.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @param handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param vertices If valid, vertices in the graph to be renumbered. This parameter can be used to
 * include isolated vertices.
 * @param edgelist_srcs Edge source vertex IDs.
 * @param edgelist_dsts Edge destination vertex IDs.
 * @param store_transposed Should be true if renumbered edges will be used to create a graph with
 * store_transposed = true. Should be false if the edges will be used to create a graph with
 * store_transposed = false.
 * @param large_vertex_buffer_type Flag indicating the large buffer type to use when we need to
 * create a per-vertex device-accessible vector object (if the value is std::nullopt, the default
 * RMM per-device memory resource is used). The returned renumber map (storing vertex IDs before
 * renumbering) will also be stored in the buffer type dictated by this parameter.
 * @param large_edge_buffer_type Flag indicating the large buffer type to use when we need to create
 * a per-edge device-accessible vector object (if the value is std::nullopt, the default RMM
 * per-device memory resource is used).
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return Tuple of labels (vertex IDs before renumbering) for the entire set of vertices,
 * renumbered edge sources and destinations, and meta-data collected while renumbering. The
 * meta-data includes vertex partition segment offsets (a vertex partition is partitioned to
 * multiple segments based on vertex degrees). This meta-data is expected to be used in graph
 * construction & graph primitives.
 */
template <typename vertex_t, typename edge_t, bool multi_gpu>
std::enable_if_t<!multi_gpu,
                 std::tuple<rmm::device_uvector<vertex_t>,
                            rmm::device_uvector<vertex_t>,
                            rmm::device_uvector<vertex_t>,
                            renumber_meta_t<vertex_t, edge_t, multi_gpu>>>
renumber_edgelist(raft::handle_t const& handle,
                  std::optional<rmm::device_uvector<vertex_t>>&& vertices,
                  rmm::device_uvector<vertex_t>&& edgelist_srcs,
                  rmm::device_uvector<vertex_t>&& edgelist_dsts,
                  bool store_transposed,
                  std::optional<large_buffer_type_t> large_vertex_buffer_type = std::nullopt,
                  std::optional<large_buffer_type_t> large_edge_buffer_type   = std::nullopt,
                  bool do_expensive_check                                     = false);

/**
 * @ingroup graph_functions_cpp
 * @brief Renumber external vertices to internal vertices based on the provided @p
 * renumber_map_labels.
 *
 * @deprecated This API is deprecated and replaced by `renumber_ext_vertices` taking a graph view,
 * taking and returning @p vertices in an `rmm::device_uvector`, and taking @p renumber_map_labels
 * in a `vertex_property_view_t`.
 *
 * Note cugraph::invalid_id<vertex_t>::value remains unchanged.
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @param handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param vertices Pointer to the vertices to be renumbered. The input external vertices are
 * renumbered to internal vertices in-place.
 * @param num_vertices Number of vertices to be renumbered.
 * @param renumber_map_labels Pointer to the external vertices corresponding to the internal
 * vertices in the range [@p local_int_vertex_first, @p local_int_vertex_last).
 * @param local_int_vertex_first The first local internal vertex (inclusive, assigned to this
 * process in multi-GPU).
 * @param local_int_vertex_last The last local internal vertex (exclusive, assigned to this process
 * in multi-GPU).
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 */
template <typename vertex_t, bool multi_gpu>
void renumber_ext_vertices(raft::handle_t const& handle,
                           vertex_t* vertices /* [INOUT] */,
                           size_t num_vertices,
                           vertex_t const* renumber_map_labels,
                           vertex_t local_int_vertex_first,
                           vertex_t local_int_vertex_last,
                           bool do_expensive_check = false);

/**
 * @ingroup graph_functions_cpp
 * @brief Renumber external vertices to internal vertices based on the provided @p
 * renumber_map_labels.
 *
 * Note cugraph::invalid_id<vertex_t>::value remains unchanged.
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t Type of edge identifiers. Needs to be an integral type.
 * @tparam store_transposed Flag indicating whether to use sources (if false) or destinations (if
 * true) as major indices in storing edges using a 2D sparse matrix.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @param handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param graph_view Graph view object of the graph the vertices belong to.
 * @param vertices The external vertices to be renumbered (in multi-GPU, these vertices are not
 * necessarily local to this process).
 * @param renumber_map_labels View object holding the external vertices corresponding to the local
 * internal vertices of @p graph_view.
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return The renumbered (internal) vertices.
 */
template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
rmm::device_uvector<vertex_t> renumber_ext_vertices(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  rmm::device_uvector<vertex_t>&& vertices,
  vertex_property_view_t<vertex_t, vertex_t const*> renumber_map_labels,
  bool do_expensive_check = false);

/**
 * @ingroup graph_functions_cpp
 * @brief Unrenumber local internal vertices to external vertices based on the providied @p
 * renumber_map_labels.
 *
 * @deprecated This API is deprecated and replaced by `unrenumber_local_int_vertices` taking and
 * returning @p vertices in an `rmm::device_uvector` and taking @p renumber_map_labels in a
 * `vertex_property_view_t`.
 *
 * Note cugraph::invalid_id<vertex_t>::value remains unchanged.
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @param handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param vertices Pointer to the local internal vertices to be unrenumbered. Each input element
 * should be in [@p local_int_vertex_first, @p local_int_vertex_last). The input internal vertices
 * are renumbered to external vertices in-place.
 * @param num_vertices Number of vertices to be unrenumbered.
 * @param renumber_map_labels Pointer to the external vertices corresponding to the internal
 * vertices in the range [@p local_int_vertex_first, @p local_int_vertex_last).
 * @param local_int_vertex_first The first local internal vertex (inclusive, assigned to this
 * process in multi-GPU).
 * @param local_int_vertex_last The last local internal vertex (exclusive, assigned to this process
 * in multi-GPU).
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 */
template <typename vertex_t>
void unrenumber_local_int_vertices(
  raft::handle_t const& handle,
  vertex_t* vertices /* [INOUT] */,
  size_t num_vertices,
  vertex_t const* renumber_map_labels /* size = local_int_vertex_last - local_int_vertex_first */,
  vertex_t local_int_vertex_first,
  vertex_t local_int_vertex_last,
  bool do_expensive_check = false);

/**
 * @ingroup graph_functions_cpp
 * @brief Unrenumber local internal vertices to external vertices based on the providied @p
 * renumber_map_labels.
 *
 * Note cugraph::invalid_id<vertex_t>::value remains unchanged.
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t Type of edge identifiers. Needs to be an integral type.
 * @tparam store_transposed Flag indicating whether to use sources (if false) or destinations (if
 * true) as major indices in storing edges using a 2D sparse matrix.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @param handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param graph_view Graph view object of the graph whose local vertices are unrenumbered.
 * @param vertices The local internal vertices (of @p graph_view) to be unrenumbered.
 * @param renumber_map_labels View object holding the external vertices corresponding to the local
 * internal vertices of @p graph_view.
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return The unrenumbered (external) vertices.
 */
template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
rmm::device_uvector<vertex_t> unrenumber_local_int_vertices(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  rmm::device_uvector<vertex_t>&& vertices,
  vertex_property_view_t<vertex_t, vertex_t const*> renumber_map_labels,
  bool do_expensive_check = false);

/**
 * @ingroup graph_functions_cpp
 * @brief Unrenumber (possibly non-local) internal vertices to external vertices based on the
 * providied @p renumber_map_labels.
 *
 * @deprecated This API is deprecated and replaced by `unrenumber_int_vertices` taking a graph view,
 * taking and returning @p vertices in an `rmm::device_uvector`, and taking @p renumber_map_labels
 * in a `vertex_property_view_t`.
 *
 * Note cugraph::invalid_id<vertex_t>::value remains unchanged.
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @param handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param vertices Pointer to the internal vertices to be unrenumbered. The input internal vertices
 * are renumbered to external vertices in-place.
 * @param num_vertices Number of vertices to be unrenumbered.
 * @param renumber_map_labels Pointer to the external vertices corresponding to the internal
 * vertices in the range [@p local_int_vertex_first, @p local_int_vertex_last).
 * @param vertex_partition_range_lasts Last local internal vertices (exclusive, assigned to each
 * process in multi-GPU).
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 */
template <typename vertex_t, bool multi_gpu>
void unrenumber_int_vertices(raft::handle_t const& handle,
                             vertex_t* vertices /* [INOUT] */,
                             size_t num_vertices,
                             vertex_t const* renumber_map_labels,
                             raft::host_span<vertex_t const> vertex_partition_range_lasts,
                             bool do_expensive_check = false);

/**
 * @ingroup graph_functions_cpp
 * @brief Unrenumber (possibly non-local) internal vertices to external vertices based on the
 * providied @p renumber_map_labels.
 *
 * Note cugraph::invalid_id<vertex_t>::value remains unchanged.
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t Type of edge identifiers. Needs to be an integral type.
 * @tparam store_transposed Flag indicating whether to use sources (if false) or destinations (if
 * true) as major indices in storing edges using a 2D sparse matrix.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @param handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param graph_view Graph view object of the graph the vertices belong to.
 * @param vertices The internal vertices (of @p graph_view) to be unrenumbered (in multi-GPU, these
 * vertices are not necessarily local to this process).
 * @param renumber_map_labels View object holding the external vertices corresponding to the local
 * internal vertices of @p graph_view.
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return The unrenumbered (external) vertices.
 */
template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
rmm::device_uvector<vertex_t> unrenumber_int_vertices(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  rmm::device_uvector<vertex_t>&& vertices,
  vertex_property_view_t<vertex_t, vertex_t const*> renumber_map_labels,
  bool do_expensive_check = false);

/**
 * @ingroup graph_functions_cpp
 * @brief Unrenumber local edges' internal source & destination IDs to external IDs based on the
 * provided @p renumber_map_labels (multi-GPU).
 *
 * @deprecated This API is deprecated and replaced by `unrenumber_local_int_edges` taking a graph
 * view, taking and returning @p edgelist_srcs and @p edgelist_dsts in `rmm::device_uvector`s with
 * edge partition offsets, and taking @p renumber_map_labels in a `vertex_property_view_t`.
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam store_transposed Flag indicating whether to use sources (if false) or destinations (if
 * true) as major indices in storing edges using a 2D sparse matrix.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @param handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @params edgelist_srcs Pointers (one pointer per local edge partition assigned to this process) to
 * the local internal source vertex IDs to be unrenumbered. The input  source vertex IDs are
 * renumbered to external IDs in-place.
 * @params edgelist_dsts Pointers (one pointer per local edge partition assigned to this process) to
 * the local internal destination vertex IDs to be unrenumbered. The input destination vertex IDs
 * are renumbered to external IDs in-place.
 * @param edgelist_edge_counts Edge counts (one count per local edge partition assigned to this
 * process).
 * @param renumber_map_labels Pointer to the external vertices corresponding to the internal
 * vertices in the range assigned to this process.
 * @param vertex_partition_range_lasts Last local internal vertices (exclusive, assigned to each
 * process in multi-GPU).
 * @param edgelist_intra_partition_segment_offsets If valid, store segment offsets within a local
 * edge partition; a local edge partition can be further segmented by applying the
 * compute_gpu_id_from_vertex_t function to edge minor vertex IDs. This optinoal information is used
 * for further memory footprint optimization if provided.
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 */
template <typename vertex_t, bool store_transposed, bool multi_gpu>
std::enable_if_t<multi_gpu, void> unrenumber_local_int_edges(
  raft::handle_t const& handle,
  std::vector<vertex_t*> const& edgelist_srcs /* [INOUT] */,
  std::vector<vertex_t*> const& edgelist_dsts /* [INOUT] */,
  std::vector<size_t> const& edgelist_edge_counts,
  vertex_t const* renumber_map_labels,
  raft::host_span<vertex_t const> vertex_partition_range_lasts,
  std::optional<std::vector<std::vector<size_t>>> const& edgelist_intra_partition_segment_offsets,
  bool do_expensive_check = false);

/**
 * @ingroup graph_functions_cpp
 * @brief Unrenumber local edges' internal source & destination IDs to external IDs based on the
 * provided @p renumber_map (multi-GPU).
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t Type of edge identifiers. Needs to be an integral type.
 * @tparam store_transposed Flag indicating whether to use sources (if false) or destinations (if
 * true) as major indices in storing edges using a 2D sparse matrix.
 * @param handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param graph_view Graph view object of the graph the edges belong to.
 * @param edgelist_srcs The local internal source vertex IDs to be unrenumbered. Edges belonging to
 * the i'th local edge partition of @p graph_view are stored in the range
 * [@p edgelist_partition_offsets[i], @p edgelist_partition_offsets[i + 1]).
 * @param edgelist_dsts The local internal destination vertex IDs to be unrenumbered (partitioned in
 * the same way as @p edgelist_srcs).
 * @param edgelist_partition_offsets Offsets (size = the number of local edge partitions + 1) to
 * the edge partition boundaries in @p edgelist_srcs and @p edgelist_dsts.
 * @param renumber_map View object holding the external vertices corresponding to the local
 * internal vertices of @p graph_view.
 * @param edgelist_intra_partition_segment_offsets If valid, store segment offsets within a local
 * edge partition; a local edge partition can be further segmented by applying the
 * compute_gpu_id_from_vertex_t function to edge minor vertex IDs. This optinoal information is used
 * for further memory footprint optimization if provided.
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return Tuple of the unrenumbered (external) source and destination vertex IDs.
 */
template <typename vertex_t, typename edge_t, bool store_transposed>
std::tuple<rmm::device_uvector<vertex_t>, rmm::device_uvector<vertex_t>> unrenumber_local_int_edges(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, true> const& graph_view,
  rmm::device_uvector<vertex_t>&& edgelist_srcs,
  rmm::device_uvector<vertex_t>&& edgelist_dsts,
  std::vector<size_t> const& edgelist_partition_offsets,
  vertex_property_view_t<vertex_t, vertex_t const*> renumber_map,
  std::optional<std::vector<std::vector<size_t>>> const& edgelist_intra_partition_segment_offsets,
  bool do_expensive_check = false);

/**
 * @ingroup graph_functions_cpp
 * @brief Unrenumber local edges' internal source & destination IDs to external IDs based on the
 * provided @p renumber_map_labels (single-GPU).
 *
 * @deprecated This API is deprecated and replaced by `unrenumber_local_int_edges` taking a graph
 * view, taking and returning @p edgelist_srcs and @p edgelist_dsts in `rmm::device_uvector`s, and
 * taking @p renumber_map_labels in a `vertex_property_view_t`.
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam store_transposed Flag indicating whether to use sources (if false) or destinations (if
 * true) as major indices in storing edges using a 2D sparse matrix.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @param handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @params edgelist_srcs Pointer to the local internal source vertex IDs to be unrenumbered. The
 * input source vertex IDs are renumbered to external IDs in-place.
 * @params edgelist_dsts Pointer to the local internal destination vertex IDs to be unrenumbered.
 * The input destination vertex IDs are renumbered to external IDs in-place.
 * @param num_edgelist_edges Number of edges in the edge list.
 * @param renumber_map_labels Pointer to the external vertices corresponding to the internal
 * vertices.
 * @param num_vertices Number of vertices to be unrenumbered.
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 */
template <typename vertex_t, bool store_transposed, bool multi_gpu>
std::enable_if_t<!multi_gpu, void> unrenumber_local_int_edges(raft::handle_t const& handle,
                                                              vertex_t* edgelist_srcs /* [INOUT] */,
                                                              vertex_t* edgelist_dsts /* [INOUT] */,
                                                              size_t num_edgelist_edges,
                                                              vertex_t const* renumber_map_labels,
                                                              vertex_t num_vertices,
                                                              bool do_expensive_check = false);

/**
 * @ingroup graph_functions_cpp
 * @brief Unrenumber local edges' internal source & destination IDs to external IDs based on the
 * provided @p renumber_map (single-GPU).
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t Type of edge identifiers. Needs to be an integral type.
 * @tparam store_transposed Flag indicating whether to use sources (if false) or destinations (if
 * true) as major indices in storing edges using a 2D sparse matrix.
 * @tparam dynamic Flag indicating whether @p graph_view is a view of a dynamic graph (true) or a
 * static graph (false).
 * @param handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param graph_view Graph view object of the graph the edges belong to.
 * @param edgelist_srcs The internal source vertex IDs to be unrenumbered.
 * @param edgelist_dsts The internal destination vertex IDs to be unrenumbered.
 * @param renumber_map View object holding the external vertices corresponding to the internal
 * vertices of @p graph_view.
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return Tuple of the unrenumbered (external) source and destination vertex IDs.
 */
template <typename vertex_t, typename edge_t, bool store_transposed, bool dynamic = false>
std::tuple<rmm::device_uvector<vertex_t>, rmm::device_uvector<vertex_t>> unrenumber_local_int_edges(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, false, dynamic> const& graph_view,
  rmm::device_uvector<vertex_t>&& edgelist_srcs,
  rmm::device_uvector<vertex_t>&& edgelist_dsts,
  vertex_property_view_t<vertex_t, vertex_t const*> renumber_map,
  bool do_expensive_check = false);

/**
 * @ingroup graph_functions_cpp
 * @brief Renumber local external vertices to internal vertices based on the provided @p
 * renumber_map_labels.
 *
 * @deprecated This API is deprecated and replaced by `renumber_local_ext_vertices` taking a graph
 * view, taking and returning @p vertices in an `rmm::device_uvector`, and taking @p
 * renumber_map_labels in a `vertex_property_view_t`.
 *
 * Note cugraph::invalid_id<vertex_t>::value remains unchanged.
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @param handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param vertices Pointer to the vertices to be renumbered. The input external vertices are
 * renumbered to internal vertices in-place.
 * @param num_vertices Number of vertices to be renumbered.
 * @param renumber_map_labels Pointer to the external vertices corresponding to the internal
 * vertices in the range [@p local_int_vertex_first, @p local_int_vertex_last).
 * @param local_int_vertex_first The first local internal vertex (inclusive, assigned to this
 * process in multi-GPU).
 * @param local_int_vertex_last The last local internal vertex (exclusive, assigned to this process
 * in multi-GPU).
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 */
template <typename vertex_t, bool multi_gpu>
void renumber_local_ext_vertices(raft::handle_t const& handle,
                                 vertex_t* vertices /* [INOUT] */,
                                 size_t num_vertices,
                                 vertex_t const* renumber_map_labels,
                                 vertex_t local_int_vertex_first,
                                 vertex_t local_int_vertex_last,
                                 bool do_expensive_check = false);

/**
 * @ingroup graph_functions_cpp
 * @brief Renumber local external vertices to internal vertices based on the provided @p
 * renumber_map_labels.
 *
 * Note cugraph::invalid_id<vertex_t>::value remains unchanged.
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t Type of edge identifiers. Needs to be an integral type.
 * @tparam store_transposed Flag indicating whether to use sources (if false) or destinations (if
 * true) as major indices in storing edges using a 2D sparse matrix.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @param handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param graph_view Graph view object of the graph the vertices belong to.
 * @param vertices The local external vertices to be renumbered (these vertices should map to the
 * local internal vertices of @p graph_view).
 * @param renumber_map_labels View object holding the external vertices corresponding to the local
 * internal vertices of @p graph_view.
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return The renumbered (internal) vertices.
 */
template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
rmm::device_uvector<vertex_t> renumber_local_ext_vertices(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  rmm::device_uvector<vertex_t>&& vertices,
  vertex_property_view_t<vertex_t, vertex_t const*> renumber_map_labels,
  bool do_expensive_check = false);
/**
 * @ingroup graph_functions_cpp
 * @brief Construct the edge list from the graph view object.
 *
 * @deprecated This API is deprecated and replaced by `decompress_to_edgelist` taking edge
 * property views in a `std::vector` and @p renumber_map in a `vertex_property_view_t` and returning
 * edge property values in a `std::vector`.
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t Type of edge identifiers. Needs to be an integral type.
 * @tparam weight_t Type of edge weights. Needs to be a floating point type.
 * @tparam edge_type_t Type of edge types. Needs to be an integral type.
 * @tparam store_transposed Flag indicating whether to use sources (if false) or destinations (if
 * true) as major indices in storing edges using a 2D sparse matrix.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @param handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param graph_view Graph view object of the graph to be decompressed.
 * @param edge_weight_view Optional view object holding edge weights for @p graph_view.
 * @param edge_id_view Optional view object holding edge ids for @p graph_view.
 * @param edge_type_view Optional view object holding edge types for @p graph_view.
 * @param renumber_map If valid, return the renumbered edge list based on the provided @p
 * renumber_map
 * @param large_buffer_type Flag indicating the large buffer type to use when we need to create a
 * large device-accessible vector object (if the value is std::nullopt, the default RMM per-device
 * memory resource is used). The returned edge list will also be stored in the buffer type dictated
 * by this parameter.
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return Tuple of edge sources, destinations, (optional) edge weights (if
 * @p edge_weight_view.has_value() is true) and (optional) edge ids (if
 * @p edge_id_view.has_value() is true).
 */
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
  std::optional<large_buffer_type_t> large_buffer_type = std::nullopt,
  bool do_expensive_check                              = false);

/**
 * @ingroup graph_functions_cpp
 * @brief Construct the edge list from the graph view object.
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t Type of edge identifiers. Needs to be an integral type.
 * @tparam store_transposed Flag indicating whether to use sources (if false) or destinations (if
 * true) as major indices in storing edges using a 2D sparse matrix.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @tparam dynamic Flag indicating whether @p graph_view is a view of a dynamic graph (true) or a
 * static graph (false). Dynamic graphs are currently supported only in single-GPU, without edge
 * masks.
 * @param handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param graph_view Graph view object of the graph to be decompressed.
 * @param edge_property_views View objects holding edge property values (e.g. edge weights, IDs, or
 * types) for @p graph_view.
 * @param renumber_map If valid, return the renumbered edge list based on the provided @p
 * renumber_map (view object holding the external vertex IDs of the local vertices)
 * @param large_buffer_type Flag indicating the large buffer type to use when we need to create a
 * large device-accessible vector object (if the value is std::nullopt, the default RMM per-device
 * memory resource is used). The returned edge list will also be stored in the buffer type dictated
 * by this parameter.
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return Tuple of edge sources, destinations, and edge property values (one vector per element of
 * @p edge_property_views, in the same order).
 */
template <typename vertex_t,
          typename edge_t,
          bool store_transposed,
          bool multi_gpu,
          bool dynamic = false>
std::tuple<rmm::device_uvector<vertex_t>,
           rmm::device_uvector<vertex_t>,
           std::vector<arithmetic_device_uvector_t>>
decompress_to_edgelist(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu, dynamic> const& graph_view,
  std::vector<edge_arithmetic_property_view_t<edge_t, dynamic>> const& edge_property_views,
  std::optional<vertex_property_view_t<vertex_t, vertex_t const*>> renumber_map,
  std::optional<large_buffer_type_t> large_buffer_type = std::nullopt,
  bool do_expensive_check                              = false);

/**
 * @ingroup graph_functions_cpp
 * @brief Symmetrize edgelist.
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t Type of edge identifiers. Needs to be an integral type.
 * @tparam weight_t Type of edge weights. Needs to be a floating point type.
 * @tparam edge_type_t Type of edge type identifiers. Needs to be an integral type.
 * @tparam time_stamp_t Type of time. Needs to be an integral type.
 * @tparam store_transposed Flag indicating whether to use sources (if false) or destinations (if
 * true) as major indices in storing edges using a 2D sparse matrix.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 *
 * @param handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param edgelist_srcs Vector of edge source vertex IDs. If multi-GPU, applying the
 * compute_gpu_id_from_ext_edge_endpoints_t to every edge should return the local GPU ID for this
 * function to work (edges should be pre-shuffled).
 * @param edgelist_dsts Vector of edge destination vertex IDs.
 * @param edgelist_weights Vector of edge weights.
 * @param edgelist_edge_ids Vector of edge ids
 * @param edgelist_edge_types Vector of edge types
 * @param edgelist_edge_start_times Vector of edge start times
 * @param edgelist_edge_end_times Vector of edge end times
 * @param reciprocal Flag indicating whether to keep (if set to `false`) or discard (if set to
 * `true`) edges that appear only in one direction.
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return Tuple of symmetrized sources, destinations, optional weights, optional edge ids, optional
 * edge types, optional edge start times and optional edge end times
 */
template <typename vertex_t,
          typename edge_t,
          typename weight_t,
          typename edge_type_t,
          typename time_stamp_t,
          bool store_transposed,
          bool multi_gpu>
std::tuple<rmm::device_uvector<vertex_t>,
           rmm::device_uvector<vertex_t>,
           std::optional<rmm::device_uvector<weight_t>>,
           std::optional<rmm::device_uvector<edge_t>>,
           std::optional<rmm::device_uvector<edge_type_t>>,
           std::optional<rmm::device_uvector<time_stamp_t>>,
           std::optional<rmm::device_uvector<time_stamp_t>>>
symmetrize_edgelist(raft::handle_t const& handle,
                    rmm::device_uvector<vertex_t>&& edgelist_srcs,
                    rmm::device_uvector<vertex_t>&& edgelist_dsts,
                    std::optional<rmm::device_uvector<weight_t>>&& edgelist_weights,
                    std::optional<rmm::device_uvector<edge_t>>&& edgelist_edge_ids,
                    std::optional<rmm::device_uvector<edge_type_t>>&& edgelist_edge_types,
                    std::optional<rmm::device_uvector<time_stamp_t>>&& edgelist_edge_start_times,
                    std::optional<rmm::device_uvector<time_stamp_t>>&& edgelist_edge_end_times,
                    bool reciprocal,
                    bool do_expensive_check = false);

/**
 * @ingroup graph_functions_cpp
 * @brief Symmetrize the input graph.
 *
 * @deprecated This API is deprecated and replaced by `symmetrize_graph` taking and returning the
 * renumber map in a `vertex_property_t`.
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t Type of edge identifiers. Needs to be an integral type.
 * @tparam weight_t Type of edge weights. Needs to be a floating point type.
 * @tparam store_transposed Flag indicating whether to use sources (if false) or destinations (if
 * true) as major indices in storing edges using a 2D sparse matrix.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @param handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param graph Graph object to be symmetrized.
 * @param edge_weights Optional owning object holding edge weights for @p graph.
 * @param renumber_map Renumber map to recover the original vertex IDs from the renumbered vertex
 * IDs. This should be valid if multi-GPU.
 * @param reciprocal If true, an edge is kept only when the reversed edge also exists. If false,
 * keep (and symmetrize) all the edges that appear only in one direction.
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return Return a symmetrized graph, an owning object holding edge weights (if @p
 * edge_weights.has_value() is true) and a new renumber map (to recover the original vertex IDs, if
 * @p renumber_map.has_value() is true).
 */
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
                 bool reciprocal         = false,
                 bool do_expensive_check = false);

/**
 * @ingroup graph_functions_cpp
 * @brief Symmetrize the input graph.
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t Type of edge identifiers. Needs to be an integral type.
 * @tparam weight_t Type of edge weights. Needs to be a floating point type.
 * @tparam store_transposed Flag indicating whether to use sources (if false) or destinations (if
 * true) as major indices in storing edges using a 2D sparse matrix.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @param handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param graph Graph object to be symmetrized.
 * @param edge_weights Optional owning object holding edge weights for @p graph.
 * @param renumber_map Optional renumber map (stored in a vertex_property_t) to recover the original
 * vertex IDs from @p graph's vertex IDs. If provided, the new graph is created from the edges in
 * the original vertex IDs; otherwise, from the edges in @p graph's vertex IDs.
 * @param renumber Flag indicating whether to renumber vertices of the new graph or not (must be
 * true if @p multi_gpu is true). If @p renumber is false and @p renumber_map is provided, the
 * original vertex IDs should be consecutive integers starting from 0.
 * @param reciprocal If true, an edge is kept only when the reversed edge also exists. If false,
 * keep (and symmetrize) all the edges that appear only in one direction.
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return Return a symmetrized graph, an owning object holding edge weights (if @p
 * edge_weights.has_value() is true) and a new renumber map (stored in a vertex_property_t, to
 * recover the vertex IDs used in creating the new graph, if @p renumber is true).
 */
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
                 bool reciprocal         = false,
                 bool do_expensive_check = false);

/**
 * @ingroup graph_functions_cpp
 * @brief Create a symmetrized graph of the input graph.
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t Type of edge identifiers. Needs to be an integral type.
 * @tparam weight_t Type of edge weights. Needs to be a floating point type.
 * @tparam store_transposed Flag indicating whether to use sources (if false) or destinations (if
 * true) as major indices in storing edges using a 2D sparse matrix.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @param handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param graph_view Graph view object of the input graph to be symmetrized.
 * @param edge_weight_view Optional view object holding edge weights for @p graph_view.
 * @param renumber_map Optional view object holding the renumber map (for the local vertex
 * partition range) to recover the original vertex IDs from @p graph_view's vertex IDs. If
 * provided, the new graph is created from the edges in the original vertex IDs; otherwise, from
 * the edges in @p graph_view's vertex IDs.
 * @param renumber Flag indicating whether to renumber vertices of the new graph or not (must be
 * true if @p multi_gpu is true). If @p renumber is false and @p renumber_map is provided, the
 * original vertex IDs should be consecutive integers starting from 0.
 * @param reciprocal If true, an edge is kept only when the reversed edge also exists. If false,
 * keep (and symmetrize) all the edges that appear only in one direction.
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return Return a symmetrized graph, an owning object holding edge weights (if @p
 * edge_weight_view.has_value() is true) and a new renumber map (stored in a vertex_property_t, to
 * recover the vertex IDs used in creating the new graph, if @p renumber is true).
 */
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
                 bool reciprocal         = false,
                 bool do_expensive_check = false);

/**
 * @ingroup graph_functions_cpp
 * @brief Transpose the input graph.
 *
 * @deprecated This API is deprecated and replaced by `transpose_graph` taking and returning the
 * renumber map in a `vertex_property_t`.
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t Type of edge identifiers. Needs to be an integral type.
 * @tparam weight_t Type of edge weights. Needs to be a floating point type.
 * @tparam store_transposed Flag indicating whether to use sources (if false) or destinations (if
 * true) as major indices in storing edges using a 2D sparse matrix.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @param handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param graph Graph object to be transposed.
 * @param edge_weights Optional owning object holding edge weights for @p graph.
 * @param renumber_map Renumber map to recover the original vertex IDs from the renumbered vertex
 * IDs. This should be valid if multi-GPU.
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return Return a transposed graph, an owning object holding edge weights (if @p
 * edge_weights.has_value() is true) and a new renumber map (to recover the original vertex IDs, if
 * @p renumber_map.has_value() is true).
 */
template <typename vertex_t,
          typename edge_t,
          typename weight_t,
          bool store_transposed,
          bool multi_gpu>
std::tuple<graph_t<vertex_t, edge_t, store_transposed, multi_gpu>,
           std::optional<edge_property_t<edge_t, weight_t>>,
           std::optional<rmm::device_uvector<vertex_t>>>
transpose_graph(raft::handle_t const& handle,
                graph_t<vertex_t, edge_t, store_transposed, multi_gpu>&& graph,
                std::optional<edge_property_t<edge_t, weight_t>>&& edge_weights,
                std::optional<rmm::device_uvector<vertex_t>>&& renumber_map,
                bool do_expensive_check = false);

/**
 * @ingroup graph_functions_cpp
 * @brief Transpose the input graph.
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t Type of edge identifiers. Needs to be an integral type.
 * @tparam weight_t Type of edge weights. Needs to be a floating point type.
 * @tparam store_transposed Flag indicating whether to use sources (if false) or destinations (if
 * true) as major indices in storing edges using a 2D sparse matrix.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @param handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param graph Graph object to be transposed.
 * @param edge_weights Optional owning object holding edge weights for @p graph.
 * @param renumber_map Optional renumber map (stored in a vertex_property_t) to recover the original
 * vertex IDs from @p graph's vertex IDs. If provided, the new graph is created from the edges in
 * the original vertex IDs; otherwise, from the edges in @p graph's vertex IDs.
 * @param renumber Flag indicating whether to renumber vertices of the new graph or not (must be
 * true if @p multi_gpu is true). If @p renumber is false and @p renumber_map is provided, the
 * original vertex IDs should be consecutive integers starting from 0.
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return Return a transposed graph, an owning object holding edge weights (if @p
 * edge_weights.has_value() is true) and a new renumber map (stored in a vertex_property_t, to
 * recover the vertex IDs used in creating the new graph, if @p renumber is true).
 */
template <typename vertex_t,
          typename edge_t,
          typename weight_t,
          bool store_transposed,
          bool multi_gpu>
std::tuple<graph_t<vertex_t, edge_t, store_transposed, multi_gpu>,
           std::optional<edge_property_t<edge_t, weight_t>>,
           std::optional<vertex_property_t<vertex_t, vertex_t>>>
transpose_graph(raft::handle_t const& handle,
                graph_t<vertex_t, edge_t, store_transposed, multi_gpu>&& graph,
                std::optional<edge_property_t<edge_t, weight_t>>&& edge_weights,
                std::optional<vertex_property_t<vertex_t, vertex_t>>&& renumber_map,
                bool renumber,
                bool do_expensive_check = false);

/**
 * @ingroup graph_functions_cpp
 * @brief Create a transposed graph of the input graph.
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t Type of edge identifiers. Needs to be an integral type.
 * @tparam weight_t Type of edge weights. Needs to be a floating point type.
 * @tparam store_transposed Flag indicating whether to use sources (if false) or destinations (if
 * true) as major indices in storing edges using a 2D sparse matrix.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @param handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param graph_view Graph view object of the input graph to be transposed.
 * @param edge_weight_view Optional view object holding edge weights for @p graph_view.
 * @param renumber_map Optional view object holding the renumber map (for the local vertex
 * partition range) to recover the original vertex IDs from @p graph_view's vertex IDs. If
 * provided, the new graph is created from the edges in the original vertex IDs; otherwise, from
 * the edges in @p graph_view's vertex IDs.
 * @param renumber Flag indicating whether to renumber vertices of the new graph or not (must be
 * true if @p multi_gpu is true). If @p renumber is false and @p renumber_map is provided, the
 * original vertex IDs should be consecutive integers starting from 0.
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return Return a transposed graph, an owning object holding edge weights (if @p
 * edge_weight_view.has_value() is true) and a new renumber map (stored in a vertex_property_t, to
 * recover the vertex IDs used in creating the new graph, if @p renumber is true).
 */
template <typename vertex_t,
          typename edge_t,
          typename weight_t,
          bool store_transposed,
          bool multi_gpu>
std::tuple<graph_t<vertex_t, edge_t, store_transposed, multi_gpu>,
           std::optional<edge_property_t<edge_t, weight_t>>,
           std::optional<vertex_property_t<vertex_t, vertex_t>>>
transpose_graph(raft::handle_t const& handle,
                graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
                std::optional<edge_property_view_t<edge_t, weight_t const*>> edge_weight_view,
                std::optional<vertex_property_view_t<vertex_t, vertex_t const*>> renumber_map,
                bool renumber,
                bool do_expensive_check = false);

/**
 * @ingroup graph_functions_cpp
 * @brief Transpose the storage format (no change in an actual graph topology).
 *
 * @deprecated This API is deprecated and replaced by `transpose_graph_storage` taking and returning
 * the renumber map in a `vertex_property_t`.
 *
 * In SG, convert between CSR and CSC. In multi-GPU, currently convert between CSR + DCSR hybrid
 * and CSC + DCSC hybrid (but the internal representation in multi-GPU is subject to change).
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t Type of edge identifiers. Needs to be an integral type.
 * @tparam weight_t Type of edge weights. Needs to be a floating point type.
 * @tparam store_transposed Flag indicating whether to use sources (if false) or destinations (if
 * true) as major indices in storing edges using a 2D sparse matrix.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @param handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param graph Graph object to transpose its storage format.
 * @param edge_weights Optional owning object holding edge weights for @p graph.
 * @param renumber_map Renumber map to recover the original vertex IDs from the renumbered vertex
 * IDs. This should be valid if multi-GPU.
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return std::tuple<graph_t<vertex_t, edge_t, weight_t, !store_transposed, multi_gpu>,
 * @return Return a storage transposed graph, an owning object holding edge weights (if @p
 * edge_weights.has_value() is true) and a new renumber map (to recover the original vertex IDs, if
 * @p renumber_map.has_value() is true).
 */
template <typename vertex_t,
          typename edge_t,
          typename weight_t,
          bool store_transposed,
          bool multi_gpu>
std::tuple<graph_t<vertex_t, edge_t, !store_transposed, multi_gpu>,
           std::optional<edge_property_t<edge_t, weight_t>>,
           std::optional<rmm::device_uvector<vertex_t>>>
transpose_graph_storage(raft::handle_t const& handle,
                        graph_t<vertex_t, edge_t, store_transposed, multi_gpu>&& graph,
                        std::optional<edge_property_t<edge_t, weight_t>>&& edge_weights,
                        std::optional<rmm::device_uvector<vertex_t>>&& renumber_map,
                        bool do_expensive_check = false);

/**
 * @ingroup graph_functions_cpp
 * @brief Transpose the storage format (no change in an actual graph topology).
 *
 * In SG, convert between CSR and CSC. In multi-GPU, currently convert between CSR + DCSR hybrid
 * and CSC + DCSC hybrid (but the internal representation in multi-GPU is subject to change).
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t Type of edge identifiers. Needs to be an integral type.
 * @tparam weight_t Type of edge weights. Needs to be a floating point type.
 * @tparam store_transposed Flag indicating whether to use sources (if false) or destinations (if
 * true) as major indices in storing edges using a 2D sparse matrix.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @param handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param graph Graph object to transpose its storage format.
 * @param edge_weights Optional owning object holding edge weights for @p graph.
 * @param renumber_map Optional renumber map (stored in a vertex_property_t) to recover the original
 * vertex IDs from @p graph's vertex IDs. If provided, the new graph is created from the edges in
 * the original vertex IDs; otherwise, from the edges in @p graph's vertex IDs.
 * @param renumber Flag indicating whether to renumber vertices of the new graph or not (must be
 * true if @p multi_gpu is true). If @p renumber is false and @p renumber_map is provided, the
 * original vertex IDs should be consecutive integers starting from 0.
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return Return a storage transposed graph, an owning object holding edge weights (if @p
 * edge_weights.has_value() is true) and a new renumber map (stored in a vertex_property_t, to
 * recover the vertex IDs used in creating the new graph, if @p renumber is true).
 */
template <typename vertex_t,
          typename edge_t,
          typename weight_t,
          bool store_transposed,
          bool multi_gpu>
std::tuple<graph_t<vertex_t, edge_t, !store_transposed, multi_gpu>,
           std::optional<edge_property_t<edge_t, weight_t>>,
           std::optional<vertex_property_t<vertex_t, vertex_t>>>
transpose_graph_storage(raft::handle_t const& handle,
                        graph_t<vertex_t, edge_t, store_transposed, multi_gpu>&& graph,
                        std::optional<edge_property_t<edge_t, weight_t>>&& edge_weights,
                        std::optional<vertex_property_t<vertex_t, vertex_t>>&& renumber_map,
                        bool renumber,
                        bool do_expensive_check = false);

/**
 * @ingroup graph_functions_cpp
 * @brief Create a graph with the transposed storage format (no change in an actual graph
 * topology) of the input graph.
 *
 * In SG, convert between CSR and CSC. In multi-GPU, currently convert between CSR + DCSR hybrid
 * and CSC + DCSC hybrid (but the internal representation in multi-GPU is subject to change).
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t Type of edge identifiers. Needs to be an integral type.
 * @tparam weight_t Type of edge weights. Needs to be a floating point type.
 * @tparam store_transposed Flag indicating whether to use sources (if false) or destinations (if
 * true) as major indices in storing edges using a 2D sparse matrix.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @param handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param graph_view Graph view object of the input graph to transpose its storage format.
 * @param edge_weight_view Optional view object holding edge weights for @p graph_view.
 * @param renumber_map Optional view object holding the renumber map (for the local vertex
 * partition range) to recover the original vertex IDs from @p graph_view's vertex IDs. If
 * provided, the new graph is created from the edges in the original vertex IDs; otherwise, from
 * the edges in @p graph_view's vertex IDs.
 * @param renumber Flag indicating whether to renumber vertices of the new graph or not (must be
 * true if @p multi_gpu is true). If @p renumber is false and @p renumber_map is provided, the
 * original vertex IDs should be consecutive integers starting from 0.
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return Return a storage transposed graph, an owning object holding edge weights (if @p
 * edge_weight_view.has_value() is true) and a new renumber map (stored in a vertex_property_t, to
 * recover the vertex IDs used in creating the new graph, if @p renumber is true).
 */
template <typename vertex_t,
          typename edge_t,
          typename weight_t,
          bool store_transposed,
          bool multi_gpu>
std::tuple<graph_t<vertex_t, edge_t, !store_transposed, multi_gpu>,
           std::optional<edge_property_t<edge_t, weight_t>>,
           std::optional<vertex_property_t<vertex_t, vertex_t>>>
transpose_graph_storage(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  std::optional<edge_property_view_t<edge_t, weight_t const*>> edge_weight_view,
  std::optional<vertex_property_view_t<vertex_t, vertex_t const*>> renumber_map,
  bool renumber,
  bool do_expensive_check = false);

/**
 * @ingroup graph_functions_cpp
 * @brief Compute the coarsened graph.
 *
 * @deprecated This API is deprecated and replaced by `coarsen_graph` taking @p labels in a
 * `vertex_property_view_t` and returning the renumber map in a `vertex_property_t`.
 *
 * Aggregates the vertices with the same label to a new vertex in the output coarsened graph.
 * Multi-edges in the coarsened graph are collapsed to a single edge with its weight equal to the
 * sum of multi-edge weights.
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t Type of edge identifiers. Needs to be an integral type.
 * @tparam weight_t Type of edge weights. Needs to be a floating point type.
 * @tparam store_transposed Flag indicating whether to use sources (if false) or destinations (if
 * true) as major indices in storing edges using a 2D sparse matrix.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @param handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param graph_view Graph view object of the input graph to be coarsened.
 * @param edge_weight_view Optional view object holding edge weights for @p graph_view.
 * @param labels Vertex labels (assigned to this process in multi-GPU) to be used in coarsening.
 * @param renumber Flag indicating whether to renumber vertices or not (must be true if @p multi_gpu
 * is true). Setting @p renumber to false is highly discouraged except for testing as this
 * negatively affects the performance and memory footprint. If @p renumber is set to true, @p labels
 * should have only non-negative integers and the number of vertices is assumed to be the maximum
 * element in @p labels (reduced over the entire set of GPUs in multi-GPU) + 1. This may produce
 * many isolated vertices if the number of unique elements (over the entire set of GPUs in
 * multi-GPU) in @p labels is much smaller than the assumed number of vertices.
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return Tuple of the coarsened graph, coarsened graph edge weights (if @p
 * edge_weight_view.has_value() is true) and the renumber map (if @p renumber is true).
 */
template <typename vertex_t,
          typename edge_t,
          typename weight_t,
          bool store_transposed,
          bool multi_gpu>
std::tuple<graph_t<vertex_t, edge_t, store_transposed, multi_gpu>,
           std::optional<edge_property_t<edge_t, weight_t>>,
           std::optional<rmm::device_uvector<vertex_t>>>
coarsen_graph(raft::handle_t const& handle,
              graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
              std::optional<edge_property_view_t<edge_t, weight_t const*>> edge_weight_view,
              vertex_t const* labels,
              bool renumber,
              bool do_expensive_check = false);

/**
 * @ingroup graph_functions_cpp
 * @brief Compute the coarsened graph.
 *
 * Aggregates the vertices with the same label to a new vertex in the output coarsened graph.
 * Multi-edges in the coarsened graph are collapsed to a single edge with its weight equal to the
 * sum of multi-edge weights.
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t Type of edge identifiers. Needs to be an integral type.
 * @tparam weight_t Type of edge weights. Needs to be a floating point type.
 * @tparam store_transposed Flag indicating whether to use sources (if false) or destinations (if
 * true) as major indices in storing edges using a 2D sparse matrix.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @param handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param graph_view Graph view object of the input graph to be coarsened.
 * @param edge_weight_view Optional view object holding edge weights for @p graph_view.
 * @param labels View object holding vertex labels (for the local vertex partition range) to be
 * used in coarsening.
 * @param renumber Flag indicating whether to renumber vertices or not (must be true if @p multi_gpu
 * is true). Setting @p renumber to false is highly discouraged except for testing as this
 * negatively affects the performance and memory footprint. If @p renumber is set to true, @p labels
 * should have only non-negative integers and the number of vertices is assumed to be the maximum
 * element in @p labels (reduced over the entire set of GPUs in multi-GPU) + 1. This may produce
 * many isolated vertices if the number of unique elements (over the entire set of GPUs in
 * multi-GPU) in @p labels is much smaller than the assumed number of vertices.
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return Tuple of the coarsened graph, coarsened graph edge weights (if @p
 * edge_weight_view.has_value() is true) and the renumber map (stored in a vertex_property_t, if @p
 * renumber is true).
 */
template <typename vertex_t,
          typename edge_t,
          typename weight_t,
          bool store_transposed,
          bool multi_gpu>
std::tuple<graph_t<vertex_t, edge_t, store_transposed, multi_gpu>,
           std::optional<edge_property_t<edge_t, weight_t>>,
           std::optional<vertex_property_t<vertex_t, vertex_t>>>
coarsen_graph(raft::handle_t const& handle,
              graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
              std::optional<edge_property_view_t<edge_t, weight_t const*>> edge_weight_view,
              vertex_property_view_t<vertex_t, vertex_t const*> labels,
              bool renumber,
              bool do_expensive_check = false);

/**
 * @ingroup graph_functions_cpp
 * @brief Relabel old labels to new labels.
 *
 * @deprecated This API is deprecated and replaced by `relabel` taking old and new labels in
 * `raft::device_span` objects partitioned following the internal or external vertex partitioning
 * and taking and returning @p labels in an `rmm::device_uvector`.
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @param handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param old_new_label_pairs Pairs of an old label and the corresponding new label (each process
 * holds only part of the entire old labels and the corresponding new labels; partitioning can be
 * arbitrary).
 * @param num_label_pairs Number of (old, new) label pairs.
 * @param labels Labels to be relabeled. This initially holds old labels. Old labels are updated to
 * new labels in-place ([INOUT] parameter).
 * @param num_labels Number of labels to be relabeled.
 * @param skip_missing_labels Flag dictating the behavior on missing labels (@p labels contains old
 * labels missing in @p old_new_label_pairs). If set to true, missing elements are skipped (not
 * relabeled). If set to false, undefined behavior (if @p do_expensive_check is set to true, this
 * function will throw an exception).
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return rmm::device_uvector<vertex_t> New labels corresponding to the @p old_labels.
 */
template <typename vertex_t, bool multi_gpu>
void relabel(raft::handle_t const& handle,
             std::tuple<vertex_t const*, vertex_t const*> old_new_label_pairs,
             vertex_t num_label_pairs,
             vertex_t* labels /* [INOUT] */,
             vertex_t num_labels,
             bool skip_missing_labels,
             bool do_expensive_check = false);

/**
 * @ingroup graph_functions_cpp
 * @brief Relabel old labels to new labels.
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @param handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param old_labels Old labels (each process holds only part of the entire old labels). Should be
 * unique across all processes. In multi-GPU, if @p vertex_partition_range_lasts.has_value() is
 * true, each process should hold the old labels belonging to its local vertex partition range
 * (internal vertex partitioning). Otherwise, each process should hold the old labels mapped to the
 * process by the external vertex partitioning.
 * @param new_labels New labels corresponding to the old labels in @p old_labels. Should have the
 * same size as @p old_labels.
 * @param labels Labels to be relabeled. This holds old labels.
 * @param vertex_partition_range_lasts Last (exclusive) vertex IDs of the vertex partition ranges
 * (ordered by vertex partition ID) to use the internal vertex partitioning for @p old_labels. If
 * std::nullopt, @p old_labels should follow the external vertex partitioning. Ignored in
 * single-GPU.
 * @param skip_missing_labels Flag dictating the behavior on missing labels (@p labels contains old
 * labels missing in @p old_labels). If set to true, missing elements are skipped (not relabeled).
 * If set to false, undefined behavior (if @p do_expensive_check is set to true, this function will
 * throw an exception).
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return rmm::device_uvector<vertex_t> New labels corresponding to the old labels in @p labels.
 */
template <typename vertex_t, bool multi_gpu>
rmm::device_uvector<vertex_t> relabel(
  raft::handle_t const& handle,
  raft::device_span<vertex_t const> old_labels,
  raft::device_span<vertex_t const> new_labels,
  rmm::device_uvector<vertex_t>&& labels,
  std::optional<raft::host_span<vertex_t const>> vertex_partition_range_lasts,
  bool skip_missing_labels,
  bool do_expensive_check = false);

/**
 * @ingroup graph_functions_cpp
 * @brief extract induced subgraph(s).
 *
 * @deprecated This API is deprecated and replaced by `extract_induced_subgraphs` taking edge
 * property views in a `std::vector` and returning edge sources, edge destinations, and edge
 * property values in a `std::vector`.
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t Type of edge identifiers. Needs to be an integral type.
 * @tparam weight_t Type of edge weights.
 * @tparam store_transposed Flag indicating whether to use sources (if false) or destinations (if
 * true) as major indices in storing edges using a 2D sparse matrix.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @param handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param graph_view Graph view object, we extract induced subgraphs from @p graph_view.
 * @param edge_weight_view Optional view object holding edge weights for @p graph_view.
 * @param subgraph_offsets Span pointing to subgraph vertex offsets
 * @param subgraph_vertices Span pointing to subgraph vertices.
 *        @p subgraph_offsets and @p subgraph_vertices provide vertex sets (or local vertex sets in
 * multi-GPU) for @p subgraph_offsets.size() - 1 subgraphs to extract.  For the i'th subgraph to
 * extract, one can extract the (local-)vertex set by accessing a subset of @p subgraph_vertices,
 * where the range of the subset is [@p subgraph_offsetes[i], @p subgraph_offsets[i + 1]). In
 * multi-GPU, the vertex set for each subgraph is distributed in multiple-GPUs and each GPU holds
 *        only the vertices that are local to the GPU.
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return Quadraplet of edge major (destination if @p store_transposed is true, source otherwise)
 * vertices, edge minor (source if @p store_transposed  is true, destination otherwise) vertices,
 * edge weights (if @p edge_weight_view.has_value() is true), and edge offsets for each induced
 * subgraphs (size == num_subgraphs + 1). The sizes of the edge major & minor vertices are
 * edge_offsets[num_subgraphs].
 */
template <typename vertex_t,
          typename edge_t,
          typename weight_t,
          bool store_transposed,
          bool multi_gpu>
std::tuple<rmm::device_uvector<vertex_t>,
           rmm::device_uvector<vertex_t>,
           std::optional<rmm::device_uvector<weight_t>>,
           rmm::device_uvector<size_t>>
extract_induced_subgraphs(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  std::optional<edge_property_view_t<edge_t, weight_t const*>> edge_weight_view,
  raft::device_span<size_t const> subgraph_offsets,
  raft::device_span<vertex_t const> subgraph_vertices,
  bool do_expensive_check = false);

/**
 * @ingroup graph_functions_cpp
 * @brief extract induced subgraph(s).
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t Type of edge identifiers. Needs to be an integral type.
 * @tparam store_transposed Flag indicating whether to use sources (if false) or destinations (if
 * true) as major indices in storing edges using a 2D sparse matrix.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @param handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param graph_view Graph view object, we extract induced subgraphs from @p graph_view.
 * @param edge_property_views View objects holding edge property values (e.g. edge weights, IDs, or
 * types) for @p graph_view.
 * @param subgraph_offsets Span pointing to subgraph vertex offsets
 * @param subgraph_vertices Span pointing to subgraph vertices.
 *        @p subgraph_offsets and @p subgraph_vertices provide vertex sets (or local vertex sets in
 * multi-GPU) for @p subgraph_offsets.size() - 1 subgraphs to extract.  For the i'th subgraph to
 * extract, one can extract the (local-)vertex set by accessing a subset of @p subgraph_vertices,
 * where the range of the subset is [@p subgraph_offsetes[i], @p subgraph_offsets[i + 1]). In
 * multi-GPU, the vertex set for each subgraph is distributed in multiple-GPUs and each GPU holds
 *        only the vertices that are local to the GPU.
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return Quadruplet of edge sources, edge destinations, edge property values (one vector per
 * element of @p edge_property_views, in the same order), and edge offsets for each induced subgraph
 * (size == num_subgraphs + 1). The sizes of the edge sources, destinations, and property values are
 * edge_offsets[num_subgraphs].
 */
template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
std::tuple<rmm::device_uvector<vertex_t>,
           rmm::device_uvector<vertex_t>,
           std::vector<arithmetic_device_uvector_t>,
           rmm::device_uvector<size_t>>
extract_induced_subgraphs(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  std::vector<edge_arithmetic_property_view_t<edge_t>> const& edge_property_views,
  raft::device_span<size_t const> subgraph_offsets,
  raft::device_span<vertex_t const> subgraph_vertices,
  bool do_expensive_check = false);

// FIXME: this code should be re-factored (there should be a header file for this function including
// implementation) to support different types (arithmetic types or thrust tuple of arithmetic types)
// of edge properties.
/**
 * @ingroup graph_functions_cpp
 * @brief create a graph from (the optional vertex list and) the given edge list (with optional edge
 * IDs and types).
 *
 * @deprecated This API is deprecated and replaced by `create_graph`, which returns the renumber map
 * in a `vertex_property_t`.
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t Type of edge identifiers. Needs to be an integral type.
 * @tparam store_transposed Flag indicating whether to use sources (if false) or destinations (if
 * true) as major indices in storing edges using a 2D sparse matrix.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @param handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param vertices  If valid, part of the entire set of vertices in the graph to be renumbered.
 * This parameter can be used to include isolated vertices. If @p renumber is false and @p vertices
 * is valid, @p vertices elements should be consecutive integers starting from 0. If multi-GPU,
 * applying the compute_gpu_id_from_vertex_t to every vertex should return the local GPU ID for this
 * function to work (vertices should be pre-shuffled).
 * @param edgelist_srcs Vector of edge source vertex IDs. If multi-GPU, applying the
 * compute_gpu_id_from_ext_edge_endpoints_t to every edge should return the local GPU ID for this
 * function to work (edges should be pre-shuffled).
 * @param edgelist_dsts Vector of edge destination vertex IDs.
 * @param edgelist_edge_properties Vector of edge properties for edges
 * @param graph_properties Properties of the graph represented by the input (optional vertex list
 * and) edge list.
 * @param renumber Flag indicating whether to renumber vertices or not (must be true if @p multi_gpu
 * is true).
 * @param large_vertex_buffer_type Flag indicating the large buffer type to use when we need to
 * create a per-vertex device-accessible vector object (if the value is std::nullopt, the default
 * RMM per-device memory resource is used). The per-vertex vectors in the created graph will also be
 * stored in the buffer type dictated by this parameter.
 * @param large_edge_buffer_type Flag indicating the large buffer type to use when we need to create
 * a per-edge device-accessible vector object (if the value is std::nullopt, the default RMM
 * per-device memory resource is used). The per-edge vectors in the created graph will also be
 * stored in the buffer type dictated by this parameter.
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return Tuple of the generated graph and optional edge_property_t objects storing the provided
 * edge properties and a renumber map (if @p renumber is true).
 */
template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
std::tuple<graph_t<vertex_t, edge_t, store_transposed, multi_gpu>,
           std::vector<edge_arithmetic_property_t<edge_t>>,
           std::optional<rmm::device_uvector<vertex_t>>>
create_graph_from_edgelist(
  raft::handle_t const& handle,
  std::optional<rmm::device_uvector<vertex_t>>&& vertices,
  rmm::device_uvector<vertex_t>&& edgelist_srcs,
  rmm::device_uvector<vertex_t>&& edgelist_dsts,
  std::vector<arithmetic_device_uvector_t>&& edgelist_edge_properties,
  graph_properties_t graph_properties,
  bool renumber,
  std::optional<large_buffer_type_t> large_vertex_buffer_type = std::nullopt,
  std::optional<large_buffer_type_t> large_edge_buffer_type   = std::nullopt,
  bool do_expensive_check                                     = false);

/**
 * @ingroup graph_functions_cpp
 * @brief create a graph from (the optional vertex list and) the given edge list (with optional edge
 * IDs and types).
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t Type of edge identifiers. Needs to be an integral type.
 * @tparam store_transposed Flag indicating whether to use sources (if false) or destinations (if
 * true) as major indices in storing edges using a 2D sparse matrix.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @tparam dynamic Flag indicating whether to create a dynamic graph (true) or a static graph
 * (false). Dynamic graphs are currently supported only in single-GPU.
 * @param handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param vertices  If valid, part of the entire set of vertices in the graph to be renumbered.
 * This parameter can be used to include isolated vertices. If @p renumber is false and @p vertices
 * is valid, @p vertices elements should be consecutive integers starting from 0. If multi-GPU,
 * applying the compute_gpu_id_from_vertex_t to every vertex should return the local GPU ID for this
 * function to work (vertices should be pre-shuffled).
 * @param edgelist_srcs Vector of edge source vertex IDs. If multi-GPU, applying the
 * compute_gpu_id_from_ext_edge_endpoints_t to every edge should return the local GPU ID for this
 * function to work (edges should be pre-shuffled).
 * @param edgelist_dsts Vector of edge destination vertex IDs.
 * @param edgelist_edge_properties Vector of edge properties for edges
 * @param graph_properties Properties of the graph represented by the input (optional vertex list
 * and) edge list.
 * @param renumber Flag indicating whether to renumber vertices or not (must be true if @p multi_gpu
 * is true).
 * @param large_vertex_buffer_type Flag indicating the large buffer type to use when we need to
 * create a per-vertex device-accessible vector object (if the value is std::nullopt, the default
 * RMM per-device memory resource is used). The per-vertex vectors in the created graph will also be
 * stored in the buffer type dictated by this parameter.
 * @param large_edge_buffer_type Flag indicating the large buffer type to use when we need to create
 * a per-edge device-accessible vector object (if the value is std::nullopt, the default RMM
 * per-device memory resource is used). The per-edge vectors in the created graph will also be
 * stored in the buffer type dictated by this parameter.
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return Tuple of the generated graph and optional edge_property_t objects storing the provided
 * edge properties and a renumber map (if @p renumber is true) stored in a vertex_property_t.
 */
template <typename vertex_t,
          typename edge_t,
          bool store_transposed,
          bool multi_gpu,
          bool dynamic = false>
std::tuple<graph_t<vertex_t, edge_t, store_transposed, multi_gpu, dynamic>,
           std::vector<edge_arithmetic_property_t<edge_t, dynamic>>,
           std::optional<vertex_property_t<vertex_t, vertex_t>>>
create_graph(raft::handle_t const& handle,
             std::optional<rmm::device_uvector<vertex_t>>&& vertices,
             rmm::device_uvector<vertex_t>&& edgelist_srcs,
             rmm::device_uvector<vertex_t>&& edgelist_dsts,
             std::vector<arithmetic_device_uvector_t>&& edgelist_edge_properties,
             graph_properties_t graph_properties,
             bool renumber,
             std::optional<large_buffer_type_t> large_vertex_buffer_type = std::nullopt,
             std::optional<large_buffer_type_t> large_edge_buffer_type   = std::nullopt,
             bool do_expensive_check                                     = false);

/**
 * @ingroup graph_functions_cpp
 * @brief create a graph from (the optional vertex list and) the given edge list (with optional edge
 * IDs and types).
 *
 * @deprecated This API is deprecated and replaced by `create_graph`, which returns the renumber map
 * in a `vertex_property_t`.
 *
 * This version takes edge list in multiple chunks (e.g. edge data from multiple files).
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t Type of edge identifiers. Needs to be an integral type.
 * @tparam store_transposed Flag indicating whether to use sources (if false) or destinations (if
 * true) as major indices in storing edges using a 2D sparse matrix.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @param handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param vertices  If valid, part of the entire set of vertices in the graph to be renumbered.
 * This parameter can be used to include isolated vertices. If @p renumber is false and @p vertices
 * is valid, @p vertices elements should be consecutive integers starting from 0. If multi-GPU,
 * applying the compute_gpu_id_from_vertex_t to every vertex should return the local GPU ID for this
 * function to work (vertices should be pre-shuffled).
 * @param edgelist_srcs Vectors of edge source vertex IDs. If multi-GPU, applying the
 * compute_gpu_id_from_ext_edge_endpoints_t to every edge should return the local GPU ID for this
 * function to work (edges should be pre-shuffled).
 * @param edgelist_dsts Vectors of edge destination vertex IDs.
 * @param edgelist_edge_properties Vector of edge properties for edges
 * @param graph_properties Properties of the graph represented by the input (optional vertex list
 * and) edge list.
 * @param renumber Flag indicating whether to renumber vertices or not (must be true if @p multi_gpu
 * is true).
 * @param large_vertex_buffer_type Flag indicating the large buffer type to use when we need to
 * create a per-vertex device-accessible vector object (if the value is std::nullopt, the default
 * RMM per-device memory resource is used). The per-vertex vectors in the created graph will also be
 * stored in the buffer type dictated by this parameter.
 * @param large_edge_buffer_type Flag indicating the large buffer type to use when we need to create
 * a per-edge device-accessible vector object (if the value is std::nullopt, the default RMM
 * per-device memory resource is used). The per-edge vectors in the created graph will also be
 * stored in the buffer type dictated by this parameter.
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return Tuple of the generated graph and optional edge_property_t objects storing the provided
 * edge properties and a renumber map (if @p renumber is true).
 */
template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
std::tuple<graph_t<vertex_t, edge_t, store_transposed, multi_gpu>,
           std::vector<edge_arithmetic_property_t<edge_t>>,
           std::optional<rmm::device_uvector<vertex_t>>>
create_graph_from_edgelist(
  raft::handle_t const& handle,
  std::optional<rmm::device_uvector<vertex_t>>&& vertices,
  std::vector<rmm::device_uvector<vertex_t>>&& edgelist_srcs,
  std::vector<rmm::device_uvector<vertex_t>>&& edgelist_dsts,
  std::vector<std::vector<arithmetic_device_uvector_t>>&& edgelist_edge_properties,
  graph_properties_t graph_properties,
  bool renumber,
  std::optional<large_buffer_type_t> large_vertex_buffer_type = std::nullopt,
  std::optional<large_buffer_type_t> large_edge_buffer_type   = std::nullopt,
  bool do_expensive_check                                     = false);

/**
 * @ingroup graph_functions_cpp
 * @brief create a graph from (the optional vertex list and) the given edge list (with optional edge
 * IDs and types).
 *
 * This version takes edge list in multiple chunks (e.g. edge data from multiple files).
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t Type of edge identifiers. Needs to be an integral type.
 * @tparam store_transposed Flag indicating whether to use sources (if false) or destinations (if
 * true) as major indices in storing edges using a 2D sparse matrix.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @tparam dynamic Flag indicating whether to create a dynamic graph (true) or a static graph
 * (false). Dynamic graphs are currently supported only in single-GPU.
 * @param handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param vertices  If valid, part of the entire set of vertices in the graph to be renumbered.
 * This parameter can be used to include isolated vertices. If @p renumber is false and @p vertices
 * is valid, @p vertices elements should be consecutive integers starting from 0. If multi-GPU,
 * applying the compute_gpu_id_from_vertex_t to every vertex should return the local GPU ID for this
 * function to work (vertices should be pre-shuffled).
 * @param edgelist_srcs Vectors of edge source vertex IDs. If multi-GPU, applying the
 * compute_gpu_id_from_ext_edge_endpoints_t to every edge should return the local GPU ID for this
 * function to work (edges should be pre-shuffled).
 * @param edgelist_dsts Vectors of edge destination vertex IDs.
 * @param edgelist_edge_properties Vector of edge properties for edges
 * @param graph_properties Properties of the graph represented by the input (optional vertex list
 * and) edge list.
 * @param renumber Flag indicating whether to renumber vertices or not (must be true if @p multi_gpu
 * is true).
 * @param large_vertex_buffer_type Flag indicating the large buffer type to use when we need to
 * create a per-vertex device-accessible vector object (if the value is std::nullopt, the default
 * RMM per-device memory resource is used). The per-vertex vectors in the created graph will also be
 * stored in the buffer type dictated by this parameter.
 * @param large_edge_buffer_type Flag indicating the large buffer type to use when we need to create
 * a per-edge device-accessible vector object (if the value is std::nullopt, the default RMM
 * per-device memory resource is used). The per-edge vectors in the created graph will also be
 * stored in the buffer type dictated by this parameter.
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return Tuple of the generated graph and optional edge_property_t objects storing the provided
 * edge properties and a renumber map (if @p renumber is true) stored in a vertex_property_t.
 */
template <typename vertex_t,
          typename edge_t,
          bool store_transposed,
          bool multi_gpu,
          bool dynamic = false>
std::tuple<graph_t<vertex_t, edge_t, store_transposed, multi_gpu, dynamic>,
           std::vector<edge_arithmetic_property_t<edge_t, dynamic>>,
           std::optional<vertex_property_t<vertex_t, vertex_t>>>
create_graph(raft::handle_t const& handle,
             std::optional<rmm::device_uvector<vertex_t>>&& vertices,
             std::vector<rmm::device_uvector<vertex_t>>&& edgelist_srcs,
             std::vector<rmm::device_uvector<vertex_t>>&& edgelist_dsts,
             std::vector<std::vector<arithmetic_device_uvector_t>>&& edgelist_edge_properties,
             graph_properties_t graph_properties,
             bool renumber,
             std::optional<large_buffer_type_t> large_vertex_buffer_type = std::nullopt,
             std::optional<large_buffer_type_t> large_edge_buffer_type   = std::nullopt,
             bool do_expensive_check                                     = false);

/**
 * @ingroup graph_functions_cpp
 * @brief      Find all 2-hop neighbors in the graph
 *
 * Find pairs of vertices in the input graph such that each pair is connected by
 * a path that is two hops in length.
 *
 * @throws     cugraph::logic_error when an error occurs.
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t Type of edge identifiers. Needs to be an integral type.
 * @tparam store_transposed Flag indicating whether to use sources (if false) or destinations (if
 * true) as major indices in storing edges using a 2D sparse matrix.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @param  handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param  graph The input graph object
 * @param  start_vertices Optional list of starting vertices to discover two-hop neighbors of
 * @param  do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return tuple containing pairs of vertices that are 2-hops apart.
 */
template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
std::tuple<rmm::device_uvector<vertex_t>, rmm::device_uvector<vertex_t>> get_two_hop_neighbors(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  std::optional<raft::device_span<vertex_t const>> start_vertices,
  bool do_expensive_check = false);

/**
 * @ingroup graph_functions_cpp
 * @brief Compute per-vertex incoming edge degrees.
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t Type of edge identifiers. Needs to be an integral type.
 * @tparam store_transposed Flag indicating whether to use sources (if false) or destinations (if
 * true) as major indices in storing edges using a 2D sparse matrix.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @param  handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param graph_view Graph view object of the input graph to compute per-vertex incoming edge
 * degrees.
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return Incoming edge degrees for the vertices assigned to this process.
 */
template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
vertex_property_t<vertex_t, edge_t> compute_in_degrees(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  bool do_expensive_check = false);

/**
 * @ingroup graph_functions_cpp
 * @brief Compute per-vertex outgoing edge degrees.
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t Type of edge identifiers. Needs to be an integral type.
 * @tparam store_transposed Flag indicating whether to use sources (if false) or destinations (if
 * true) as major indices in storing edges using a 2D sparse matrix.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @param  handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param graph_view Graph view object of the input graph to compute per-vertex outgoing edge
 * degrees.
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return Outgoing edge degrees for the vertices assigned to this process.
 */
template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
vertex_property_t<vertex_t, edge_t> compute_out_degrees(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  bool do_expensive_check = false);

/**
 * @ingroup graph_functions_cpp
 * @brief Compute maximum per-vertex incoming edge degree.
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t Type of edge identifiers. Needs to be an integral type.
 * @tparam store_transposed Flag indicating whether to use sources (if false) or destinations (if
 * true) as major indices in storing edges using a 2D sparse matrix.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @param  handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param graph_view Graph view object of the input graph to compute the maximum per-vertex incoming
 * edge degree.
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return Maximum per-vertex incoming edge degree.
 */
template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
edge_t compute_max_in_degree(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  bool do_expensive_check = false);

/**
 * @ingroup graph_functions_cpp
 * @brief Compute maximum per-vertex outgoing edge degree.
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t Type of edge identifiers. Needs to be an integral type.
 * @tparam store_transposed Flag indicating whether to use sources (if false) or destinations (if
 * true) as major indices in storing edges using a 2D sparse matrix.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @param  handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param graph_view Graph view object of the input graph to compute the maximum per-vertex outgoing
 * edge degree.
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return Maximum per-vertex outgoing edge degree.
 */
template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
edge_t compute_max_out_degree(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  bool do_expensive_check = false);

/**
 * @ingroup graph_functions_cpp
 * @brief Count self-loops.
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t Type of edge identifiers. Needs to be an integral type.
 * @tparam store_transposed Flag indicating whether to use sources (if false) or destinations (if
 * true) as major indices in storing edges using a 2D sparse matrix.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @param  handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param graph_view Graph view object of the input graph to count self-loops.
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return Number of self-loops.
 */
template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
edge_t count_self_loops(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  bool do_expensive_check = false);

/**
 * @ingroup graph_functions_cpp
 * @brief Count multi-edges.
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t Type of edge identifiers. Needs to be an integral type.
 * @tparam store_transposed Flag indicating whether to use sources (if false) or destinations (if
 * true) as major indices in storing edges using a 2D sparse matrix.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @param  handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param graph_view Graph view object of the input graph to count multi-edges.
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return Number of multi-edges.
 */
template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
edge_t count_multi_edges(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  bool do_expensive_check = false);

/**
 * @ingroup graph_functions_cpp
 * @brief Query the existence of the given edges.
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t Type of edge identifiers. Needs to be an integral type.
 * @tparam store_transposed Flag indicating whether to use sources (if false) or destinations (if
 * true) as major indices in storing edges using a 2D sparse matrix.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @param  handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param graph_view Graph view object of the input graph to query edge existence.
 * @param edge_srcs Sources of the edges to query. In multi-GPU, (@p edge_srcs, @p edge_dsts) pairs
 * should be pre-shuffled (e.g. by calling `shuffle_int_edges`).
 * @param edge_dsts Destinations of the edges to query.
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return A vector of size @p edge_srcs.size(). The i'th element is true if the i'th queried edge
 * exists and false otherwise.
 */
template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
rmm::device_uvector<bool> query_edge_existence(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  raft::device_span<vertex_t const> edge_srcs,
  raft::device_span<vertex_t const> edge_dsts,
  bool do_expensive_check = false);

/**
 * @ingroup graph_functions_cpp
 * @brief Compute the multiplicities of the given edges.
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t Type of edge identifiers. Needs to be an integral type.
 * @tparam store_transposed Flag indicating whether to use sources (if false) or destinations (if
 * true) as major indices in storing edges using a 2D sparse matrix.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @param  handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param graph_view Graph view object of the input graph to compute edge multiplicities. Should be
 * a multigraph (use `query_edge_existence` for non-multigraphs).
 * @param edge_srcs Sources of the edges to compute multiplicities. In multi-GPU, (@p edge_srcs, @p
 * edge_dsts) pairs should be pre-shuffled (e.g. by calling `shuffle_int_edges`).
 * @param edge_dsts Destinations of the edges to compute multiplicities.
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return A vector of size @p edge_srcs.size(). The i'th element is the multiplicity of the i'th
 * queried edge.
 */
template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
rmm::device_uvector<edge_t> compute_edge_multiplicities(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  raft::device_span<vertex_t const> edge_srcs,
  raft::device_span<vertex_t const> edge_dsts,
  bool do_expensive_check = false);

/**
 * @ingroup graph_functions_cpp
 * @brief Compute per-vertex incoming edge weight sums.
 *
 * @deprecated This API is deprecated and replaced by `compute_in_weight_sums` returning a
 * `vertex_property_t`.
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t Type of edge identifiers. Needs to be an integral type.
 * @tparam weight_t Type of edge weights. Needs to be a floating point type.
 * @tparam store_transposed Flag indicating whether to use sources (if false) or destinations (if
 * true) as major indices in storing edges using a 2D sparse matrix.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @param  handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param graph_view Graph view object of the input graph to compute per-vertex incoming edge weight
 * sums.
 * @param edge_weight_view View object holding edge weights for @p graph_view.
 * @return Incoming edge weight sums for each vertex.
 */
template <typename vertex_t,
          typename edge_t,
          typename weight_t,
          bool store_transposed,
          bool multi_gpu>
rmm::device_uvector<weight_t> compute_in_weight_sums(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  edge_property_view_t<edge_t, weight_t const*> edge_weight_view);

/**
 * @ingroup graph_functions_cpp
 * @brief Compute per-vertex incoming edge weight sums.
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t Type of edge identifiers. Needs to be an integral type.
 * @tparam weight_t Type of edge weights. Needs to be a floating point type.
 * @tparam store_transposed Flag indicating whether to use sources (if false) or destinations (if
 * true) as major indices in storing edges using a 2D sparse matrix.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @param  handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param graph_view Graph view object of the input graph to compute per-vertex incoming edge weight
 * sums.
 * @param edge_weight_view View object holding edge weights for @p graph_view.
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return Incoming edge weight sums for the vertices assigned to this process.
 */
// FIXME: do_expensive_check does not have a default value for now as a call without
// do_expensive_check would conflict with the deprecated overload above. Once the deprecated
// overload is deleted, set the default value to false like other functions.
template <typename vertex_t,
          typename edge_t,
          typename weight_t,
          bool store_transposed,
          bool multi_gpu>
vertex_property_t<vertex_t, weight_t> compute_in_weight_sums(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  edge_property_view_t<edge_t, weight_t const*> edge_weight_view,
  bool do_expensive_check);

/**
 * @ingroup graph_functions_cpp
 * @brief Compute per-vertex outgoing edge weight sums.
 *
 * @deprecated This API is deprecated and replaced by `compute_out_weight_sums` returning a
 * `vertex_property_t`.
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t Type of edge identifiers. Needs to be an integral type.
 * @tparam weight_t Type of edge weights. Needs to be a floating point type.
 * @tparam store_transposed Flag indicating whether to use sources (if false) or destinations (if
 * true) as major indices in storing edges using a 2D sparse matrix.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @param  handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param graph_view Graph view object of the input graph to compute per-vertex outgoing edge weight
 * sums.
 * @param edge_weight_view View object holding edge weights for @p graph_view.
 * @return Outgoing edge weight sums for each vertex.
 */
template <typename vertex_t,
          typename edge_t,
          typename weight_t,
          bool store_transposed,
          bool multi_gpu>
rmm::device_uvector<weight_t> compute_out_weight_sums(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  edge_property_view_t<edge_t, weight_t const*> edge_weight_view);

/**
 * @ingroup graph_functions_cpp
 * @brief Compute per-vertex outgoing edge weight sums.
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t Type of edge identifiers. Needs to be an integral type.
 * @tparam weight_t Type of edge weights. Needs to be a floating point type.
 * @tparam store_transposed Flag indicating whether to use sources (if false) or destinations (if
 * true) as major indices in storing edges using a 2D sparse matrix.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @param  handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param graph_view Graph view object of the input graph to compute per-vertex outgoing edge weight
 * sums.
 * @param edge_weight_view View object holding edge weights for @p graph_view.
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return Outgoing edge weight sums for the vertices assigned to this process.
 */
// FIXME: do_expensive_check does not have a default value for now as a call without
// do_expensive_check would conflict with the deprecated overload above. Once the deprecated
// overload is deleted, set the default value to false like other functions.
template <typename vertex_t,
          typename edge_t,
          typename weight_t,
          bool store_transposed,
          bool multi_gpu>
vertex_property_t<vertex_t, weight_t> compute_out_weight_sums(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  edge_property_view_t<edge_t, weight_t const*> edge_weight_view,
  bool do_expensive_check);

/**
 * @ingroup graph_functions_cpp
 * @brief Compute maximum per-vertex incoming edge weight sums.
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t Type of edge identifiers. Needs to be an integral type.
 * @tparam weight_t Type of edge weights. Needs to be a floating point type.
 * @tparam store_transposed Flag indicating whether to use sources (if false) or destinations (if
 * true) as major indices in storing edges using a 2D sparse matrix.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @param  handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param graph_view Graph view object of the input graph to compute the maximum per-vertex incoming
 * edge weight sums.
 * @param edge_weight_view View object holding edge weights for @p graph_view.
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return Maximum per-vertex incoming edge weight sums.
 */
template <typename vertex_t,
          typename edge_t,
          typename weight_t,
          bool store_transposed,
          bool multi_gpu>
weight_t compute_max_in_weight_sum(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  edge_property_view_t<edge_t, weight_t const*> edge_weight_view,
  bool do_expensive_check = false);

/**
 * @ingroup graph_functions_cpp
 * @brief Compute maximum per-vertex outgoing edge weight sums.
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t Type of edge identifiers. Needs to be an integral type.
 * @tparam weight_t Type of edge weights. Needs to be a floating point type.
 * @tparam store_transposed Flag indicating whether to use sources (if false) or destinations (if
 * true) as major indices in storing edges using a 2D sparse matrix.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @param  handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param graph_view Graph view object of the input graph to compute the maximum per-vertex outgoing
 * edge weight sums.
 * @param edge_weight_view View object holding edge weights for @p graph_view.
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return Maximum per-vertex outgoing edge weight sums.
 */
template <typename vertex_t,
          typename edge_t,
          typename weight_t,
          bool store_transposed,
          bool multi_gpu>
weight_t compute_max_out_weight_sum(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  edge_property_view_t<edge_t, weight_t const*> edge_weight_view,
  bool do_expensive_check = false);

/**
 * @ingroup graph_functions_cpp
 * @brief Sum the weights of the entire set of edges.
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t Type of edge identifiers. Needs to be an integral type.
 * @tparam weight_t Type of edge weights. Needs to be a floating point type.
 * @tparam store_transposed Flag indicating whether to use sources (if false) or destinations (if
 * true) as major indices in storing edges using a 2D sparse matrix.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @param  handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param graph_view Graph view object of the input graph to sum the edge weights.
 * @param edge_weight_view View object holding edge weights for @p graph_view.
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return Sum of the weights of the entire set of edges.
 */
template <typename vertex_t,
          typename edge_t,
          typename weight_t,
          bool store_transposed,
          bool multi_gpu>
weight_t compute_total_edge_weight(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  edge_property_view_t<edge_t, weight_t const*> edge_weight_view,
  bool do_expensive_check = false);

/**
 * @ingroup graph_functions_cpp
 * @brief Select random vertices
 *
 * @deprecated This API is deprecated and replaced by the overload below that takes @p rng_state
 * right after @p handle.
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t Type of edge identifiers. Needs to be an integral type.
 * @tparam weight_t Type of edge weights. Needs to be a floating point type.
 * @tparam store_transposed Flag indicating whether to use sources (if false) or destinations (if
 * true) as major indices in storing edges using a 2D sparse matrix.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @param  handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param graph_view Graph view object of the input graph to select random vertices from.
 * @param given_set Distributed set to sample from. If @p given_set is not specified, sample from
 *  the entire vertex range provided by @p graph_view.
 * @param  rng_state The RngState instance holding pseudo-random number generator state.
 * @param  select_count The number of vertices to select from the graph
 * @param  with_replacement If true, select with replacement, if false select without replacement
 * @param  sort_vertices If true, return the sorted vertices (in the ascending order).
 * @return Device vector of selected vertices.
 */
template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
rmm::device_uvector<vertex_t> select_random_vertices(
  raft::handle_t const& handle,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  std::optional<raft::device_span<vertex_t const>> given_set,
  raft::random::RngState& rng_state,
  size_t select_count,
  bool with_replacement,
  bool sort_vertices,
  bool do_expensive_check = false);

/**
 * @ingroup graph_functions_cpp
 * @brief Select random vertices
 *
 * @tparam vertex_t Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t Type of edge identifiers. Needs to be an integral type.
 * @tparam store_transposed Flag indicating whether to use sources (if false) or destinations (if
 * true) as major indices in storing edges using a 2D sparse matrix.
 * @tparam multi_gpu Flag indicating whether template instantiation should target single-GPU (false)
 * or multi-GPU (true).
 * @param  handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param  rng_state The RngState instance holding pseudo-random number generator state.
 * @param graph_view Graph view object of the input graph to select random vertices from.
 * @param given_set Distributed set to sample from. If @p given_set is not specified, sample from
 *  the entire vertex range provided by @p graph_view.
 * @param  select_count The number of vertices to select from the graph
 * @param  with_replacement If true, select with replacement, if false select without replacement
 * @param  sort_vertices If true, return the sorted vertices (in the ascending order).
 * @param  do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return Device vector of selected vertices.
 */
template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
rmm::device_uvector<vertex_t> select_random_vertices(
  raft::handle_t const& handle,
  raft::random::RngState& rng_state,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  std::optional<raft::device_span<vertex_t const>> given_set,
  size_t select_count,
  bool with_replacement,
  bool sort_vertices,
  bool do_expensive_check = false);

/**
 * @ingroup graph_functions_cpp
 * @brief Remove self loops from an edge list
 *
 * @tparam vertex_t    Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t      Type of edge identifiers. Needs to be an integral type.
 * @tparam weight_t    Type of edge weight. Currently float and double are supported.
 * @tparam edge_type_t Type of edge type. Needs to be an integral type.
 * @tparam time_stamp_t Type of time.  Needs to be an integral type.
 *
 * @param handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param edgelist_srcs  List of source vertex ids
 * @param edgelist_dsts  List of destination vertex ids
 * @param edgelist_weights  Optional list of edge weights
 * @param edgelist_edge_ids  Optional list of edge ids
 * @param edgelist_edge_types  Optional list of edge types
 * @param edgelist_edge_start_times  Optional list of edge start times
 * @param edgelist_edge_end_times  Optional list of edge end times
 * @param large_buffer_type Flag indicating the large buffer type to use when we need to create a
 * large device-accessible vector object (if the value is std::nullopt, the default RMM per-device
 * memory resource is used). The returned edge list will also be stored in the buffer type dictated
 * by this parameter.
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return Tuple of vectors storing edge sources, destinations, optional weights, optional edge ids,
 * optional edge types, optional edge start times and optional edge end times.
 */
template <typename vertex_t,
          typename edge_t,
          typename weight_t,
          typename edge_type_t,
          typename time_stamp_t>
std::tuple<rmm::device_uvector<vertex_t>,
           rmm::device_uvector<vertex_t>,
           std::optional<rmm::device_uvector<weight_t>>,
           std::optional<rmm::device_uvector<edge_t>>,
           std::optional<rmm::device_uvector<edge_type_t>>,
           std::optional<rmm::device_uvector<time_stamp_t>>,
           std::optional<rmm::device_uvector<time_stamp_t>>>
remove_self_loops(raft::handle_t const& handle,
                  rmm::device_uvector<vertex_t>&& edgelist_srcs,
                  rmm::device_uvector<vertex_t>&& edgelist_dsts,
                  std::optional<rmm::device_uvector<weight_t>>&& edgelist_weights,
                  std::optional<rmm::device_uvector<edge_t>>&& edgelist_edge_ids,
                  std::optional<rmm::device_uvector<edge_type_t>>&& edgelist_edge_types,
                  std::optional<rmm::device_uvector<time_stamp_t>>&& edgelist_edge_start_times,
                  std::optional<rmm::device_uvector<time_stamp_t>>&& edgelist_edge_end_times,
                  std::optional<large_buffer_type_t> large_buffer_type = std::nullopt,
                  bool do_expensive_check                              = false);

/**
 * @ingroup graph_functions_cpp
 * @brief Remove all but one edge when a multi-edge exists.
 *
 * When a multi-edge exists, one of the edges will remain. If @p keep_min_value_edge is false, an
 * arbitrary edge will be selected among the edges in the multi-edge. If @p keep_min_value_edge is
 * true, the edge with the minimum value will be selected. The edge weights will be first compared
 * (if @p edgelist_weights.has_value() is true); edge IDs will be compared next (if @p
 * edgelist_edge_ids.has_value() is true); and edge types (if @p edgelist_edge_types.has_value() is
 * true) will compared last.
 *
 * In an MG context it is assumed that edges have been shuffled to the proper GPU,
 * in which case any multi-edges will be on the same GPU.
 *
 * This version takes edges in a single chunk.
 *
 * @tparam vertex_t    Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t      Type of edge identifiers. Needs to be an integral type.
 * @tparam weight_t    Type of edge weight. Currently float and double are supported.
 * @tparam edge_type_t Type of edge type. Needs to be an integral type.
 * @tparam time_stamp_t Type of time.  Needs to be an integral type.
 *
 * @param handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param edgelist_srcs  List of source vertex ids
 * @param edgelist_dsts  List of destination vertex ids
 * @param edgelist_weights  Optional list of edge weights
 * @param edgelist_edge_ids  Optional list of edge ids
 * @param edgelist_edge_types  Optional list of edge types
 * @param edgelist_edge_start_times  Optional list of edge start times
 * @param edgelist_edge_end_times  Optional list of edge end times
 * @param keep_min_value_edge Flag indicating whether to keep an arbitrary edge (false) or the
 * minimum value edge (true) among the edges in a multi-edge. Relevant only if @p
 * edgelist_weights.has_value() | @p edgelist_edge_ids.has_value() | @p
 * edgelist_edge_types.has_value() | @p edgelist_edge_start_times.has_value() | @p
 * edgelist_edge_end_times.has_value()is true. If each edge has more than one property values, edge
 * property values are compared in the order of weight (if valid), edge ID (if valid), edge type (if
 * valid), edge start time (if valid) and edge end time (if valid). Setting this to true incurs
 * performance overhead as this requires more comparisons.
 * @param large_buffer_type Flag indicating the large buffer type to use when we need to create a
 * large device-accessible vector object (if the value is std::nullopt, the default RMM per-device
 * memory resource is used). The returned edge list will also be stored in the buffer type dictated
 * by this parameter.
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return Tuple of rmm::device_uvector objects storing edge sources, destinations, optional
 * weights, optional edge ids, optional edge types, optional edge start times and optional edge end
 * times.
 */
template <typename vertex_t,
          typename edge_t,
          typename weight_t,
          typename edge_type_t,
          typename time_stamp_t>
std::tuple<rmm::device_uvector<vertex_t>,
           rmm::device_uvector<vertex_t>,
           std::optional<rmm::device_uvector<weight_t>>,
           std::optional<rmm::device_uvector<edge_t>>,
           std::optional<rmm::device_uvector<edge_type_t>>,
           std::optional<rmm::device_uvector<time_stamp_t>>,
           std::optional<rmm::device_uvector<time_stamp_t>>>
remove_multi_edges(raft::handle_t const& handle,
                   rmm::device_uvector<vertex_t>&& edgelist_srcs,
                   rmm::device_uvector<vertex_t>&& edgelist_dsts,
                   std::optional<rmm::device_uvector<weight_t>>&& edgelist_weights,
                   std::optional<rmm::device_uvector<edge_t>>&& edgelist_edge_ids,
                   std::optional<rmm::device_uvector<edge_type_t>>&& edgelist_edge_types,
                   std::optional<rmm::device_uvector<time_stamp_t>>&& edgelist_edge_start_times,
                   std::optional<rmm::device_uvector<time_stamp_t>>&& edgelist_edge_edge_times,
                   bool keep_min_value_edge                             = false,
                   std::optional<large_buffer_type_t> large_buffer_type = std::nullopt,
                   bool do_expensive_check                              = false);

/**
 * @ingroup graph_functions_cpp
 * @brief Remove all but one edge when a multi-edge exists.
 *
 * When a multi-edge exists, one of the edges will remain. If @p keep_min_value_edge is false, an
 * arbitrary edge will be selected among the edges in the multi-edge. If @p keep_min_value_edge is
 * true, the edge with the minimum value will be selected. The edge weights will be first compared
 * (if @p edgelist_weights.has_value() is true); edge IDs will be compared next (if @p
 * edgelist_edge_ids.has_value() is true); and edge types (if @p edgelist_edge_types.has_value() is
 * true) will compared last.
 *
 * In an MG context it is assumed that edges have been shuffled to the proper GPU,
 * in which case any multi-edges will be on the same GPU.
 *
 * This version takes edges in multiple chunks.
 *
 * @tparam vertex_t    Type of vertex identifiers. Needs to be an integral type.
 * @tparam edge_t      Type of edge identifiers. Needs to be an integral type.
 * @tparam weight_t    Type of edge weight. Currently float and double are supported.
 * @tparam edge_type_t Type of edge type. Needs to be an integral type.
 * @tparam time_stamp_t Type of time.  Needs to be an integral type.
 *
 * @param handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param edgelist_srcs  Vector of source vertex id lists (one vector element per edge chunk)
 * @param edgelist_dsts  Vector of destination vertex id lists (one vector element per edge chunk)
 * @param edgelist_weights  Optional vector of edge weight lists (one vector element per edge chunk)
 * @param edgelist_edge_ids  Optional vector of edge id lists (one vector element per edge chunk)
 * @param edgelist_edge_types  Optional vector of edge type lists (one vector element per edge
 * chunk)
 * @param edgelist_edge_start_times  Optional vector of edge start time lists (one vector element
 * per edge chunk)
 * @param edgelist_edge_end_times  Optional vector of edge end time lists (one vector element per
 * edge chunk)
 * @param keep_min_value_edge Flag indicating whether to keep an arbitrary edge (false) or the
 * minimum value edge (true) among the edges in a multi-edge. Relevant only if @p
 * edgelist_weights.has_value() | @p edgelist_edge_ids.has_value() | @p
 * edgelist_edge_types.has_value() | @p edgelist_edge_start_times.has_value() | @p
 * edgelist_edge_end_times.has_value()is true. If each edge has more than one property values, edge
 * property values are compared in the order of weight (if valid), edge ID (if valid), edge type (if
 * valid), edge start time (if valid) and edge end time (if valid). Setting this to true incurs
 * performance overhead as this requires more comparisons.
 * @param large_buffer_type Flag indicating the large buffer type to use when we need to create a
 * large device-accessible vector object (if the value is std::nullopt, the default RMM per-device
 * memory resource is used). The returned edge list will also be stored in the buffer type dictated
 * by this parameter.
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return Tuple of std::vector objects holding rmm::device_uvector objects (# device_uvector
 * objects per std::vector = # edge chunks) storing edge sources, destinations, optional weights,
 * optional edge ids, optional edge types, optional edge start times and optional edge end times.
 */
template <typename vertex_t,
          typename edge_t,
          typename weight_t,
          typename edge_type_t,
          typename time_stamp_t>
std::tuple<std::vector<rmm::device_uvector<vertex_t>>,
           std::vector<rmm::device_uvector<vertex_t>>,
           std::optional<std::vector<rmm::device_uvector<weight_t>>>,
           std::optional<std::vector<rmm::device_uvector<edge_t>>>,
           std::optional<std::vector<rmm::device_uvector<edge_type_t>>>,
           std::optional<std::vector<rmm::device_uvector<time_stamp_t>>>,
           std::optional<std::vector<rmm::device_uvector<time_stamp_t>>>>
remove_multi_edges(
  raft::handle_t const& handle,
  std::vector<rmm::device_uvector<vertex_t>>&& edgelist_srcs,
  std::vector<rmm::device_uvector<vertex_t>>&& edgelist_dsts,
  std::optional<std::vector<rmm::device_uvector<weight_t>>>&& edgelist_weights,
  std::optional<std::vector<rmm::device_uvector<edge_t>>>&& edgelist_edge_ids,
  std::optional<std::vector<rmm::device_uvector<edge_type_t>>>&& edgelist_edge_types,
  std::optional<std::vector<rmm::device_uvector<time_stamp_t>>>&& edgelist_edge_start_times,
  std::optional<std::vector<rmm::device_uvector<time_stamp_t>>>&& edgelist_edge_edge_times,
  bool keep_min_value_edge                             = false,
  std::optional<large_buffer_type_t> large_buffer_type = std::nullopt,
  bool do_expensive_check                              = false);

}  // namespace CUGRAPH_EXPORT cugraph
