/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "detail/gather_sampled_properties.cuh"
#include "detail/output_labels.cuh"
#include "detail/sampling_result_utils.hpp"
#include "detail/sampling_utils.hpp"
#include "utilities/validation_checks.hpp"

#include <cugraph/detail/utility_wrappers.hpp>
#include <cugraph/graph.hpp>
#include <cugraph/graph_functions.hpp>
#include <cugraph/sampling_functions.hpp>
#include <cugraph/utilities/host_scalar_comm.hpp>
#include <cugraph/utilities/thrust_wrappers/fill.hpp>
#include <cugraph/vertex_partition_view.hpp>

#include <raft/core/handle.hpp>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <memory>
#include <tuple>
#include <type_traits>

namespace cugraph {
namespace detail {

template <typename vertex_t,
          typename edge_t,
          typename weight_t,
          typename edge_type_t,
          typename bias_t,
          typename label_t,
          bool store_transposed,
          bool multi_gpu>
std::tuple<rmm::device_uvector<vertex_t>,
           rmm::device_uvector<vertex_t>,
           std::optional<rmm::device_uvector<weight_t>>,
           std::optional<rmm::device_uvector<edge_t>>,
           std::optional<rmm::device_uvector<edge_type_t>>,
           std::optional<rmm::device_uvector<int32_t>>,
           std::optional<rmm::device_uvector<label_t>>,
           std::optional<rmm::device_uvector<size_t>>>
neighbor_sample_impl(raft::handle_t const& handle,
                     raft::random::RngState& rng_state,
                     graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
                     std::optional<edge_property_view_t<edge_t, weight_t const*>> edge_weight_view,
                     std::optional<edge_property_view_t<edge_t, edge_t const*>> edge_id_view,
                     std::optional<edge_property_view_t<edge_t, edge_type_t const*>> edge_type_view,
                     std::optional<edge_property_view_t<edge_t, bias_t const*>> edge_bias_view,
                     raft::device_span<vertex_t const> starting_vertices,
                     std::optional<raft::device_span<label_t const>> starting_vertex_labels,
                     std::optional<raft::device_span<int32_t const>> label_to_output_comm_rank,
                     raft::host_span<int32_t const> fan_out,
                     std::optional<edge_type_t> num_edge_types,  // valid if heterogeneous sampling
                     sampling_flags_t sampling_flags,
                     bool do_expensive_check)
{
  using time_stamp_t = int32_t;

  static_assert(std::is_floating_point_v<bias_t>);
  static_assert(std::is_same_v<bias_t, weight_t>);

  if constexpr (!multi_gpu) {
    CUGRAPH_EXPECTS(!label_to_output_comm_rank,
                    "cannot specify output GPU mapping in SG implementation");
  }

  CUGRAPH_EXPECTS(
    !label_to_output_comm_rank || starting_vertex_labels,
    "cannot specify output GPU mapping without also specifying starting_vertex_labels");

  if (do_expensive_check) {
    if (edge_bias_view) {
      auto [num_negative_edge_weights, num_overflows] =
        check_edge_bias_values(handle, graph_view, *edge_bias_view);

      CUGRAPH_EXPECTS(
        num_negative_edge_weights == 0,
        "Invalid input argument: input edge bias values should have non-negative values.");
      CUGRAPH_EXPECTS(num_overflows == 0,
                      "Invalid input argument: sum of neighboring edge bias values should not "
                      "exceed std::numeric_limits<bias_t>::max() for any vertex.");
    }

    CUGRAPH_EXPECTS(
      cugraph::count_invalid_vertices(
        handle,
        graph_view,
        raft::device_span<vertex_t const>{starting_vertices.data(), starting_vertices.size()}) == 0,
      "Invalid input arguments: there are invalid input vertices.");

    // FIXME: Check that every edge type in edge_type_view lies in [0, *num_edge_types) when
    // num_edge_types is set. Nothing here or in check_input_edges (sampling_post_processing_impl)
    // checks graph edge types on this path, so an out-of-range type is sampled silently. cugraph's
    // Python layer (python/cugraph_python/src/sampling.cu) checks it for now; move that check here
    // when it is done in libcugraph.
  }

  CUGRAPH_EXPECTS(fan_out.size() > 0, "Invalid input argument: number of levels must be non-zero.");
  CUGRAPH_EXPECTS(
    fan_out.size() <= static_cast<size_t>(std::numeric_limits<int32_t>::max()),
    "Invalid input argument: number of levels should not overflow int32_t");  // as we use int32_t
                                                                              // to store hops

  // Get the number of hops. If homogeneous neighbor sample, num_edge_types = 1.

  auto num_hops = raft::div_rounding_up_safe(
    fan_out.size(), static_cast<size_t>(num_edge_types ? *num_edge_types : edge_type_t{1}));

  rmm::device_uvector<vertex_t> frontier_vertices(0, handle.get_stream());

  auto frontier_vertex_labels =
    starting_vertex_labels
      ? std::make_optional(rmm::device_uvector<label_t>{0, handle.get_stream()})
      : std::nullopt;

  std::optional<std::tuple<rmm::device_uvector<vertex_t>,
                           std::optional<rmm::device_uvector<label_t>>,
                           std::optional<rmm::device_uvector<time_stamp_t>>>>
    vertex_used_as_source{std::nullopt};

  if (sampling_flags.prior_sources_behavior == prior_sources_behavior_t::EXCLUDE) {
    vertex_used_as_source = std::make_optional(
      std::make_tuple(rmm::device_uvector<vertex_t>{0, handle.get_stream()},
                      starting_vertex_labels
                        ? std::make_optional(rmm::device_uvector<label_t>{0, handle.get_stream()})
                        : std::nullopt,
                      std::optional<rmm::device_uvector<time_stamp_t>>{std::nullopt}));
  }

  // Edge property views and span are unchanged across hop iterations; build once and reuse.  The
  // push order below defines the fixed schema of every sampled edge list's property-column vector
  // (see produced_edge_list_t): [weight?, edge_id?, edge_type?].
  std::vector<edge_arithmetic_property_view_t<edge_t>> edge_property_views{};
  if (edge_weight_view) edge_property_views.push_back(*edge_weight_view);
  if (edge_id_view) edge_property_views.push_back(*edge_id_view);
  if (edge_type_view) edge_property_views.push_back(*edge_type_view);
  auto const edge_prop_span = raft::host_span<edge_arithmetic_property_view_t<edge_t>>{
    edge_property_views.data(), edge_property_views.size()};
  size_t const n_edge_props = edge_property_views.size();

  // Fixed index of each edge-property column within a produced edge list's property vector,
  // matching the edge_property_views push order above.
  size_t prop_pos = 0;
  auto const weight_prop_idx =
    edge_weight_view ? std::make_optional(prop_pos++) : std::optional<size_t>{std::nullopt};
  auto const edge_id_prop_idx =
    edge_id_view ? std::make_optional(prop_pos++) : std::optional<size_t>{std::nullopt};
  auto const edge_type_prop_idx =
    edge_type_view ? std::make_optional(prop_pos++) : std::optional<size_t>{std::nullopt};

  // Edge types are only a filter key for heterogeneous sampling. Homogeneous sampling may still
  // carry edge types as an output property, so keep edge_type_view in edge_property_views above.
  auto const edge_type_filter_view = num_edge_types ? edge_type_view : std::nullopt;

  // Every sampled edge list produced across all hops, in output order.  Each entry owns its source
  // / destination vertices, the property columns (schema above), the optional per-edge label, and
  // the hop it was produced at.  The final result is the concatenation of these entries.
  using produced_edge_list_t = std::tuple<rmm::device_uvector<vertex_t>,
                                          rmm::device_uvector<vertex_t>,
                                          std::vector<cugraph::arithmetic_device_uvector_t>,
                                          std::optional<rmm::device_uvector<label_t>>,
                                          int32_t>;
  std::vector<produced_edge_list_t> produced_edge_lists{};
  produced_edge_lists.reserve(num_hops * 2);  // at most a biased/uniform + a gather list per hop

  std::optional<rmm::device_uvector<vertex_t>> visited_minors{std::nullopt};
  std::optional<rmm::device_uvector<label_t>> visited_minor_labels{std::nullopt};

  if (sampling_flags.disjoint_sampling) {
    // Initialize empty visited sets, then populate using the same MG-aware routine
    // used after sampling to ensure proper distribution/aggregation.
    visited_minors = std::make_optional(rmm::device_uvector<vertex_t>(0, handle.get_stream()));
    if (starting_vertex_labels) {
      visited_minor_labels =
        std::make_optional(rmm::device_uvector<label_t>(0, handle.get_stream()));
    }
    auto [updated_visited_minors, updated_visited_minor_labels] =
      detail::update_dst_visited_vertices_and_labels<vertex_t, edge_t, multi_gpu>(
        handle,
        graph_view,
        std::move(*visited_minors),
        std::move(visited_minor_labels),
        starting_vertices,
        starting_vertex_labels ? std::make_optional(*starting_vertex_labels) : std::nullopt);
    visited_minors       = std::make_optional(std::move(updated_visited_minors));
    visited_minor_labels = std::move(updated_visited_minor_labels);
  }

  for (size_t hop = 0; hop < num_hops; ++hop) {
    {
      size_t local_frontier_size = (hop == 0) ? starting_vertices.size() : frontier_vertices.size();
      size_t frontier_size       = local_frontier_size;
      if constexpr (multi_gpu) {
        frontier_size = host_scalar_allreduce(
          handle.get_comms(), local_frontier_size, raft::comms::op_t::SUM, handle.get_stream());
      }
      if (frontier_size == 0) { break; }
    }

    std::optional<std::vector<size_t>> level_Ks{std::nullopt};
    std::unique_ptr<bool[]> gather_flags{};
    std::vector<raft::device_span<vertex_t const>> next_frontier_vertex_spans{};
    auto next_frontier_vertex_label_spans =
      starting_vertex_labels ? std::make_optional<std::vector<raft::device_span<label_t const>>>()
                             : std::nullopt;
    std::optional<std::vector<raft::device_span<time_stamp_t const>>>
      next_frontier_vertex_time_spans{std::nullopt};

    auto start_offset = hop * (num_edge_types ? *num_edge_types : edge_type_t{1});
    auto end_offset =
      start_offset +
      std::min(static_cast<size_t>((num_edge_types ? *num_edge_types : edge_type_t{1})),
               fan_out.size() -
                 hop * static_cast<size_t>(num_edge_types ? *num_edge_types : edge_type_t{1}));
    for (size_t i = start_offset; i < end_offset; ++i) {
      if (fan_out[i] > 0) {
        if (!level_Ks) {
          level_Ks = std::vector<size_t>(num_edge_types ? *num_edge_types : edge_type_t{1}, 0);
        }
        (*level_Ks)[i - start_offset] = fan_out[i];
      } else if (fan_out[i] < 0) {
        if (!gather_flags) {
          gather_flags = std::make_unique<bool[]>(
            static_cast<size_t>(num_edge_types ? *num_edge_types : edge_type_t{1}));
        }
        gather_flags[i - start_offset] = true;
      }
    }

    if (level_Ks) {
      rmm::device_uvector<vertex_t> srcs(0, handle.get_stream());
      rmm::device_uvector<vertex_t> dsts(0, handle.get_stream());
      std::vector<cugraph::arithmetic_device_uvector_t> sampled_edge_properties{};
      std::optional<rmm::device_uvector<label_t>> labels{std::nullopt};

      if (visited_minors) {
        cugraph::arithmetic_device_uvector_t unvis_multi_index{std::monostate{}};
        std::tie(srcs, dsts, unvis_multi_index, labels, visited_minors, visited_minor_labels) =
          sample_edges_to_unvisited_neighbors(
            handle,
            rng_state,
            graph_view,
            n_edge_props,
            edge_type_view
              ? std::make_optional<edge_arithmetic_property_view_t<edge_t>>(*edge_type_view)
              : std::nullopt,
            edge_bias_view
              ? std::make_optional<edge_arithmetic_property_view_t<edge_t>>(*edge_bias_view)
              : std::nullopt,
            hop == 0 ? starting_vertices
                     : raft::device_span<vertex_t const>(frontier_vertices.data(),
                                                         frontier_vertices.size()),
            hop == 0 ? starting_vertex_labels
            : starting_vertex_labels
              ? std::make_optional(raft::device_span<label_t const>(frontier_vertex_labels->data(),
                                                                    frontier_vertex_labels->size()))
              : std::nullopt,
            raft::host_span<size_t const>(level_Ks->data(), level_Ks->size()),
            std::move(*visited_minors),
            std::move(visited_minor_labels),
            sampling_flags.with_replacement);
        sampled_edge_properties.clear();
        if (n_edge_props > 0) {
          std::tie(srcs, dsts, sampled_edge_properties) =
            gather_sampled_properties(handle,
                                      graph_view,
                                      std::move(srcs),
                                      std::move(dsts),
                                      std::move(unvis_multi_index),
                                      edge_prop_span);
        }
      } else {
        cugraph::arithmetic_device_uvector_t hop_multi_index{std::monostate{}};
        std::tie(srcs, dsts, hop_multi_index, labels) = sample_edges(
          handle,
          rng_state,
          graph_view,
          n_edge_props,
          edge_type_view
            ? std::make_optional<edge_arithmetic_property_view_t<edge_t>>(*edge_type_view)
            : std::nullopt,
          edge_bias_view
            ? std::make_optional<edge_arithmetic_property_view_t<edge_t>>(*edge_bias_view)
            : std::nullopt,
          hop == 0
            ? starting_vertices
            : raft::device_span<vertex_t const>(frontier_vertices.data(), frontier_vertices.size()),
          hop == 0 ? starting_vertex_labels
          : starting_vertex_labels
            ? std::make_optional(raft::device_span<label_t const>(frontier_vertex_labels->data(),
                                                                  frontier_vertex_labels->size()))
            : std::nullopt,
          raft::host_span<size_t const>(level_Ks->data(), level_Ks->size()),
          sampling_flags.with_replacement);
        sampled_edge_properties.clear();
        if (n_edge_props > 0) {
          std::tie(srcs, dsts, sampled_edge_properties) =
            gather_sampled_properties(handle,
                                      graph_view,
                                      std::move(srcs),
                                      std::move(dsts),
                                      std::move(hop_multi_index),
                                      edge_prop_span);
        }
      }

      // Publish this edge list's device spans as next-hop frontier inputs, then store the edge
      // list. Moving an rmm::device_uvector preserves its device pointer, so the spans stay valid
      // after the move; produced_edge_lists outlives prepare_next_frontier (the span consumer).
      next_frontier_vertex_spans.push_back(
        raft::device_span<vertex_t const>{dsts.data(), dsts.size()});
      if (next_frontier_vertex_label_spans) {
        next_frontier_vertex_label_spans->push_back(
          raft::device_span<label_t const>{labels->data(), labels->size()});
      }
      produced_edge_lists.emplace_back(std::move(srcs),
                                       std::move(dsts),
                                       std::move(sampled_edge_properties),
                                       std::move(labels),
                                       static_cast<int32_t>(hop));
    }

    if (gather_flags) {
      auto const n_gather_flags =
        static_cast<size_t>(num_edge_types ? *num_edge_types : edge_type_t{1});
      rmm::device_uvector<bool> d_gather_flags(n_gather_flags, handle.get_stream());
      raft::update_device(
        d_gather_flags.data(), gather_flags.get(), n_gather_flags, handle.get_stream());
      auto gather_flags_span = std::make_optional<raft::device_span<bool const>>(
        d_gather_flags.data(), d_gather_flags.size());

      rmm::device_uvector<vertex_t> srcs(0, handle.get_stream());
      rmm::device_uvector<vertex_t> dsts(0, handle.get_stream());
      std::vector<cugraph::arithmetic_device_uvector_t> sampled_edge_properties{};
      std::optional<rmm::device_uvector<label_t>> labels{std::nullopt};

      if (visited_minors) {
        cugraph::arithmetic_device_uvector_t unvis_multi_index{std::monostate{}};
        std::tie(srcs, dsts, unvis_multi_index, labels, visited_minors, visited_minor_labels) =
          gather_one_hop_edgelist_to_unvisited_neighbors(
            handle,
            graph_view,
            n_edge_props,
            edge_type_filter_view,
            hop == 0 ? starting_vertices
                     : raft::device_span<vertex_t const>(frontier_vertices.data(),
                                                         frontier_vertices.size()),
            hop == 0 ? starting_vertex_labels
            : starting_vertex_labels
              ? std::make_optional(raft::device_span<label_t const>(frontier_vertex_labels->data(),
                                                                    frontier_vertex_labels->size()))
              : std::nullopt,
            gather_flags_span,
            std::move(*visited_minors),
            std::move(visited_minor_labels),
            do_expensive_check);
        sampled_edge_properties.clear();
        if (n_edge_props > 0) {
          std::tie(srcs, dsts, sampled_edge_properties) =
            gather_sampled_properties(handle,
                                      graph_view,
                                      std::move(srcs),
                                      std::move(dsts),
                                      std::move(unvis_multi_index),
                                      edge_prop_span);
        }
      } else {
        cugraph::arithmetic_device_uvector_t hop_multi_index{std::monostate{}};
        std::tie(srcs, dsts, hop_multi_index, labels) = gather_one_hop_edgelist(
          handle,
          graph_view,
          n_edge_props,
          edge_type_filter_view,
          hop == 0
            ? starting_vertices
            : raft::device_span<vertex_t const>(frontier_vertices.data(), frontier_vertices.size()),
          hop == 0 ? starting_vertex_labels
          : starting_vertex_labels
            ? std::make_optional(raft::device_span<label_t const>(frontier_vertex_labels->data(),
                                                                  frontier_vertex_labels->size()))
            : std::nullopt,
          gather_flags_span,
          do_expensive_check);
        sampled_edge_properties.clear();
        if (n_edge_props > 0) {
          std::tie(srcs, dsts, sampled_edge_properties) =
            gather_sampled_properties(handle,
                                      graph_view,
                                      std::move(srcs),
                                      std::move(dsts),
                                      std::move(hop_multi_index),
                                      edge_prop_span);
        }
      }

      // See the level_Ks branch above: publish next-hop frontier spans, then store the edge list.
      next_frontier_vertex_spans.push_back(
        raft::device_span<vertex_t const>{dsts.data(), dsts.size()});
      if (next_frontier_vertex_label_spans) {
        next_frontier_vertex_label_spans->push_back(
          raft::device_span<label_t const>{labels->data(), labels->size()});
      }
      produced_edge_lists.emplace_back(std::move(srcs),
                                       std::move(dsts),
                                       std::move(sampled_edge_properties),
                                       std::move(labels),
                                       static_cast<int32_t>(hop));
    }

    std::tie(
      frontier_vertices, frontier_vertex_labels, std::ignore, std::ignore, vertex_used_as_source) =
      prepare_next_frontier(
        handle,
        hop == 0
          ? starting_vertices
          : raft::device_span<vertex_t const>(frontier_vertices.data(), frontier_vertices.size()),
        hop == 0 ? starting_vertex_labels
        : starting_vertex_labels
          ? std::make_optional(raft::device_span<label_t const>(frontier_vertex_labels->data(),
                                                                frontier_vertex_labels->size()))
          : std::nullopt,
        std::optional<raft::device_span<time_stamp_t const>>{std::nullopt},
        std::optional<raft::device_span<time_stamp_t const>>{std::nullopt},
        raft::host_span<raft::device_span<vertex_t const>>{next_frontier_vertex_spans.data(),
                                                           next_frontier_vertex_spans.size()},
        next_frontier_vertex_label_spans
          ? std::make_optional(raft::host_span<raft::device_span<label_t const>>{
              next_frontier_vertex_label_spans->data(), next_frontier_vertex_label_spans->size()})
          : std::nullopt,
        next_frontier_vertex_time_spans
          ? std::make_optional(raft::host_span<raft::device_span<time_stamp_t const>>{
              next_frontier_vertex_time_spans->data(), next_frontier_vertex_time_spans->size()})
          : std::nullopt,
        std::optional<raft::host_span<raft::device_span<time_stamp_t const>>>{std::nullopt},
        std::move(vertex_used_as_source),
        graph_view.vertex_partition_range_lasts(),
        sampling_flags.prior_sources_behavior,
        sampling_flags.dedupe_sources,
        multi_gpu,
        do_expensive_check);
  }

  // Assemble the output by concatenating every produced edge list, in order.
  auto [result_srcs, result_dsts, result_properties, result_labels, result_hops] =
    concatenate_produced_edge_list_properties<vertex_t, label_t>(
      handle, std::move(produced_edge_lists), sampling_flags.return_hops);

  std::vector<cugraph::arithmetic_device_uvector_t> property_edges{};

  property_edges.push_back(std::move(result_srcs));
  property_edges.push_back(std::move(result_dsts));
  std::for_each(
    result_properties.begin(), result_properties.end(), [&property_edges](auto& property) {
      property_edges.push_back(std::move(property));
    });

  std::optional<rmm::device_uvector<size_t>> result_offsets{std::nullopt};

  auto output_labels = compute_output_labels<label_t, multi_gpu>(
    handle, starting_vertex_labels, label_to_output_comm_rank);

  std::tie(property_edges, result_labels, result_hops, result_offsets) =
    shuffle_and_organize_output(
      handle,
      std::move(property_edges),
      std::move(result_labels),
      std::move(result_hops),
      sampling_flags.return_hops ? std::make_optional<int32_t>(num_hops) : std::nullopt,
      output_labels ? std::make_optional(raft::device_span<label_t const>{output_labels->data(),
                                                                          output_labels->size()})
                    : std::nullopt,
      label_to_output_comm_rank);

  CUGRAPH_EXPECTS(
    std::holds_alternative<rmm::device_uvector<vertex_t>>(property_edges[0]),
    "neighbor_sample output: property_edges[0] expected rmm::device_uvector<vertex_t>, variant "
    "index %zu",
    property_edges[0].index());
  CUGRAPH_EXPECTS(
    std::holds_alternative<rmm::device_uvector<vertex_t>>(property_edges[1]),
    "neighbor_sample output: property_edges[1] expected rmm::device_uvector<vertex_t>, variant "
    "index %zu",
    property_edges[1].index());
  result_srcs = std::move(std::get<rmm::device_uvector<vertex_t>>(property_edges[0]));
  result_dsts = std::move(std::get<rmm::device_uvector<vertex_t>>(property_edges[1]));

  auto result_weights    = weight_prop_idx ? std::make_optional([&]() {
    auto const idx = 2 + *weight_prop_idx;
    CUGRAPH_EXPECTS(
      idx < property_edges.size(),
      "neighbor_sample output: weight index %zu out of range (property_edges.size()=%zu)",
      idx,
      property_edges.size());
    CUGRAPH_EXPECTS(
      std::holds_alternative<rmm::device_uvector<weight_t>>(property_edges[idx]),
      "neighbor_sample output: property_edges[%zu] expected rmm::device_uvector<weight_t>, "
         "variant index %zu",
      idx,
      property_edges[idx].index());
    return std::move(std::get<rmm::device_uvector<weight_t>>(property_edges[idx]));
  }())
                                           : std::nullopt;
  auto result_edge_ids   = edge_id_prop_idx ? std::make_optional([&]() {
    auto const idx = 2 + *edge_id_prop_idx;
    CUGRAPH_EXPECTS(
      idx < property_edges.size(),
      "neighbor_sample output: edge_id index %zu out of range (property_edges.size()=%zu)",
      idx,
      property_edges.size());
    CUGRAPH_EXPECTS(
      std::holds_alternative<rmm::device_uvector<edge_t>>(property_edges[idx]),
      "neighbor_sample output: property_edges[%zu] expected rmm::device_uvector<edge_t>, "
        "variant index %zu",
      idx,
      property_edges[idx].index());
    return std::move(std::get<rmm::device_uvector<edge_t>>(property_edges[idx]));
  }())
                                            : std::nullopt;
  auto result_edge_types = edge_type_prop_idx ? std::make_optional([&]() {
    auto const idx = 2 + *edge_type_prop_idx;
    CUGRAPH_EXPECTS(
      idx < property_edges.size(),
      "neighbor_sample output: edge_type index %zu out of range (property_edges.size()=%zu)",
      idx,
      property_edges.size());
    CUGRAPH_EXPECTS(
      std::holds_alternative<rmm::device_uvector<edge_type_t>>(property_edges[idx]),
      "neighbor_sample output: property_edges[%zu] expected rmm::device_uvector<edge_type_t>, "
      "variant index %zu",
      idx,
      property_edges[idx].index());
    return std::move(std::get<rmm::device_uvector<edge_type_t>>(property_edges[idx]));
  }())
                                              : std::nullopt;

  return std::make_tuple(std::move(result_srcs),
                         std::move(result_dsts),
                         std::move(result_weights),
                         std::move(result_edge_ids),
                         std::move(result_edge_types),
                         std::move(result_hops),
                         std::move(result_labels),
                         std::move(result_offsets));
}

}  // namespace detail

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
           std::optional<rmm::device_uvector<edge_type_t>>,
           std::optional<rmm::device_uvector<int32_t>>,
           std::optional<rmm::device_uvector<size_t>>>
homogeneous_uniform_neighbor_sample(
  raft::handle_t const& handle,
  raft::random::RngState& rng_state,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  std::optional<edge_property_view_t<edge_t, weight_t const*>> edge_weight_view,
  std::optional<edge_property_view_t<edge_t, edge_t const*>> edge_id_view,
  std::optional<edge_property_view_t<edge_t, edge_type_t const*>> edge_type_view,
  raft::device_span<vertex_t const> starting_vertices,
  std::optional<raft::device_span<int32_t const>> starting_vertex_labels,
  std::optional<raft::device_span<int32_t const>> label_to_output_comm_rank,
  raft::host_span<int32_t const> fan_out,
  sampling_flags_t sampling_flags,
  bool do_expensive_check)
{
  using time_stamp_t = int32_t;  // dummy; times unused

  rmm::device_uvector<vertex_t> majors(0, handle.get_stream());
  rmm::device_uvector<vertex_t> minors(0, handle.get_stream());
  std::optional<rmm::device_uvector<weight_t>> weights{std::nullopt};
  std::optional<rmm::device_uvector<edge_t>> edge_ids{std::nullopt};
  std::optional<rmm::device_uvector<edge_type_t>> edge_types{std::nullopt};
  std::optional<rmm::device_uvector<int32_t>> hops{std::nullopt};
  std::optional<rmm::device_uvector<size_t>> offsets{std::nullopt};

  // Specialized non-temporal APIs historically ignored sampling_flags.temporal_sampling_comparison;
  // keep that behavior now that the field gates temporal mode.
  sampling_flags.temporal_sampling_comparison = std::nullopt;
  std::tie(majors, minors, weights, edge_ids, edge_types, std::ignore, std::ignore, hops, offsets) =
    neighbor_sample<vertex_t,
                    edge_t,
                    weight_t,
                    edge_type_t,
                    time_stamp_t,
                    store_transposed,
                    multi_gpu>(handle,
                               rng_state,
                               graph_view,
                               edge_weight_view,
                               edge_id_view,
                               edge_type_view,
                               std::nullopt,  // edge_start_time_view
                               std::nullopt,  // edge_end_time_view
                               std::nullopt,  // edge_bias_view
                               starting_vertices,
                               std::nullopt,  // starting_vertex_start_times
                               std::nullopt,  // starting_vertex_end_times
                               starting_vertex_labels,
                               label_to_output_comm_rank,
                               fan_out,
                               std::nullopt,  // num_edge_types
                               sampling_flags,
                               do_expensive_check);

  return std::make_tuple(std::move(majors),
                         std::move(minors),
                         std::move(weights),
                         std::move(edge_ids),
                         std::move(edge_types),
                         std::move(hops),
                         std::move(offsets));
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
           std::optional<rmm::device_uvector<edge_type_t>>,
           std::optional<rmm::device_uvector<int32_t>>,
           std::optional<rmm::device_uvector<size_t>>>
heterogeneous_uniform_neighbor_sample(
  raft::handle_t const& handle,
  raft::random::RngState& rng_state,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  std::optional<edge_property_view_t<edge_t, weight_t const*>> edge_weight_view,
  std::optional<edge_property_view_t<edge_t, edge_t const*>> edge_id_view,
  edge_property_view_t<edge_t, edge_type_t const*> edge_type_view,
  raft::device_span<vertex_t const> starting_vertices,
  std::optional<raft::device_span<int32_t const>> starting_vertex_labels,
  std::optional<raft::device_span<int32_t const>> label_to_output_comm_rank,
  raft::host_span<int32_t const> fan_out,
  edge_type_t num_edge_types,
  sampling_flags_t sampling_flags,
  bool do_expensive_check)
{
  using time_stamp_t = int32_t;  // dummy; times unused

  rmm::device_uvector<vertex_t> majors(0, handle.get_stream());
  rmm::device_uvector<vertex_t> minors(0, handle.get_stream());
  std::optional<rmm::device_uvector<weight_t>> weights{std::nullopt};
  std::optional<rmm::device_uvector<edge_t>> edge_ids{std::nullopt};
  std::optional<rmm::device_uvector<edge_type_t>> edge_types{std::nullopt};
  std::optional<rmm::device_uvector<int32_t>> hops{std::nullopt};
  std::optional<rmm::device_uvector<size_t>> offsets{std::nullopt};

  // Specialized non-temporal APIs historically ignored sampling_flags.temporal_sampling_comparison;
  // keep that behavior now that the field gates temporal mode.
  sampling_flags.temporal_sampling_comparison = std::nullopt;
  std::tie(majors, minors, weights, edge_ids, edge_types, std::ignore, std::ignore, hops, offsets) =
    neighbor_sample<vertex_t,
                    edge_t,
                    weight_t,
                    edge_type_t,
                    time_stamp_t,
                    store_transposed,
                    multi_gpu>(handle,
                               rng_state,
                               graph_view,
                               edge_weight_view,
                               edge_id_view,
                               std::make_optional(edge_type_view),
                               std::nullopt,  // edge_start_time_view
                               std::nullopt,  // edge_end_time_view
                               std::nullopt,  // edge_bias_view
                               starting_vertices,
                               std::nullopt,  // starting_vertex_start_times
                               std::nullopt,  // starting_vertex_end_times
                               starting_vertex_labels,
                               label_to_output_comm_rank,
                               fan_out,
                               std::make_optional(num_edge_types),
                               sampling_flags,
                               do_expensive_check);

  return std::make_tuple(std::move(majors),
                         std::move(minors),
                         std::move(weights),
                         std::move(edge_ids),
                         std::move(edge_types),
                         std::move(hops),
                         std::move(offsets));
}

template <typename vertex_t,
          typename edge_t,
          typename weight_t,
          typename edge_type_t,
          typename bias_t,
          bool store_transposed,
          bool multi_gpu>
std::tuple<rmm::device_uvector<vertex_t>,
           rmm::device_uvector<vertex_t>,
           std::optional<rmm::device_uvector<weight_t>>,
           std::optional<rmm::device_uvector<edge_t>>,
           std::optional<rmm::device_uvector<edge_type_t>>,
           std::optional<rmm::device_uvector<int32_t>>,
           std::optional<rmm::device_uvector<size_t>>>
homogeneous_biased_neighbor_sample(
  raft::handle_t const& handle,
  raft::random::RngState& rng_state,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  std::optional<edge_property_view_t<edge_t, weight_t const*>> edge_weight_view,
  std::optional<edge_property_view_t<edge_t, edge_t const*>> edge_id_view,
  std::optional<edge_property_view_t<edge_t, edge_type_t const*>> edge_type_view,
  edge_property_view_t<edge_t, bias_t const*> edge_bias_view,
  raft::device_span<vertex_t const> starting_vertices,
  std::optional<raft::device_span<int32_t const>> starting_vertex_labels,
  std::optional<raft::device_span<int32_t const>> label_to_output_comm_rank,
  raft::host_span<int32_t const> fan_out,
  sampling_flags_t sampling_flags,
  bool do_expensive_check)
{
  static_assert(std::is_same_v<bias_t, weight_t>);
  using time_stamp_t = int32_t;  // dummy; times unused

  rmm::device_uvector<vertex_t> majors(0, handle.get_stream());
  rmm::device_uvector<vertex_t> minors(0, handle.get_stream());
  std::optional<rmm::device_uvector<weight_t>> weights{std::nullopt};
  std::optional<rmm::device_uvector<edge_t>> edge_ids{std::nullopt};
  std::optional<rmm::device_uvector<edge_type_t>> edge_types{std::nullopt};
  std::optional<rmm::device_uvector<int32_t>> hops{std::nullopt};
  std::optional<rmm::device_uvector<size_t>> offsets{std::nullopt};

  // Specialized non-temporal APIs historically ignored sampling_flags.temporal_sampling_comparison;
  // keep that behavior now that the field gates temporal mode.
  sampling_flags.temporal_sampling_comparison = std::nullopt;
  std::tie(majors, minors, weights, edge_ids, edge_types, std::ignore, std::ignore, hops, offsets) =
    neighbor_sample<vertex_t,
                    edge_t,
                    weight_t,
                    edge_type_t,
                    time_stamp_t,
                    store_transposed,
                    multi_gpu>(handle,
                               rng_state,
                               graph_view,
                               edge_weight_view,
                               edge_id_view,
                               edge_type_view,
                               std::nullopt,  // edge_start_time_view
                               std::nullopt,  // edge_end_time_view
                               std::make_optional(edge_bias_view),
                               starting_vertices,
                               std::nullopt,  // starting_vertex_start_times
                               std::nullopt,  // starting_vertex_end_times
                               starting_vertex_labels,
                               label_to_output_comm_rank,
                               fan_out,
                               std::nullopt,  // num_edge_types
                               sampling_flags,
                               do_expensive_check);

  return std::make_tuple(std::move(majors),
                         std::move(minors),
                         std::move(weights),
                         std::move(edge_ids),
                         std::move(edge_types),
                         std::move(hops),
                         std::move(offsets));
}

template <typename vertex_t,
          typename edge_t,
          typename weight_t,
          typename edge_type_t,
          typename bias_t,
          bool store_transposed,
          bool multi_gpu>
std::tuple<rmm::device_uvector<vertex_t>,
           rmm::device_uvector<vertex_t>,
           std::optional<rmm::device_uvector<weight_t>>,
           std::optional<rmm::device_uvector<edge_t>>,
           std::optional<rmm::device_uvector<edge_type_t>>,
           std::optional<rmm::device_uvector<int32_t>>,
           std::optional<rmm::device_uvector<size_t>>>
heterogeneous_biased_neighbor_sample(
  raft::handle_t const& handle,
  raft::random::RngState& rng_state,
  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph_view,
  std::optional<edge_property_view_t<edge_t, weight_t const*>> edge_weight_view,
  std::optional<edge_property_view_t<edge_t, edge_t const*>> edge_id_view,
  edge_property_view_t<edge_t, edge_type_t const*> edge_type_view,
  edge_property_view_t<edge_t, bias_t const*> edge_bias_view,
  raft::device_span<vertex_t const> starting_vertices,
  std::optional<raft::device_span<int32_t const>> starting_vertex_labels,
  std::optional<raft::device_span<int32_t const>> label_to_output_comm_rank,
  raft::host_span<int32_t const> fan_out,
  edge_type_t num_edge_types,
  sampling_flags_t sampling_flags,
  bool do_expensive_check)
{
  static_assert(std::is_same_v<bias_t, weight_t>);
  using time_stamp_t = int32_t;  // dummy; times unused

  rmm::device_uvector<vertex_t> majors(0, handle.get_stream());
  rmm::device_uvector<vertex_t> minors(0, handle.get_stream());
  std::optional<rmm::device_uvector<weight_t>> weights{std::nullopt};
  std::optional<rmm::device_uvector<edge_t>> edge_ids{std::nullopt};
  std::optional<rmm::device_uvector<edge_type_t>> edge_types{std::nullopt};
  std::optional<rmm::device_uvector<int32_t>> hops{std::nullopt};
  std::optional<rmm::device_uvector<size_t>> offsets{std::nullopt};

  // Specialized non-temporal APIs historically ignored sampling_flags.temporal_sampling_comparison;
  // keep that behavior now that the field gates temporal mode.
  sampling_flags.temporal_sampling_comparison = std::nullopt;
  std::tie(majors, minors, weights, edge_ids, edge_types, std::ignore, std::ignore, hops, offsets) =
    neighbor_sample<vertex_t,
                    edge_t,
                    weight_t,
                    edge_type_t,
                    time_stamp_t,
                    store_transposed,
                    multi_gpu>(handle,
                               rng_state,
                               graph_view,
                               edge_weight_view,
                               edge_id_view,
                               std::make_optional(edge_type_view),
                               std::nullopt,  // edge_start_time_view
                               std::nullopt,  // edge_end_time_view
                               std::make_optional(edge_bias_view),
                               starting_vertices,
                               std::nullopt,  // starting_vertex_start_times
                               std::nullopt,  // starting_vertex_end_times
                               starting_vertex_labels,
                               label_to_output_comm_rank,
                               fan_out,
                               std::make_optional(num_edge_types),
                               sampling_flags,
                               do_expensive_check);

  return std::make_tuple(std::move(majors),
                         std::move(minors),
                         std::move(weights),
                         std::move(edge_ids),
                         std::move(edge_types),
                         std::move(hops),
                         std::move(offsets));
}

}  // namespace cugraph
