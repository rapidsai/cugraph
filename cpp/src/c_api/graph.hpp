/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "c_api/array.hpp"
#include "c_api/error.hpp"
#include "cugraph_c/types.h"

#include <cugraph_c/graph.h>

#include <cugraph/graph.hpp>
#include <cugraph/graph_functions.hpp>

#include <memory>

namespace cugraph {
namespace c_api {

template <typename T>
struct data_type_id {
  static const cugraph_data_type_id_t id{NTYPES};
};

template <>
struct data_type_id<int8_t> {
  static const cugraph_data_type_id_t id{INT8};
};

template <>
struct data_type_id<int16_t> {
  static const cugraph_data_type_id_t id{INT16};
};

template <>
struct data_type_id<int32_t> {
  static const cugraph_data_type_id_t id{INT32};
};

template <>
struct data_type_id<int64_t> {
  static const cugraph_data_type_id_t id{INT64};
};

template <>
struct data_type_id<float> {
  static const cugraph_data_type_id_t id{FLOAT32};
};

template <>
struct data_type_id<double> {
  static const cugraph_data_type_id_t id{FLOAT64};
};

template <>
struct data_type_id<size_t> {
  static const cugraph_data_type_id_t id{SIZE_T};
};

struct cugraph_graph_t {
  cugraph_data_type_id_t vertex_type_;
  cugraph_data_type_id_t edge_type_;
  cugraph_data_type_id_t weight_type_;
  cugraph_data_type_id_t edge_type_id_type_;
  cugraph_data_type_id_t edge_time_type_;
  bool store_transposed_;
  bool multi_gpu_;

  void* graph_;             // graph_t<...>*
  void* number_map_;        // rmm::device_uvector<vertex_t>*
  void* edge_weights_;      // edge_property_t<edge_t, weight_t>*
  void* edge_ids_;          // edge_property_t<edge_t, edge_t>*
  void* edge_types_;        // edge_property_t<edge_t, edge_type_t>*
  void* edge_start_times_;  // edge_property_t<edge_t, time_stamp_t>*
  void* edge_end_times_;    // edge_property_t<edge_t, time_stamp_t>*
};

template <typename vertex_t,
          typename edge_t,
          typename weight_t,
          bool store_transposed,
          bool multi_gpu>
cugraph_error_code_t transpose_storage(raft::handle_t const& handle,
                                       cugraph_graph_t* graph,
                                       cugraph_error_t* error)
{
  if (store_transposed == graph->store_transposed_) {
    if ((graph->edge_ids_ != nullptr) || (graph->edge_types_ != nullptr)) {
      error->error_message_ =
        "transpose failed, transposing a graph with edge ID, type pairs unimplemented.";
      return CUGRAPH_NOT_IMPLEMENTED;
    }

    auto p_graph =
      reinterpret_cast<cugraph::graph_t<vertex_t, edge_t, store_transposed, multi_gpu>*>(
        graph->graph_);

    auto number_map = reinterpret_cast<rmm::device_uvector<vertex_t>*>(graph->number_map_);

    auto optional_edge_weights = std::optional<edge_property_t<edge_t, weight_t>>(std::nullopt);

    if (graph->edge_weights_ != nullptr) {
      auto edge_weights =
        reinterpret_cast<edge_property_t<edge_t, weight_t>*>(graph->edge_weights_);
      optional_edge_weights = std::make_optional(std::move(*edge_weights));
      delete edge_weights;
    }

    auto graph_transposed =
      new cugraph::graph_t<vertex_t, edge_t, !store_transposed, multi_gpu>(handle);

    std::optional<cugraph::vertex_property_t<vertex_t, vertex_t>> new_number_map{std::nullopt};

    auto new_optional_edge_weights = std::optional<edge_property_t<edge_t, weight_t>>(std::nullopt);

    std::tie(*graph_transposed, new_optional_edge_weights, new_number_map) =
      cugraph::transpose_graph_storage(
        handle,
        std::move(*p_graph),
        std::move(optional_edge_weights),
        std::make_optional(cugraph::vertex_property_t<vertex_t, vertex_t>(
          std::move(*number_map), p_graph->view().local_vertex_partition_range_size())),
        true);

    *number_map = new_number_map->release_buffer();

    delete p_graph;

    if (new_optional_edge_weights) {
      auto new_edge_weights = new cugraph::edge_property_t<edge_t, weight_t>(handle);

      *new_edge_weights    = std::move(new_optional_edge_weights.value());
      graph->edge_weights_ = new_edge_weights;
    }

    graph->graph_            = graph_transposed;
    graph->store_transposed_ = !store_transposed;

    return CUGRAPH_SUCCESS;
  } else {
    error->error_message_ = "transpose failed, value of transpose does not match graph";
    return CUGRAPH_INVALID_INPUT;
  }
}

}  // namespace c_api
}  // namespace cugraph
