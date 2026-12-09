/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "common.hpp"

namespace cugraph_python::bindings {

void init_sampling(nb::module_& m)
{
  nb::enum_<prior_sources_behavior_id_t>(m, "PriorSourcesBehavior")
    .value("DEFAULT", prior_sources_behavior_id_t::defaults)
    .value("CARRY_OVER", prior_sources_behavior_id_t::carry_over)
    .value("EXCLUDE", prior_sources_behavior_id_t::exclude);

  nb::enum_<temporal_comparison_id_t>(m, "TemporalSamplingComparison")
    .value("NONE", temporal_comparison_id_t::none)
    .value("STRICTLY_INCREASING", temporal_comparison_id_t::strictly_increasing)
    .value("MONOTONICALLY_INCREASING", temporal_comparison_id_t::monotonically_increasing)
    .value("STRICTLY_DECREASING", temporal_comparison_id_t::strictly_decreasing)
    .value("MONOTONICALLY_DECREASING", temporal_comparison_id_t::monotonically_decreasing);

  nb::enum_<neighbor_selection_id_t>(m, "NeighborSelection")
    .value("RANDOM", neighbor_selection_id_t::random)
    .value("LAST", neighbor_selection_id_t::last);

  nb::class_<sampling_options_t>(m, "SamplingOptions")
    .def(nb::init<>())
    .def_rw("prior_sources_behavior", &sampling_options_t::prior_sources_behavior)
    .def_rw("return_hops", &sampling_options_t::return_hops)
    .def_rw("dedupe_sources", &sampling_options_t::dedupe_sources)
    .def_rw("with_replacement", &sampling_options_t::with_replacement)
    .def_rw("temporal_sampling_comparison", &sampling_options_t::temporal_sampling_comparison)
    .def_rw("disjoint_sampling", &sampling_options_t::disjoint_sampling)
    .def_rw("neighbor_selection", &sampling_options_t::neighbor_selection)
    .def_rw("fixed_window", &sampling_options_t::fixed_window);

  m.def("neighbor_sample",
        &neighbor_sample,
        "graph"_a,
        "rng_state"_a,
        "edge_weights"_a,
        "edge_ids"_a,
        "edge_types"_a,
        "edge_start_times"_a,
        "edge_end_times"_a,
        "edge_biases"_a,
        "starting_vertices"_a,
        "starting_vertex_start_times"_a,
        "starting_vertex_end_times"_a,
        "starting_vertex_labels"_a,
        "label_to_output_comm_rank"_a,
        "fan_out"_a,
        "num_edge_types"_a,
        "edge_properties"_a,
        "sampling_options"_a,
        "do_expensive_check"_a,
        nb::call_guard<nb::gil_scoped_release>());
}

}  // namespace cugraph_python::bindings
