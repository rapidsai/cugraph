/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/*
 * nanobind bindings for the cugraph_python prototype.
 *
 * Device arrays leave C++ as DLPack capsules. Each capsule owns its device buffer through a
 * holder, so the data outlives both the array and the Graph.
 */
#include "cugraph_python.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include <cuda_runtime_api.h>
#include <dlpack/dlpack.h>

#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <variant>

namespace nb = nanobind;
using namespace nb::literals;
using namespace cugraph_python;

namespace {

template <typename vertex_t>
struct dlpack_holder_t {
  std::shared_ptr<rmm::device_uvector<vertex_t>> buffer;
  std::int64_t shape[1];
  DLManagedTensor managed;
};

template <typename vertex_t>
void dlpack_deleter(DLManagedTensor* self)
{
  delete static_cast<dlpack_holder_t<vertex_t>*>(self->manager_ctx);
}

// If a consumer took ownership it renames the capsule, so the name check prevents a double free.
void dlpack_capsule_destructor(PyObject* capsule)
{
  if (PyCapsule_IsValid(capsule, "dltensor")) {
    auto* managed = static_cast<DLManagedTensor*>(PyCapsule_GetPointer(capsule, "dltensor"));
    managed->deleter(managed);
  }
}

template <typename value_t>
nb::object export_dlpack(std::shared_ptr<rmm::device_uvector<value_t>> buffer)
{
  int device = 0;
  cudaGetDevice(&device);

  auto* holder     = new dlpack_holder_t<value_t>();
  holder->buffer   = std::move(buffer);
  holder->shape[0] = static_cast<std::int64_t>(holder->buffer->size());

  constexpr auto code =
    static_cast<std::uint8_t>(std::is_floating_point_v<value_t> ? kDLFloat : kDLInt);
  constexpr auto bits = static_cast<std::uint8_t>(sizeof(value_t) * 8);

  auto& tensor                 = holder->managed;
  tensor.dl_tensor.data        = holder->buffer->data();
  tensor.dl_tensor.device      = DLDevice{kDLCUDA, device};
  tensor.dl_tensor.ndim        = 1;
  tensor.dl_tensor.dtype       = DLDataType{code, bits, 1};
  tensor.dl_tensor.shape       = holder->shape;
  tensor.dl_tensor.strides     = nullptr;  // contiguous
  tensor.dl_tensor.byte_offset = 0;
  tensor.manager_ctx           = holder;
  tensor.deleter               = dlpack_deleter<value_t>;

  PyObject* capsule = PyCapsule_New(&tensor, "dltensor", dlpack_capsule_destructor);
  if (capsule == nullptr) {
    delete holder;
    throw nb::python_error();
  }
  return nb::steal(capsule);
}

}  // namespace

NB_MODULE(_native, m)
{
  m.doc() = "cugraph_python prototype: nanobind bindings for owning COO, Graph, BFS, and PageRank";

  nb::class_<context_t>(m, "Context", "Execution context. Owns the raft handle and CUDA stream.")
    .def(nb::init<>(), "Create an execution context.");

  nb::class_<rng_state_t>(m, "RngState", "Host RNG state. Sampling and Leiden update it in place.")
    .def(nb::init<std::uint64_t>(), "seed"_a)
    .def_prop_ro("seed", &rng_state_t::seed)
    .def_prop_ro("base_subsequence", &rng_state_t::base_subsequence);

  nb::class_<owned_coo_t>(m, "OwnedCOO")
    .def_prop_ro("consumed", &owned_coo_t::consumed)
    .def("number_of_edges", &owned_coo_t::number_of_edges);

  nb::class_<graph_t>(m, "Graph")
    .def("number_of_vertices", &graph_t::number_of_vertices)
    .def("number_of_edges", &graph_t::number_of_edges);

  m.def("compiled_graph_types",
        &graph_t::compiled_types,
        "Compiled graph specializations as (vertex_bits, edge_bits, store_transposed, "
        "multi_gpu).");

  nb::class_<edge_property_t>(m, "EdgeProperty", "One edge property from an EdgeProperties vector.");

  nb::class_<edge_properties_t>(
    m, "EdgeProperties", "Edge properties in the order supplied to graph creation.")
    .def("__len__", &edge_properties_t::size)
    .def("__getitem__", &edge_properties_t::at);

  nb::class_<prepared_vertices_t>(m, "PreparedVertices")
    .def("number_of_vertices", &prepared_vertices_t::number_of_vertices);

  nb::class_<device_array_t>(
    m, "DeviceArray", "DLPack-capable view of a device array. Each export owns its buffer.")
    .def(
      "__dlpack__",
      [](device_array_t const& array, nb::handle stream) {
        (void)stream;
        return std::visit([](auto const& buffer) { return export_dlpack(buffer); }, array.buffer);
      },
      "stream"_a = nb::none())
    .def("__dlpack_device__", [](device_array_t const&) { return nb::make_tuple(2, 0); });

  m.def("make_cycle_coo",
        &make_cycle_coo,
        "context"_a,
        "size"_a,
        nb::call_guard<nb::gil_scoped_release>());

  m.def(
    "copy_from_arrays",
    [](std::shared_ptr<context_t> context,
       nb::ndarray<nb::ndim<1>, nb::device::cuda, nb::c_contig> sources,
       nb::ndarray<nb::ndim<1>, nb::device::cuda, nb::c_contig> destinations,
       nb::object edge_properties) {
      if (sources.shape(0) != destinations.shape(0)) {
        throw std::invalid_argument("copy_from_arrays: sources and destinations differ in length");
      }
      if (sources.dtype() != destinations.dtype()) {
        throw std::invalid_argument("copy_from_arrays: sources and destinations differ in dtype");
      }
      auto arithmetic_type_of = [](nb::dlpack::dtype const& dtype) {
        if (dtype == nb::dtype<std::int32_t>()) { return arithmetic_type_id_t::int32; }
        if (dtype == nb::dtype<std::int64_t>()) { return arithmetic_type_id_t::int64; }
        if (dtype == nb::dtype<float>()) { return arithmetic_type_id_t::float32; }
        if (dtype == nb::dtype<double>()) { return arithmetic_type_id_t::float64; }
        throw std::invalid_argument(
          "copy_from_arrays: arrays must be int32, int64, float32, or float64");
      };
      auto source_input =
        device_property_input_t{sources.data(), arithmetic_type_of(sources.dtype())};
      auto destination_input =
        device_property_input_t{destinations.data(), arithmetic_type_of(destinations.dtype())};

      std::vector<device_property_input_t> properties;
      if (!edge_properties.is_none()) {
        if (!nb::isinstance<nb::list>(edge_properties) &&
            !nb::isinstance<nb::tuple>(edge_properties)) {
          throw std::invalid_argument("copy_from_arrays: edge_properties must be a list of arrays");
        }
        auto num_edges = static_cast<std::size_t>(sources.shape(0));
        auto count     = nb::len(edge_properties);
        properties.reserve(count);
        for (std::size_t index = 0; index < count; ++index) {
          auto array = nb::cast<nb::ndarray<nb::ndim<1>, nb::device::cuda, nb::c_contig>>(
            edge_properties[index]);
          if (static_cast<std::size_t>(array.shape(0)) != num_edges) {
            throw std::invalid_argument(
              "copy_from_arrays: an edge property and the endpoints differ in length");
          }
          properties.push_back(
            device_property_input_t{array.data(), arithmetic_type_of(array.dtype())});
        }
      }
      auto num_edges = static_cast<std::size_t>(sources.shape(0));
      nb::gil_scoped_release release;
      return copy_from_arrays(
        std::move(context), source_input, destination_input, num_edges, properties);
    },
    "context"_a,
    "sources"_a,
    "destinations"_a,
    "edge_properties"_a = nb::none());

  m.def("create_graph",
        &create_graph,
        "coo"_a,
        "store_transposed"_a   = false,
        "multi_gpu"_a          = false,
        "is_symmetric"_a       = false,
        "is_multigraph"_a      = false,
        "do_expensive_check"_a = false,
        nb::call_guard<nb::gil_scoped_release>());

  m.def("prepare_vertices",
        &prepare_vertices,
        "graph"_a,
        "external_ids"_a,
        "do_expensive_check"_a = false,
        nb::call_guard<nb::gil_scoped_release>());

  m.def("bfs",
         &bfs,
         "graph"_a,
         "starts"_a,
         "compute_predecessors"_a = false,
         "do_expensive_check"_a   = false,
         nb::call_guard<nb::gil_scoped_release>());

  m.def("pagerank",
        &pagerank,
        "graph"_a,
        "weights"_a = nb::none(),
        "alpha"_a,
        "epsilon"_a,
        "max_iterations"_a,
        "do_expensive_check"_a = false,
        nb::call_guard<nb::gil_scoped_release>());

  m.def("leiden",
        &leiden,
        "graph"_a,
        "rng_state"_a,
        "weights"_a = nb::none(),
        "max_level"_a,
        "resolution"_a,
        "theta"_a,
        "do_expensive_check"_a = false,
        nb::call_guard<nb::gil_scoped_release>());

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
