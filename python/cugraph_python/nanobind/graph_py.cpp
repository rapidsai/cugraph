/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "common.hpp"

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace cugraph_python::bindings {

void init_graph(nb::module_& m)
{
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
}

}  // namespace cugraph_python::bindings
