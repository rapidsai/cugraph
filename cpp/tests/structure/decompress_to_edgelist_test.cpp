/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "utilities/base_fixture.hpp"
#include "utilities/conversion_utilities.hpp"
#include "utilities/test_graphs.hpp"
#include "utilities/thrust_wrapper.hpp"

#include <cugraph/graph.hpp>
#include <cugraph/graph_functions.hpp>
#include <cugraph/graph_view.hpp>
#include <cugraph/utilities/high_res_timer.hpp>

#include <raft/core/handle.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>

#include <gtest/gtest.h>

#include <optional>
#include <tuple>
#include <vector>

struct DecompressToEdgelist_Usecase {
  bool test_weighted{false};
  bool renumber{true};
  bool check_correctness{true};
};

template <typename input_usecase_t>
class Tests_DecompressToEdgelist
  : public ::testing::TestWithParam<std::tuple<DecompressToEdgelist_Usecase, input_usecase_t>> {
 public:
  Tests_DecompressToEdgelist() {}

  static void SetUpTestCase() {}
  static void TearDownTestCase() {}

  virtual void SetUp() {}
  virtual void TearDown() {}

  template <typename vertex_t,
            typename edge_t,
            typename weight_t,
            bool store_transposed,
            bool dynamic>
  void run_current_test(DecompressToEdgelist_Usecase const& decompress_usecase,
                        input_usecase_t const& input_usecase)
  {
    raft::handle_t handle{};
    HighResTimer hr_timer{};

    auto [src_chunks, dst_chunks, weight_chunks, vertices, is_symmetric] =
      input_usecase.template construct_edgelist<vertex_t, weight_t>(
        handle, decompress_usecase.test_weighted, store_transposed, false);

    rmm::device_uvector<vertex_t> srcs(0, handle.get_stream());
    rmm::device_uvector<vertex_t> dsts(0, handle.get_stream());
    std::optional<rmm::device_uvector<weight_t>> weights{std::nullopt};
    std::tie(srcs, dsts, weights, std::ignore, std::ignore, std::ignore, std::ignore) =
      cugraph::test::detail::concatenate_edge_chunks<vertex_t, edge_t, weight_t, int32_t, int32_t>(
        handle,
        std::move(src_chunks),
        std::move(dst_chunks),
        std::move(weight_chunks),
        std::nullopt,
        std::nullopt,
        std::nullopt,
        std::nullopt);

    if (cugraph::test::g_perf) {
      RAFT_CUDA_TRY(cudaDeviceSynchronize());  // for consistent performance measurement
      hr_timer.start("Construct graph");
    }

    std::vector<cugraph::arithmetic_device_uvector_t> edgelist_edge_properties{};
    if (weights) {
      edgelist_edge_properties.push_back(
        rmm::device_uvector<weight_t>(*weights, handle.get_stream()));
    }

    auto [graph, edge_properties, d_renumber_map_labels] =
      cugraph::create_graph<vertex_t, edge_t, store_transposed, false, dynamic>(
        handle,
        std::move(vertices),
        rmm::device_uvector<vertex_t>(srcs, handle.get_stream()),
        rmm::device_uvector<vertex_t>(dsts, handle.get_stream()),
        std::move(edgelist_edge_properties),
        cugraph::graph_properties_t{is_symmetric, true},
        decompress_usecase.renumber);

    auto edge_weights =
      edge_properties.size() > 0
        ? std::make_optional(std::move(
            std::get<cugraph::edge_property_t<edge_t, weight_t, dynamic>>(edge_properties[0])))
        : std::nullopt;

    if (cugraph::test::g_perf) {
      RAFT_CUDA_TRY(cudaDeviceSynchronize());  // for consistent performance measurement
      hr_timer.stop();
      hr_timer.display_and_clear(std::cout);
    }

    auto graph_view = graph.view();

    if (cugraph::test::g_perf) {
      RAFT_CUDA_TRY(cudaDeviceSynchronize());  // for consistent performance measurement
      hr_timer.start("Decompress to edgelist");
    }

    auto [d_edgelist_srcs, d_edgelist_dsts, edgelist_edge_property_values] =
      cugraph::decompress_to_edgelist(
        handle,
        graph_view,
        edge_weights
          ? std::vector<cugraph::edge_arithmetic_property_view_t<edge_t, dynamic>>{edge_weights
                                                                                     ->view()}
          : std::vector<cugraph::edge_arithmetic_property_view_t<edge_t, dynamic>>{},
        d_renumber_map_labels ? std::make_optional(d_renumber_map_labels->view()) : std::nullopt);

    if (cugraph::test::g_perf) {
      RAFT_CUDA_TRY(cudaDeviceSynchronize());  // for consistent performance measurement
      hr_timer.stop();
      hr_timer.display_and_clear(std::cout);
    }

    if (decompress_usecase.check_correctness) {
      if constexpr (dynamic) {
        if (graph_view.compute_number_of_edges(handle) > 0) {
          // a default-constructed edge property view (not a view of any edge property) has no slab
          // table, so it cannot address the graph's edges
          EXPECT_THROW(
            cugraph::decompress_to_edgelist(
              handle,
              graph_view,
              std::vector<cugraph::edge_arithmetic_property_view_t<edge_t, true>>{
                cugraph::edge_property_view_t<edge_t, weight_t const*, weight_t, true>{}},
              std::optional<cugraph::vertex_property_view_t<vertex_t, vertex_t const*>>{
                std::nullopt},
              std::nullopt,
              true),
            cugraph::logic_error);

          // the view of an edge property without slabs has a slab table but no slab for the graph's
          // bins
          cugraph::edge_property_t<edge_t, weight_t, true> slabless_property(
            handle,
            cugraph::dynamic::block_storage_t<weight_t>(
              cugraph::detail::dynamic_graph_max_elements_per_edge_data_slab, handle.get_stream()));
          EXPECT_THROW(cugraph::decompress_to_edgelist(
                         handle,
                         graph_view,
                         std::vector<cugraph::edge_arithmetic_property_view_t<edge_t, true>>{
                           slabless_property.view()},
                         std::optional<cugraph::vertex_property_view_t<vertex_t, vertex_t const*>>{
                           std::nullopt},
                         std::nullopt,
                         true),
                       cugraph::logic_error);
        }
      }

      ASSERT_EQ(d_edgelist_srcs.size(),
                static_cast<size_t>(graph_view.compute_number_of_edges(handle)))
        << "The number of decompressed edges does not match with the number of graph edges.";
      ASSERT_EQ(d_edgelist_dsts.size(), d_edgelist_srcs.size());
      ASSERT_EQ(edgelist_edge_property_values.size(), edge_weights ? size_t{1} : size_t{0});
      ASSERT_EQ(d_edgelist_srcs.size(), srcs.size())
        << "The number of decompressed edges does not match with the input edge list size.";

      rmm::device_uvector<vertex_t> d_sorted_srcs(0, handle.get_stream());
      rmm::device_uvector<vertex_t> d_sorted_dsts(0, handle.get_stream());
      rmm::device_uvector<vertex_t> d_sorted_reference_srcs(0, handle.get_stream());
      rmm::device_uvector<vertex_t> d_sorted_reference_dsts(0, handle.get_stream());
      if (edge_weights) {
        auto& d_edgelist_weights =
          std::get<rmm::device_uvector<weight_t>>(edgelist_edge_property_values[0]);
        ASSERT_EQ(d_edgelist_weights.size(), d_edgelist_srcs.size());

        rmm::device_uvector<weight_t> d_sorted_weights(0, handle.get_stream());
        rmm::device_uvector<weight_t> d_sorted_reference_weights(0, handle.get_stream());
        std::tie(d_sorted_srcs, d_sorted_dsts, d_sorted_weights) =
          cugraph::test::sort<vertex_t, weight_t>(
            handle, d_edgelist_srcs, d_edgelist_dsts, d_edgelist_weights);
        std::tie(d_sorted_reference_srcs, d_sorted_reference_dsts, d_sorted_reference_weights) =
          cugraph::test::sort<vertex_t, weight_t>(handle, srcs, dsts, *weights);

        ASSERT_TRUE(cugraph::test::device_spans_equal(
          handle,
          raft::device_span<weight_t const>(d_sorted_weights.data(), d_sorted_weights.size()),
          raft::device_span<weight_t const>(d_sorted_reference_weights.data(),
                                            d_sorted_reference_weights.size())))
          << "Decompressed edge weights do not match with the input edge list.";
      } else {
        std::tie(d_sorted_srcs, d_sorted_dsts) =
          cugraph::test::sort<vertex_t>(handle, d_edgelist_srcs, d_edgelist_dsts);
        std::tie(d_sorted_reference_srcs, d_sorted_reference_dsts) =
          cugraph::test::sort<vertex_t>(handle, srcs, dsts);
      }

      ASSERT_TRUE(cugraph::test::device_spans_equal(
        handle,
        raft::device_span<vertex_t const>(d_sorted_srcs.data(), d_sorted_srcs.size()),
        raft::device_span<vertex_t const>(d_sorted_reference_srcs.data(),
                                          d_sorted_reference_srcs.size())))
        << "Decompressed edge sources do not match with the input edge list.";
      ASSERT_TRUE(cugraph::test::device_spans_equal(
        handle,
        raft::device_span<vertex_t const>(d_sorted_dsts.data(), d_sorted_dsts.size()),
        raft::device_span<vertex_t const>(d_sorted_reference_dsts.data(),
                                          d_sorted_reference_dsts.size())))
        << "Decompressed edge destinations do not match with the input edge list.";
    }
  }
};

using Tests_DecompressToEdgelist_File = Tests_DecompressToEdgelist<cugraph::test::File_Usecase>;
using Tests_DecompressToEdgelist_Rmat = Tests_DecompressToEdgelist<cugraph::test::Rmat_Usecase>;

TEST_P(Tests_DecompressToEdgelist_File, CheckInt32Int32FloatTransposeFalseDynamicFalse)
{
  auto param = override_File_Usecase_with_cmd_line_arguments(GetParam());
  run_current_test<int32_t, int32_t, float, false, false>(std::get<0>(param), std::get<1>(param));
}

TEST_P(Tests_DecompressToEdgelist_File, CheckInt32Int32FloatTransposeTrueDynamicFalse)
{
  auto param = override_File_Usecase_with_cmd_line_arguments(GetParam());
  run_current_test<int32_t, int32_t, float, true, false>(std::get<0>(param), std::get<1>(param));
}

TEST_P(Tests_DecompressToEdgelist_File, CheckInt32Int32FloatTransposeFalseDynamicTrue)
{
  auto param = override_File_Usecase_with_cmd_line_arguments(GetParam());
  run_current_test<int32_t, int32_t, float, false, true>(std::get<0>(param), std::get<1>(param));
}

TEST_P(Tests_DecompressToEdgelist_File, CheckInt32Int32FloatTransposeTrueDynamicTrue)
{
  auto param = override_File_Usecase_with_cmd_line_arguments(GetParam());
  run_current_test<int32_t, int32_t, float, true, true>(std::get<0>(param), std::get<1>(param));
}

TEST_P(Tests_DecompressToEdgelist_Rmat, CheckInt32Int32FloatTransposeFalseDynamicFalse)
{
  auto param = GetParam();
  run_current_test<int32_t, int32_t, float, false, false>(
    std::get<0>(param), override_Rmat_Usecase_with_cmd_line_arguments(std::get<1>(param)));
}

TEST_P(Tests_DecompressToEdgelist_Rmat, CheckInt32Int32FloatTransposeTrueDynamicFalse)
{
  auto param = GetParam();
  run_current_test<int32_t, int32_t, float, true, false>(
    std::get<0>(param), override_Rmat_Usecase_with_cmd_line_arguments(std::get<1>(param)));
}

TEST_P(Tests_DecompressToEdgelist_Rmat, CheckInt64Int64FloatTransposeFalseDynamicFalse)
{
  auto param = GetParam();
  run_current_test<int64_t, int64_t, float, false, false>(
    std::get<0>(param), override_Rmat_Usecase_with_cmd_line_arguments(std::get<1>(param)));
}

TEST_P(Tests_DecompressToEdgelist_Rmat, CheckInt64Int64FloatTransposeTrueDynamicFalse)
{
  auto param = GetParam();
  run_current_test<int64_t, int64_t, float, true, false>(
    std::get<0>(param), override_Rmat_Usecase_with_cmd_line_arguments(std::get<1>(param)));
}

TEST_P(Tests_DecompressToEdgelist_Rmat, CheckInt32Int32FloatTransposeFalseDynamicTrue)
{
  auto param = GetParam();
  run_current_test<int32_t, int32_t, float, false, true>(
    std::get<0>(param), override_Rmat_Usecase_with_cmd_line_arguments(std::get<1>(param)));
}

TEST_P(Tests_DecompressToEdgelist_Rmat, CheckInt32Int32FloatTransposeTrueDynamicTrue)
{
  auto param = GetParam();
  run_current_test<int32_t, int32_t, float, true, true>(
    std::get<0>(param), override_Rmat_Usecase_with_cmd_line_arguments(std::get<1>(param)));
}

TEST_P(Tests_DecompressToEdgelist_Rmat, CheckInt64Int64FloatTransposeFalseDynamicTrue)
{
  auto param = GetParam();
  run_current_test<int64_t, int64_t, float, false, true>(
    std::get<0>(param), override_Rmat_Usecase_with_cmd_line_arguments(std::get<1>(param)));
}

TEST_P(Tests_DecompressToEdgelist_Rmat, CheckInt64Int64FloatTransposeTrueDynamicTrue)
{
  auto param = GetParam();
  run_current_test<int64_t, int64_t, float, true, true>(
    std::get<0>(param), override_Rmat_Usecase_with_cmd_line_arguments(std::get<1>(param)));
}

INSTANTIATE_TEST_SUITE_P(
  file_test,
  Tests_DecompressToEdgelist_File,
  ::testing::Combine(
    // enable correctness checks
    ::testing::Values(DecompressToEdgelist_Usecase{false, true},
                      DecompressToEdgelist_Usecase{true, true},
                      DecompressToEdgelist_Usecase{false, false},
                      DecompressToEdgelist_Usecase{true, false}),
    ::testing::Values(cugraph::test::File_Usecase("test/datasets/karate.mtx"),
                      cugraph::test::File_Usecase("test/datasets/dolphins.mtx"))));

INSTANTIATE_TEST_SUITE_P(
  file_large_test,
  Tests_DecompressToEdgelist_File,
  ::testing::Combine(
    // enable correctness checks
    ::testing::Values(DecompressToEdgelist_Usecase{false, true},
                      DecompressToEdgelist_Usecase{true, true}),
    ::testing::Values(cugraph::test::File_Usecase("test/datasets/web-Google.mtx"),
                      cugraph::test::File_Usecase("test/datasets/webbase-1M.mtx"))));

INSTANTIATE_TEST_SUITE_P(
  rmat_small_test,
  Tests_DecompressToEdgelist_Rmat,
  ::testing::Combine(
    // enable correctness checks
    ::testing::Values(DecompressToEdgelist_Usecase{false, true},
                      DecompressToEdgelist_Usecase{true, true},
                      DecompressToEdgelist_Usecase{false, false},
                      DecompressToEdgelist_Usecase{true, false}),
    ::testing::Values(cugraph::test::Rmat_Usecase(10, 16, 0.57, 0.19, 0.19, 0, false, false))));

INSTANTIATE_TEST_SUITE_P(
  rmat_benchmark_test, /* note that scale & edge factor can be overridden in benchmarking (with
                          --gtest_filter to select only the rmat_benchmark_test with a specific
                          vertex & edge type combination) by command line arguments and do not
                          include more than one Rmat_Usecase that differ only in scale or edge
                          factor (to avoid running same benchmarks more than once) */
  Tests_DecompressToEdgelist_Rmat,
  ::testing::Combine(
    // disable correctness checks for large graphs
    ::testing::Values(DecompressToEdgelist_Usecase{false, true, false},
                      DecompressToEdgelist_Usecase{true, true, false}),
    ::testing::Values(cugraph::test::Rmat_Usecase(20, 32, 0.57, 0.19, 0.19, 0, false, false))));

CUGRAPH_TEST_PROGRAM_MAIN()
