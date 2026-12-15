/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "strongly_connected_components_reference.hpp"
#include "utilities/base_fixture.hpp"
#include "utilities/conversion_utilities.hpp"
#include "utilities/property_generator_utilities.hpp"
#include "utilities/test_graphs.hpp"

#include <cugraph/algorithms.hpp>
#include <cugraph/graph.hpp>
#include <cugraph/graph_functions.hpp>
#include <cugraph/graph_view.hpp>
#include <cugraph/utilities/high_res_timer.hpp>

#include <raft/core/handle.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <span>
#include <unordered_map>
#include <vector>

struct StronglyConnectedComponents_Usecase {
  bool edge_masking{false};
  bool check_correctness{true};
};

template <typename input_usecase_t>
class Tests_StronglyConnectedComponent
  : public ::testing::TestWithParam<
      std::tuple<StronglyConnectedComponents_Usecase, input_usecase_t>> {
 public:
  Tests_StronglyConnectedComponent() {}

  static void SetUpTestCase() {}
  static void TearDownTestCase() {}

  virtual void SetUp() {}
  virtual void TearDown() {}

  template <typename vertex_t, typename edge_t>
  void run_current_test(
    StronglyConnectedComponents_Usecase const& strongly_connected_components_usecase,
    input_usecase_t const& input_usecase)
  {
    constexpr bool renumber = true;

    using weight_t = float;  // dummy

    raft::handle_t handle{};
    HighResTimer hr_timer{};

    if (cugraph::test::g_perf) {
      RAFT_CUDA_TRY(cudaDeviceSynchronize());  // for consistent performance measurement
      hr_timer.start("Construct graph");
    }

    cugraph::graph_t<vertex_t, edge_t, false, false> graph(handle);
    std::optional<cugraph::vertex_property_t<vertex_t, vertex_t>> d_renumber_map_labels{
      std::nullopt};
    std::tie(graph, std::ignore, d_renumber_map_labels) =
      cugraph::test::construct_graph<vertex_t, edge_t, weight_t, false, false>(
        handle, input_usecase, false, renumber);

    if (cugraph::test::g_perf) {
      RAFT_CUDA_TRY(cudaDeviceSynchronize());  // for consistent performance measurement
      hr_timer.stop();
      hr_timer.display_and_clear(std::cout);
    }

    auto graph_view = graph.view();
    ASSERT_FALSE(graph_view.is_symmetric())
      << "Strongly connected components works only on directed (asymmetric) graphs.";

    std::optional<cugraph::edge_property_t<edge_t, bool>> edge_mask{std::nullopt};
    if (strongly_connected_components_usecase.edge_masking) {
      edge_mask =
        cugraph::test::generate<decltype(graph_view), bool>::edge_property(handle, graph_view, 2);
      graph_view.attach_edge_mask(edge_mask->view());
    }

    if (cugraph::test::g_perf) {
      RAFT_CUDA_TRY(cudaDeviceSynchronize());  // for consistent performance measurement
      hr_timer.start("Strongly_connected_components");
    }

    auto d_components = cugraph::strongly_connected_components(handle, graph_view);

    if (cugraph::test::g_perf) {
      RAFT_CUDA_TRY(cudaDeviceSynchronize());  // for consistent performance measurement
      hr_timer.stop();
      hr_timer.display_and_clear(std::cout);
    }

    if (strongly_connected_components_usecase.check_correctness) {
      std::vector<edge_t> h_offsets{};
      std::vector<vertex_t> h_indices{};
      std::tie(h_offsets, h_indices, std::ignore) =
        cugraph::test::graph_to_host_csr<vertex_t, edge_t, weight_t, false, false>(
          handle,
          graph_view,
          std::nullopt,
          d_renumber_map_labels ? std::make_optional(d_renumber_map_labels->view()) : std::nullopt);

      auto h_reference_components = strongly_connected_components_reference(
        std::span<edge_t const>(h_offsets.data(), h_offsets.size()),
        std::span<vertex_t const>(h_indices.data(), h_indices.size()));

      std::vector<vertex_t> h_cugraph_components{};
      if (renumber) {
        rmm::device_uvector<vertex_t> d_unrenumbered_components(size_t{0}, handle.get_stream());
        std::tie(std::ignore, d_unrenumbered_components) =
          cugraph::test::sort_by_key<vertex_t, vertex_t>(
            handle, d_renumber_map_labels->release_buffer(), d_components);
        h_cugraph_components = cugraph::test::to_host(handle, d_unrenumbered_components);
      } else {
        h_cugraph_components = cugraph::test::to_host(handle, d_components);
      }

      ASSERT_EQ(h_cugraph_components.size(), h_reference_components.size());

      std::unordered_map<vertex_t, vertex_t> cugraph_to_reference_map{};
      std::unordered_map<vertex_t, vertex_t> reference_to_cugraph_map{};
      bool match{true};
      for (size_t i = 0; match && (i < h_reference_components.size()); ++i) {
        auto cugraph_c   = h_cugraph_components[i];
        auto reference_c = h_reference_components[i];
        match =
          (cugraph_to_reference_map.insert({cugraph_c, reference_c}).first->second ==
           reference_c) &&
          (reference_to_cugraph_map.insert({reference_c, cugraph_c}).first->second == cugraph_c);
      }

      ASSERT_TRUE(match) << "components do not match with the reference values.";
    }
  }
};

using Tests_StronglyConnectedComponents_File =
  Tests_StronglyConnectedComponent<cugraph::test::File_Usecase>;
using Tests_StronglyConnectedComponents_Rmat =
  Tests_StronglyConnectedComponent<cugraph::test::Rmat_Usecase>;

TEST_P(Tests_StronglyConnectedComponents_File, CheckInt32Int32)
{
  auto param = GetParam();
  run_current_test<int32_t, int32_t>(std::get<0>(param), std::get<1>(param));
}

TEST_P(Tests_StronglyConnectedComponents_Rmat, CheckInt32Int32)
{
  auto param = GetParam();
  run_current_test<int32_t, int32_t>(
    std::get<0>(param), override_Rmat_Usecase_with_cmd_line_arguments(std::get<1>(param)));
}

TEST_P(Tests_StronglyConnectedComponents_Rmat, CheckInt64Int64)
{
  auto param = GetParam();
  run_current_test<int64_t, int64_t>(
    std::get<0>(param), override_Rmat_Usecase_with_cmd_line_arguments(std::get<1>(param)));
}

INSTANTIATE_TEST_SUITE_P(
  file_test,
  Tests_StronglyConnectedComponents_File,
  ::testing::Values(std::make_tuple(StronglyConnectedComponents_Usecase{false},
                                    cugraph::test::File_Usecase("karate-asymmetric.csv")),
                    std::make_tuple(StronglyConnectedComponents_Usecase{true},
                                    cugraph::test::File_Usecase("karate-asymmetric.csv")),
                    std::make_tuple(StronglyConnectedComponents_Usecase{false},
                                    cugraph::test::File_Usecase("test/datasets/cage6.mtx")),
                    std::make_tuple(StronglyConnectedComponents_Usecase{true},
                                    cugraph::test::File_Usecase("test/datasets/cage6.mtx"))));

INSTANTIATE_TEST_SUITE_P(
  file_large_test,
  Tests_StronglyConnectedComponents_File,
  ::testing::Values(
    std::make_tuple(StronglyConnectedComponents_Usecase{false},
                    cugraph::test::File_Usecase("test/datasets/soc-LiveJournal1.mtx")),
    std::make_tuple(StronglyConnectedComponents_Usecase{true},
                    cugraph::test::File_Usecase("test/datasets/soc-LiveJournal1.mtx"))));

INSTANTIATE_TEST_SUITE_P(
  rmat_small_test,
  Tests_StronglyConnectedComponents_Rmat,
  ::testing::Values(
    std::make_tuple(StronglyConnectedComponents_Usecase{false},
                    cugraph::test::Rmat_Usecase(10, 16, 0.57, 0.19, 0.19, 0, false, false)),
    std::make_tuple(StronglyConnectedComponents_Usecase{true},
                    cugraph::test::Rmat_Usecase(10, 16, 0.57, 0.19, 0.19, 0, false, false))));

INSTANTIATE_TEST_SUITE_P(
  rmat_benchmark_test, /* note that scale & edge factor can be overridden in benchmarking (with
                          --gtest_filter to select only the rmat_benchmark_test with a specific
                          vertex & edge type combination) by command line arguments and do not
                          include more than one Rmat_Usecase that differ only in scale or edge
                          factor (to avoid running same benchmarks more than once) */
  Tests_StronglyConnectedComponents_Rmat,
  ::testing::Values(
    std::make_tuple(StronglyConnectedComponents_Usecase{false, false},
                    cugraph::test::Rmat_Usecase(20, 16, 0.57, 0.19, 0.19, 0, false, false)),
    std::make_tuple(StronglyConnectedComponents_Usecase{true, false},
                    cugraph::test::Rmat_Usecase(20, 16, 0.57, 0.19, 0.19, 0, false, false))));

CUGRAPH_TEST_PROGRAM_MAIN()
