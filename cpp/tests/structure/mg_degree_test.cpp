/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "utilities/base_fixture.hpp"
#include "utilities/conversion_utilities.hpp"
#include "utilities/mg_utilities.hpp"
#include "utilities/test_graphs.hpp"

#include <cugraph/graph.hpp>
#include <cugraph/graph_functions.hpp>
#include <cugraph/graph_view.hpp>
#include <cugraph/utilities/high_res_timer.hpp>

#include <raft/core/comms.hpp>
#include <raft/core/handle.hpp>

#include <rmm/device_uvector.hpp>

#include <gtest/gtest.h>

#include <algorithm>

struct Degree_Usecase {
  bool check_correctness{true};
};

template <typename input_usecase_t>
class Tests_MGDegree
  : public ::testing::TestWithParam<std::tuple<Degree_Usecase, input_usecase_t>> {
 public:
  Tests_MGDegree() {}

  static void SetUpTestCase() { handle_ = cugraph::test::initialize_mg_handle(); }

  static void TearDownTestCase() { handle_.reset(); }

  virtual void SetUp() {}
  virtual void TearDown() {}

  // Compare the results of computing (max) in/out-degrees on multiple GPUs to that of a single-GPU
  // run
  template <typename vertex_t, typename edge_t, bool store_transposed>
  void run_current_test(Degree_Usecase const& degree_usecase, input_usecase_t const& input_usecase)
  {
    using weight_t    = float;  // dummy
    using edge_type_t = int32_t;

    HighResTimer hr_timer{};

    // 1. create MG graph

    if (cugraph::test::g_perf) {
      RAFT_CUDA_TRY(cudaDeviceSynchronize());  // for consistent performance measurement
      handle_->get_comms().barrier();
      hr_timer.start("MG Construct graph");
    }

    cugraph::graph_t<vertex_t, edge_t, store_transposed, true> mg_graph(*handle_);
    std::optional<cugraph::vertex_property_t<vertex_t, vertex_t>> mg_renumber_map{std::nullopt};
    std::tie(mg_graph, std::ignore, mg_renumber_map) =
      cugraph::test::construct_graph<vertex_t, edge_t, weight_t, store_transposed, true>(
        *handle_, input_usecase, false, true);

    if (cugraph::test::g_perf) {
      RAFT_CUDA_TRY(cudaDeviceSynchronize());  // for consistent performance measurement
      handle_->get_comms().barrier();
      hr_timer.stop();
      hr_timer.display_and_clear(std::cout);
    }

    auto mg_graph_view = mg_graph.view();

    // 2. run MG compute_in_degrees, compute_out_degrees, compute_max_in_degree &
    // compute_max_out_degree

    if (cugraph::test::g_perf) {
      RAFT_CUDA_TRY(cudaDeviceSynchronize());  // for consistent performance measurement
      handle_->get_comms().barrier();
      hr_timer.start("MG Compute degrees");
    }

    auto d_mg_in_degrees  = cugraph::compute_in_degrees(*handle_, mg_graph_view);
    auto d_mg_out_degrees = cugraph::compute_out_degrees(*handle_, mg_graph_view);

    auto mg_max_in_degree  = cugraph::compute_max_in_degree(*handle_, mg_graph_view);
    auto mg_max_out_degree = cugraph::compute_max_out_degree(*handle_, mg_graph_view);

    if (cugraph::test::g_perf) {
      RAFT_CUDA_TRY(cudaDeviceSynchronize());  // for consistent performance measurement
      handle_->get_comms().barrier();
      hr_timer.stop();
      hr_timer.display_and_clear(std::cout);
    }

    // 3. compare SG & MG results

    if (degree_usecase.check_correctness) {
      // 3-1. aggregate MG results

      auto d_mg_in_degree_values  = d_mg_in_degrees.release_buffer();
      auto d_mg_out_degree_values = d_mg_out_degrees.release_buffer();

      rmm::device_uvector<edge_t> d_mg_aggregate_in_degrees(0, handle_->get_stream());
      std::tie(std::ignore, d_mg_aggregate_in_degrees) =
        cugraph::test::mg_vertex_property_values_to_sg_vertex_property_values(
          *handle_,
          mg_graph_view,
          std::make_optional(mg_renumber_map->view()),
          std::nullopt,
          std::optional<raft::device_span<vertex_t const>>{std::nullopt},
          raft::device_span<edge_t const>(d_mg_in_degree_values.data(),
                                          d_mg_in_degree_values.size()));

      rmm::device_uvector<edge_t> d_mg_aggregate_out_degrees(0, handle_->get_stream());
      std::tie(std::ignore, d_mg_aggregate_out_degrees) =
        cugraph::test::mg_vertex_property_values_to_sg_vertex_property_values(
          *handle_,
          mg_graph_view,
          std::make_optional(mg_renumber_map->view()),
          std::nullopt,
          std::optional<raft::device_span<vertex_t const>>{std::nullopt},
          raft::device_span<edge_t const>(d_mg_out_degree_values.data(),
                                          d_mg_out_degree_values.size()));

      cugraph::graph_t<vertex_t, edge_t, store_transposed, false> sg_graph(*handle_);
      std::tie(sg_graph, std::ignore, std::ignore, std::ignore, std::ignore) =
        cugraph::test::mg_graph_to_sg_graph(
          *handle_,
          mg_graph_view,
          std::optional<cugraph::edge_property_view_t<edge_t, weight_t const*>>{std::nullopt},
          std::optional<cugraph::edge_property_view_t<edge_t, edge_t const*>>{std::nullopt},
          std::optional<cugraph::edge_property_view_t<edge_t, edge_type_t const*>>{std::nullopt},
          std::make_optional(mg_renumber_map->view()),
          false);

      if (handle_->get_comms().get_rank() == int{0}) {
        auto sg_graph_view = sg_graph.view();

        ASSERT_EQ(mg_graph_view.number_of_vertices(), sg_graph_view.number_of_vertices());

        // 3-2. run SG compute_in_degrees, compute_out_degrees, compute_max_in_degree &
        // compute_max_out_degree

        auto d_sg_in_degrees  = cugraph::compute_in_degrees(*handle_, sg_graph_view);
        auto d_sg_out_degrees = cugraph::compute_out_degrees(*handle_, sg_graph_view);

        auto sg_max_in_degree  = cugraph::compute_max_in_degree(*handle_, sg_graph_view);
        auto sg_max_out_degree = cugraph::compute_max_out_degree(*handle_, sg_graph_view);

        // 3-3. compare

        auto h_mg_aggregate_in_degrees =
          cugraph::test::to_host(*handle_, d_mg_aggregate_in_degrees);
        auto h_mg_aggregate_out_degrees =
          cugraph::test::to_host(*handle_, d_mg_aggregate_out_degrees);
        auto h_sg_in_degrees  = cugraph::test::to_host(*handle_, d_sg_in_degrees.view());
        auto h_sg_out_degrees = cugraph::test::to_host(*handle_, d_sg_out_degrees.view());

        ASSERT_TRUE(std::equal(h_mg_aggregate_in_degrees.begin(),
                               h_mg_aggregate_in_degrees.end(),
                               h_sg_in_degrees.begin()))
          << "MG in-degree values do not match with the SG values.";
        ASSERT_TRUE(std::equal(h_mg_aggregate_out_degrees.begin(),
                               h_mg_aggregate_out_degrees.end(),
                               h_sg_out_degrees.begin()))
          << "MG out-degree values do not match with the SG values.";

        ASSERT_EQ(mg_max_in_degree, sg_max_in_degree)
          << "MG max in-degree does not match with the SG value.";
        ASSERT_EQ(mg_max_out_degree, sg_max_out_degree)
          << "MG max out-degree does not match with the SG value.";
      }
    }
  }

 private:
  static std::unique_ptr<raft::handle_t> handle_;
};

template <typename input_usecase_t>
std::unique_ptr<raft::handle_t> Tests_MGDegree<input_usecase_t>::handle_ = nullptr;

using Tests_MGDegree_File = Tests_MGDegree<cugraph::test::File_Usecase>;
using Tests_MGDegree_Rmat = Tests_MGDegree<cugraph::test::Rmat_Usecase>;

TEST_P(Tests_MGDegree_File, CheckInt32Int32TransposeFalse)
{
  auto param = GetParam();
  run_current_test<int32_t, int32_t, false>(std::get<0>(param), std::get<1>(param));
}

TEST_P(Tests_MGDegree_Rmat, CheckInt32Int32TransposeFalse)
{
  auto param = GetParam();
  run_current_test<int32_t, int32_t, false>(
    std::get<0>(param), override_Rmat_Usecase_with_cmd_line_arguments(std::get<1>(param)));
}

TEST_P(Tests_MGDegree_Rmat, CheckInt64Int64TransposeFalse)
{
  auto param = GetParam();
  run_current_test<int64_t, int64_t, false>(
    std::get<0>(param), override_Rmat_Usecase_with_cmd_line_arguments(std::get<1>(param)));
}

TEST_P(Tests_MGDegree_File, CheckInt32Int32TransposeTrue)
{
  auto param = GetParam();
  run_current_test<int32_t, int32_t, true>(std::get<0>(param), std::get<1>(param));
}

TEST_P(Tests_MGDegree_Rmat, CheckInt32Int32TransposeTrue)
{
  auto param = GetParam();
  run_current_test<int32_t, int32_t, true>(
    std::get<0>(param), override_Rmat_Usecase_with_cmd_line_arguments(std::get<1>(param)));
}

INSTANTIATE_TEST_SUITE_P(
  file_tests,
  Tests_MGDegree_File,
  ::testing::Combine(
    // enable correctness checks
    ::testing::Values(Degree_Usecase{}),
    ::testing::Values(cugraph::test::File_Usecase("test/datasets/karate.mtx"),
                      cugraph::test::File_Usecase("test/datasets/web-Google.mtx"),
                      cugraph::test::File_Usecase("test/datasets/webbase-1M.mtx"))));

INSTANTIATE_TEST_SUITE_P(rmat_small_tests,
                         Tests_MGDegree_Rmat,
                         ::testing::Combine(::testing::Values(Degree_Usecase{}),
                                            ::testing::Values(cugraph::test::Rmat_Usecase(
                                              10, 16, 0.57, 0.19, 0.19, 0, false, false))));

INSTANTIATE_TEST_SUITE_P(
  rmat_benchmark_test, /* note that scale & edge factor can be overridden in benchmarking (with
                          --gtest_filter to select only the rmat_benchmark_test with a specific
                          vertex & edge type combination) by command line arguments and do not
                          include more than one Rmat_Usecase that differ only in scale or edge
                          factor (to avoid running same benchmarks more than once) */
  Tests_MGDegree_Rmat,
  ::testing::Combine(
    ::testing::Values(Degree_Usecase{false}),
    ::testing::Values(cugraph::test::Rmat_Usecase(20, 32, 0.57, 0.19, 0.19, 0, false, false))));

CUGRAPH_MG_TEST_PROGRAM_MAIN()
