/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "bh_kernels.cuh"
#include "converters/legacy/COOtoCSR.cuh"
#include "fa2_kernels.cuh"
#include "utils.hpp"

#include <cugraph/detail/utility_wrappers.hpp>
#include <cugraph/legacy/graph.hpp>
#include <cugraph/legacy/internals.hpp>
#include <cugraph/utilities/error.hpp>
#include <cugraph/utilities/thrust_wrappers/fill.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <cuda/functional>
#include <cuda/stream>
#include <thrust/fill.h>
#include <thrust/reduce.h>

namespace cugraph {
namespace detail {

template <typename vertex_t, typename edge_t, typename weight_t>
void barnes_hut(raft::handle_t const& handle,
                raft::random::RngState& rng_state,
                legacy::GraphCOOView<vertex_t, edge_t, weight_t>& graph,
                float* pos,
                const int max_iter                            = 500,
                float* x_start                                = nullptr,
                float* y_start                                = nullptr,
                bool outbound_attraction_distribution         = true,
                bool lin_log_mode                             = false,
                bool prevent_overlapping                      = false,
                float* vertex_radius                          = nullptr,
                const float overlap_scaling_ratio             = 100.0,
                const float edge_weight_influence             = 1.0,
                const float jitter_tolerance                  = 1.0,
                const float theta                             = 0.5,
                const float scaling_ratio                     = 2.0,
                bool strong_gravity_mode                      = false,
                const float gravity                           = 1.0,
                float* vertex_mobility                        = nullptr,
                float* vertex_mass                            = nullptr,
                bool verbose                                  = false,
                internals::GraphBasedDimRedCallback* callback = nullptr)
{
  cuda::stream_ref stream_view(handle.get_stream());
  const edge_t e   = graph.number_of_edges;
  const vertex_t n = graph.number_of_vertices;

  const int blocks = getMultiProcessorCount();
  // A tiny jitter to promote numerical stability/
  const float epssq = 0.0025;
  // We use the same array for nodes and cells.
  int nnodes = n * 2;
  if (nnodes < 1024 * blocks) nnodes = 1024 * blocks;
  while ((nnodes & (32 - 1)) != 0)
    nnodes++;
  nnodes--;

  // Allocate more space
  //---------------------------------------------------
  rmm::device_uvector<unsigned> d_limiter(1, stream_view);
  rmm::device_uvector<int> d_maxdepthd(1, stream_view);
  rmm::device_uvector<int> d_bottomd(1, stream_view);
  rmm::device_uvector<float> d_radiusd(1, stream_view);

  unsigned* limiter = d_limiter.data();
  int* maxdepthd    = d_maxdepthd.data();
  int* bottomd      = d_bottomd.data();
  float* radiusd    = d_radiusd.data();

  InitializationKernel<<<1, 1, 0, stream_view.get()>>>(limiter, maxdepthd, radiusd);
  RAFT_CHECK_CUDA(stream_view.get());

  const int FOUR_NNODES     = 4 * nnodes;
  const int FOUR_N          = 4 * n;
  const float theta_squared = theta * theta;
  const int NNODES          = nnodes;

  rmm::device_uvector<int> d_startl(nnodes + 1, stream_view);
  rmm::device_uvector<int> d_childl((nnodes + 1) * 4, stream_view);
  rmm::device_uvector<float> d_massl(nnodes + 1, stream_view);
  rmm::device_uvector<edge_t> d_massl_edge_t(0, stream_view);

  rmm::device_uvector<float> d_maxxl(blocks * FACTOR1, stream_view);
  rmm::device_uvector<float> d_maxyl(blocks * FACTOR1, stream_view);
  rmm::device_uvector<float> d_minxl(blocks * FACTOR1, stream_view);
  rmm::device_uvector<float> d_minyl(blocks * FACTOR1, stream_view);

  int* startl  = d_startl.data();
  int* childl  = d_childl.data();
  float* massl = d_massl.data();
  edge_t* massl_edge_t{nullptr};

  float* maxxl = d_maxxl.data();
  float* maxyl = d_maxyl.data();
  float* minxl = d_minxl.data();
  float* minyl = d_minyl.data();

  // SummarizationKernel
  rmm::device_uvector<int> d_countl(nnodes + 1, stream_view);
  int* countl = d_countl.data();

  // SortKernel
  rmm::device_uvector<int> d_sortl(nnodes + 1, stream_view);
  int* sortl = d_sortl.data();

  // RepulsionKernel
  rmm::device_uvector<float> d_rep_forces((nnodes + 1) * 2, stream_view);
  float* rep_forces = d_rep_forces.data();

  rmm::device_uvector<float> d_radius_squared(1, stream_view);
  float* radiusd_squared = d_radius_squared.data();

  rmm::device_uvector<float> d_nodes_pos((nnodes + 1) * 2, stream_view);
  float* nodes_pos = d_nodes_pos.data();

  // Copy start x and y positions.
  if (x_start && y_start) {
    raft::copy(nodes_pos, x_start, n, stream_view.get());
    raft::copy(nodes_pos + nnodes + 1, y_start, n, stream_view.get());
  } else {
    // Initialize positions with random values
    uniform_random_fill(
      handle.get_stream(), nodes_pos, (nnodes + 1) * 2, -100.0f, 100.0f, rng_state);
  }

  // Allocate arrays for force computation
  float* attract{nullptr};
  float* old_forces{nullptr};
  float* swinging{nullptr};
  float* traction{nullptr};

  rmm::device_uvector<float> d_attract(n * 2, stream_view);
  rmm::device_uvector<float> d_old_forces(n * 2, stream_view);
  rmm::device_uvector<float> d_swinging(n, stream_view);
  rmm::device_uvector<float> d_traction(n, stream_view);

  attract    = d_attract.data();
  old_forces = d_old_forces.data();
  swinging   = d_swinging.data();
  traction   = d_traction.data();

  cugraph::fill(handle.get_thrust_policy(), d_old_forces.begin(), d_old_forces.end(), 0.f);

  if (graph.number_of_edges > 0) {
    // Sort COO for coalesced memory access.
    sort(graph, stream_view.get());
    RAFT_CHECK_CUDA(stream_view.get());
  }

  if (vertex_mass != nullptr) {
    // Fill masses with 1 (because `nnodes + 1 > n`)
    cugraph::fill(handle.get_thrust_policy(), d_massl.begin() + n, d_massl.end(), 1.f);
    raft::copy(massl, vertex_mass, n, stream_view.get());
  } else {
    // FA2 requires degree + 1
    d_massl_edge_t.resize(nnodes + 1, handle.get_stream());
    cugraph::fill(handle.get_thrust_policy(), d_massl_edge_t.begin(), d_massl_edge_t.end(), 1);
    massl_edge_t = d_massl_edge_t.data();
    graph.degree(massl_edge_t, cugraph::legacy::DegreeDirection::OUT);
    RAFT_CHECK_CUDA(stream_view.get());

    thrust::transform(
      handle.get_thrust_policy(),
      d_massl_edge_t.begin(),
      d_massl_edge_t.end(),
      d_massl.begin(),
      cuda::proclaim_return_type<float>([] __device__(edge_t x) { return static_cast<float>(x); }));
  }

  const vertex_t* row = graph.src_indices;
  const vertex_t* col = graph.dst_indices;
  const weight_t* v   = graph.edge_data;

  // Scalars used to adapt global speed.
  float speed                     = 1.f;
  float speed_efficiency          = 1.f;
  float outbound_att_compensation = 1.f;
  float jt                        = 0.f;

  // If outboundAttractionDistribution active, compensate.
  if (outbound_attraction_distribution) {
    float sum = thrust::reduce(handle.get_thrust_policy(), d_massl.begin(), d_massl.begin() + n);
    outbound_att_compensation = sum / (float)n;
  }

  //
  // Set cache levels for faster algorithm execution
  //---------------------------------------------------
  cudaFuncSetCacheConfig(BoundingBoxKernel, cudaFuncCachePreferShared);
  cudaFuncSetCacheConfig(TreeBuildingKernel, cudaFuncCachePreferL1);
  cudaFuncSetCacheConfig(ClearKernel1, cudaFuncCachePreferL1);
  cudaFuncSetCacheConfig(ClearKernel2, cudaFuncCachePreferL1);
  cudaFuncSetCacheConfig(SummarizationKernel, cudaFuncCachePreferShared);
  cudaFuncSetCacheConfig(SortKernel, cudaFuncCachePreferL1);
  cudaFuncSetCacheConfig(RepulsionKernel, cudaFuncCachePreferL1);
  cudaFuncSetCacheConfig(apply_forces_bh, cudaFuncCachePreferL1);

  if (callback) {
    callback->setup<float>(nnodes + 1, 2);
    callback->on_preprocess_end(nodes_pos);
  }

  for (int iter = 0; iter < max_iter; ++iter) {
    // Reset force values
    cugraph::fill(handle.get_thrust_policy(), d_rep_forces.begin(), d_rep_forces.end(), 0.f);
    cugraph::fill(handle.get_thrust_policy(), d_attract.begin(), d_attract.end(), 0.f);
    cugraph::fill(handle.get_thrust_policy(), d_swinging.begin(), d_swinging.end(), 0.f);
    cugraph::fill(handle.get_thrust_policy(), d_traction.begin(), d_traction.end(), 0.f);

    // Compute bounding box around all bodies
    BoundingBoxKernel<<<blocks * FACTOR1, THREADS1, 0, stream_view.get()>>>(startl,
                                                                            childl,
                                                                            massl,
                                                                            nodes_pos,
                                                                            nodes_pos + nnodes + 1,
                                                                            maxxl,
                                                                            maxyl,
                                                                            minxl,
                                                                            minyl,
                                                                            FOUR_NNODES,
                                                                            NNODES,
                                                                            n,
                                                                            limiter,
                                                                            radiusd);
    RAFT_CHECK_CUDA(stream_view.get());

    // ResetKernel squares the current bounding box radius for the opening criterion.
    ResetKernel<<<1, 1, 0, stream_view.get()>>>(radiusd_squared, bottomd, NNODES, radiusd);
    RAFT_CHECK_CUDA(stream_view.get());

    ClearKernel1<<<blocks, 1024, 0, stream_view.get()>>>(childl, FOUR_NNODES, FOUR_N);
    RAFT_CHECK_CUDA(stream_view.get());

    // Build quadtree
    TreeBuildingKernel<<<blocks * FACTOR2, THREADS2, 0, stream_view.get()>>>(
      childl, nodes_pos, nodes_pos + nnodes + 1, NNODES, n, maxdepthd, bottomd, radiusd);
    RAFT_CHECK_CUDA(stream_view.get());

    ClearKernel2<<<blocks, 1024, 0, stream_view.get()>>>(startl, massl, NNODES, bottomd);
    RAFT_CHECK_CUDA(stream_view.get());

    // Summarizes mass and position for each cell, bottom up approach
    SummarizationKernel<<<blocks * FACTOR3, THREADS3, 0, stream_view.get()>>>(
      countl, childl, massl, nodes_pos, nodes_pos + nnodes + 1, NNODES, n, bottomd);
    RAFT_CHECK_CUDA(stream_view.get());

    // Group closed bodies together, used to speed up Repulsion kernel
    SortKernel<<<blocks * FACTOR4, THREADS4, 0, stream_view.get()>>>(
      sortl, countl, startl, childl, NNODES, n, bottomd);
    RAFT_CHECK_CUDA(stream_view.get());

    // Force computation O(n . log(n))
    RepulsionKernel<<<blocks * FACTOR5, THREADS5, 0, stream_view.get()>>>(scaling_ratio,
                                                                          theta,
                                                                          epssq,
                                                                          sortl,
                                                                          childl,
                                                                          massl,
                                                                          nodes_pos,
                                                                          nodes_pos + nnodes + 1,
                                                                          rep_forces,
                                                                          rep_forces + nnodes + 1,
                                                                          theta_squared,
                                                                          NNODES,
                                                                          FOUR_NNODES,
                                                                          n,
                                                                          radiusd_squared,
                                                                          maxdepthd);
    RAFT_CHECK_CUDA(stream_view.get());

    apply_gravity<vertex_t>(nodes_pos,
                            nodes_pos + nnodes + 1,
                            attract,
                            attract + n,
                            massl,
                            gravity,
                            strong_gravity_mode,
                            scaling_ratio,
                            n,
                            stream_view.get());

    apply_attraction<vertex_t, edge_t, weight_t>(row,
                                                 col,
                                                 v,
                                                 e,
                                                 nodes_pos,
                                                 nodes_pos + nnodes + 1,
                                                 attract,
                                                 attract + n,
                                                 massl,
                                                 outbound_attraction_distribution,
                                                 lin_log_mode,
                                                 edge_weight_influence,
                                                 outbound_att_compensation,
                                                 prevent_overlapping,
                                                 vertex_radius,
                                                 stream_view.get());

    compute_local_speed<vertex_t>(rep_forces,
                                  rep_forces + nnodes + 1,
                                  attract,
                                  attract + n,
                                  old_forces,
                                  old_forces + n,
                                  massl,
                                  swinging,
                                  traction,
                                  n,
                                  stream_view.get());

    // Compute global swinging and traction values
    const float s =
      thrust::reduce(handle.get_thrust_policy(), d_swinging.begin(), d_swinging.end());

    const float t =
      thrust::reduce(handle.get_thrust_policy(), d_traction.begin(), d_traction.end());

    // Compute global speed based on global and local swinging and traction.
    adapt_speed<vertex_t>(jitter_tolerance, &jt, &speed, &speed_efficiency, s, t, n);

    // Update positions
    apply_forces_bh<<<blocks * FACTOR6, THREADS6, 0, stream_view.get()>>>(nodes_pos,
                                                                          nodes_pos + nnodes + 1,
                                                                          attract,
                                                                          attract + n,
                                                                          rep_forces,
                                                                          rep_forces + nnodes + 1,
                                                                          old_forces,
                                                                          old_forces + n,
                                                                          swinging,
                                                                          prevent_overlapping,
                                                                          vertex_mobility,
                                                                          speed,
                                                                          n);

    if (callback) callback->on_epoch_end(nodes_pos);

    if (verbose) {
      std::cout << "iteration: " << iter + 1 << ", speed: " << speed
                << ", speed_efficiency: " << speed_efficiency << ", jt: " << jt
                << ", swinging: " << s << ", traction: " << t << "\n";
    }
  }

  // Copy nodes positions into final output pos
  raft::copy(pos, nodes_pos, n, stream_view.get());
  raft::copy(pos + n, nodes_pos + nnodes + 1, n, stream_view.get());

  if (callback) callback->on_train_end(nodes_pos);
}

}  // namespace detail
}  // namespace cugraph
