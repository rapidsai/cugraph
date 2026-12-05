# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PageRank semantics: closed-form cases and properties the algorithm must satisfy.

Agreement with an independent implementation over many graphs and dtypes is covered by
tests/contract. These tests pin conventions (dangling vertices, weights, parameters) with values
that can be derived by hand or by an invariance argument.
"""

import pytest

import numpy as np

from graphs import HostGraph
from registry import build_graph
from testing_utils import to_host

cg = pytest.importorskip("cugraph_python")

CYCLE = HostGraph.from_edges("cycle", [(10, 20), (20, 30), (30, 10)])
# 0 sends most of its weight to 2. 1 and 2 send everything back to 0.
WEB = HostGraph(
    "web", np.array([0, 0, 1, 2]), np.array([1, 2, 0, 0]), np.array([1.0, 9, 1, 1])
)


def _rank(ctx, host, weight_dtype=None, vertex_dtype=np.int32, **options):
    graph, properties = build_graph(ctx, host, vertex_dtype, weight_dtype, True)
    weights = None if weight_dtype is None else properties[0]
    vertices, scores, iterations, converged = cg.pagerank(graph, weights, **options)
    got = dict(zip(to_host(vertices).tolist(), to_host(scores).tolist()))
    return got, iterations, converged


def test_a_cycle_ranks_every_vertex_equally(ctx):
    scores, iterations, converged = _rank(ctx, CYCLE)
    assert converged and iterations >= 1
    assert scores.keys() == {10, 20, 30}
    assert scores == pytest.approx(dict.fromkeys(scores, 1 / 3), abs=1e-5)


def test_a_dangling_vertex_spreads_its_rank_uniformly(ctx):
    # Edge 0 -> 1 leaves vertex 1 with no out-edges. Solving the fixed point by hand with
    # alpha = 0.85 gives rank(0) = 1 / (2 + alpha) and rank(1) = 1 - rank(0).
    scores, _, converged = _rank(ctx, HostGraph.from_edges("sink", [(0, 1)]))
    alpha = 0.85
    assert converged
    assert scores[0] == pytest.approx(1 / (2 + alpha), abs=1e-5)
    assert scores[1] == pytest.approx(1 - 1 / (2 + alpha), abs=1e-5)


def test_weights_tilt_the_rank_toward_the_heavier_edge(ctx):
    scores, _, converged = _rank(ctx, WEB, np.float64, epsilon=1e-12)
    assert converged
    assert scores[2] > 2 * scores[1]
    assert sum(scores.values()) == pytest.approx(1.0, abs=1e-8)


def test_all_equal_weights_match_the_unweighted_result(ctx):
    ones = HostGraph("ones", WEB.sources, WEB.destinations, np.ones(4))
    weighted, _, _ = _rank(ctx, ones, np.float64, epsilon=1e-12)
    unweighted, _, _ = _rank(ctx, ones, None, epsilon=1e-12)
    assert weighted == pytest.approx(unweighted, abs=1e-6)


def test_scaling_every_weight_changes_nothing(ctx):
    scaled = HostGraph("scaled", WEB.sources, WEB.destinations, WEB.weights * 1000)
    base, _, _ = _rank(ctx, WEB, np.float64, epsilon=1e-12)
    bigger, _, _ = _rank(ctx, scaled, np.float64, epsilon=1e-12)
    assert bigger == pytest.approx(base, abs=1e-8)


def test_parallel_edges_add_their_weights(ctx):
    split = HostGraph(
        "split",
        np.array([0, 0, 0, 1, 2]),
        np.array([1, 2, 2, 0, 0]),
        np.array([1.0, 4, 5, 1, 1]),
    )
    merged, _, _ = _rank(ctx, WEB, np.float64, epsilon=1e-12)
    parallel, _, _ = _rank(ctx, split, np.float64, epsilon=1e-12)
    assert parallel == pytest.approx(merged, abs=1e-8)


def test_alpha_zero_ignores_the_graph(ctx):
    scores, _, converged = _rank(ctx, WEB, alpha=0.0)
    assert converged
    assert scores == pytest.approx(dict.fromkeys(scores, 1 / 3), abs=1e-6)


def test_a_higher_alpha_follows_the_edges_more(ctx):
    low, _, _ = _rank(ctx, WEB, alpha=0.3)
    high, _, _ = _rank(ctx, WEB, alpha=0.9)
    # Vertex 0 is the hub everything returns to.
    assert high[0] > low[0] > 1 / 3


def test_stopping_early_reports_non_convergence_with_a_valid_distribution(ctx):
    scores, iterations, converged = _rank(ctx, WEB, max_iterations=1, epsilon=1e-12)
    assert not converged
    assert iterations == 1
    assert sum(scores.values()) == pytest.approx(1.0, abs=1e-5)


def test_a_loose_epsilon_stops_after_one_iteration(ctx):
    _, iterations, converged = _rank(ctx, WEB, epsilon=10.0)
    assert converged
    assert iterations == 1


def test_a_tighter_epsilon_never_takes_fewer_iterations(ctx):
    counts = [_rank(ctx, WEB, epsilon=e)[1] for e in (1e-2, 1e-4, 1e-6)]
    assert counts == sorted(counts)


def test_iterations_never_exceed_the_limit(ctx):
    for limit in (1, 2, 3, 5):
        _, iterations, _ = _rank(ctx, WEB, max_iterations=limit, epsilon=1e-12)
        assert iterations <= limit
