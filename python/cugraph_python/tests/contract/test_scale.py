# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Large graphs, checked against the same oracles. Opt in with ``-m extended``."""

import pytest

import numpy as np

from graphs import erdos_renyi, power_law
from registry import ALGOS, build_graph, PAGERANK
from testing_utils import to_host

cg = pytest.importorskip("cugraph_python")

pytestmark = pytest.mark.extended

LARGE = {
    "erdos_renyi_20k": lambda: erdos_renyi(seed=5, vertices=20_000, edges=100_000),
    "power_law_10k": lambda: power_law(seed=5, vertices=10_000),
}


@pytest.mark.parametrize(
    "vertex_dtype", [np.int32, np.int64], ids=lambda d: np.dtype(d).name
)
@pytest.mark.parametrize("algo", ALGOS, ids=repr)
@pytest.mark.parametrize("make_graph", LARGE.values(), ids=LARGE.keys())
def test_large_graph_matches_the_oracle(ctx, algo, make_graph, vertex_dtype):
    algo.verify(algo.run(ctx, make_graph(), vertex_dtype))


def test_pagerank_float32_and_float64_agree_on_a_large_graph(ctx):
    host = erdos_renyi(seed=6, vertices=20_000, edges=100_000)
    narrow = PAGERANK.scores(PAGERANK.run(ctx, host, np.int32, np.float32))
    wide = PAGERANK.scores(PAGERANK.run(ctx, host, np.int32, np.float64))
    assert max(abs(narrow[v] - wide[v]) for v in wide) <= PAGERANK.atol[np.float32]


def test_a_graph_with_more_than_a_million_edges_round_trips(ctx):
    host = erdos_renyi(seed=8, vertices=200_000, edges=1_500_000)
    graph, _ = build_graph(ctx, host, np.int32, None, False)
    assert graph.number_of_edges() == host.num_edges
    assert graph.number_of_vertices() == len(host.vertices)
    vertices, distances, _ = cg.bfs(
        graph, cg.prepare_vertices(graph, [int(host.sources[0])])
    )
    assert len(to_host(vertices)) == len(host.vertices) == len(to_host(distances))
