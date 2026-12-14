# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Breadth-first search semantics, checked by hand on small graphs.

Correctness over many graphs, dtypes and ID patterns is covered by tests/contract against an
independent oracle. These tests state the documented behavior in cases small enough to verify by
eye: the sentinels, directedness, and how starting vertices combine.
"""

import pytest

import numpy as np

from graphs import HostGraph
from registry import build_graph
from testing_utils import to_host

cg = pytest.importorskip("cugraph_python")

INT32_MAX = np.iinfo(np.int32).max

# 0 fans out to 1..4; 1 and 2 both lead to 5; 5 leads to 6. Vertices 3, 4 and 6 are dead ends.
FAN = HostGraph.from_edges(
    "fan", [(0, 1), (0, 2), (0, 3), (0, 4), (1, 5), (2, 5), (5, 6)]
)


def _bfs(ctx, host, starts, predecessors=True, vertex_dtype=np.int32):
    graph, _ = build_graph(ctx, host, vertex_dtype, None, False)
    vertices, distances, preds = cg.bfs(
        graph, cg.prepare_vertices(graph, starts), compute_predecessors=predecessors
    )
    vertices, distances = to_host(vertices).tolist(), to_host(distances).tolist()
    if preds is None:
        return dict(zip(vertices, distances)), None
    return dict(zip(vertices, distances)), dict(zip(vertices, to_host(preds).tolist()))


def test_distances_and_predecessors_on_a_small_graph(ctx):
    host = HostGraph.from_edges("small", [(10, 20), (20, 30), (10, 40)])
    distances, predecessors = _bfs(ctx, host, [10])
    assert distances == {10: 0, 20: 1, 30: 2, 40: 1}
    assert predecessors == {10: -1, 20: 10, 30: 20, 40: 10}


def test_edges_are_followed_in_their_direction_only(ctx):
    distances, _ = _bfs(ctx, FAN, [5])
    assert distances == {
        0: INT32_MAX,
        1: INT32_MAX,
        2: INT32_MAX,
        3: INT32_MAX,
        4: INT32_MAX,
        5: 0,
        6: 1,
    }


def test_unreached_vertices_are_reported_with_the_sentinel_and_no_predecessor(ctx):
    distances, predecessors = _bfs(ctx, FAN, [6])
    assert distances[6] == 0
    assert all(d == INT32_MAX for v, d in distances.items() if v != 6)
    assert all(p == -1 for p in predecessors.values())


def test_predecessors_are_omitted_unless_requested(ctx):
    _, predecessors = _bfs(ctx, FAN, [0], predecessors=False)
    assert predecessors is None


def test_the_sentinel_is_the_maximum_of_the_vertex_type(ctx):
    distances, _ = _bfs(ctx, FAN, [6], vertex_dtype=np.int64)
    assert distances[0] == np.iinfo(np.int64).max


def test_several_starts_give_the_distance_to_the_nearest(ctx):
    distances, predecessors = _bfs(ctx, FAN, [1, 2])
    assert distances == {
        0: INT32_MAX,
        1: 0,
        2: 0,
        3: INT32_MAX,
        4: INT32_MAX,
        5: 1,
        6: 2,
    }
    assert predecessors[5] in {1, 2}
    assert predecessors[6] == 5


def test_a_repeated_start_is_the_same_as_one_start(ctx):
    assert _bfs(ctx, FAN, [1, 1]) == _bfs(ctx, FAN, [1])


def test_prepared_starts_can_be_reused(ctx):
    graph, _ = build_graph(ctx, FAN, np.int32, None, False)
    starts = cg.prepare_vertices(graph, [0])
    first = to_host(cg.bfs(graph, starts)[1]).tolist()
    second = to_host(cg.bfs(graph, starts)[1]).tolist()
    assert first == second


def test_weights_do_not_change_the_hop_count(ctx):
    weighted = HostGraph(
        "w", FAN.sources, FAN.destinations, np.array([9, 1, 1, 1, 1, 1, 1.0])
    )
    graph, _ = build_graph(ctx, weighted, np.int32, np.float64, False)
    vertices, distances, _ = cg.bfs(graph, cg.prepare_vertices(graph, [0]))
    assert dict(zip(to_host(vertices).tolist(), to_host(distances).tolist()))[5] == 2
