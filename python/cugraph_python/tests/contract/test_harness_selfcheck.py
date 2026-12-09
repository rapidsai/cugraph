# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The verifiers must reject wrong answers.

A contract suite that cannot fail proves nothing. Each case takes a correct outcome, corrupts it
the way a real binding bug would (misaligned columns, unrenumbered IDs, swapped endpoints,
ignored weights), and requires the registry's verifier to notice.
"""

import pytest

import numpy as np

import networkx as nx

import oracles
from graphs import HostGraph, erdos_renyi
from registry import BFS, LEIDEN, NEIGHBOR_SAMPLE, PAGERANK

GRAPH = erdos_renyi(seed=11)


def _swap_first_two(outcome, key):
    column = outcome.arrays[key].copy()
    column[[0, 1]] = column[[1, 0]]
    outcome.arrays[key] = column


def _bump(outcome, key, index, amount):
    column = outcome.arrays[key].copy()
    column[index] += amount
    outcome.arrays[key] = column


def _ignore_weights(ctx):
    def corrupt(outcome):
        unweighted = PAGERANK.run(ctx, GRAPH, np.int32, None)
        outcome.arrays["vertices"] = unweighted.arrays["vertices"]
        outcome.arrays["scores"] = unweighted.arrays["scores"].astype(np.float64)

    return corrupt


def _set_clusters(outcome, clusters):
    outcome.arrays["clusters"] = np.asarray(
        clusters, dtype=outcome.arrays["clusters"].dtype
    )


def _merge_two_clusters(outcome):
    clusters = outcome.arrays["clusters"].copy()
    clusters[clusters == 1] = 0
    clusters[clusters > 1] -= 1  # still dense, but the reported modularity is now stale
    _set_clusters(outcome, clusters)


def _swap_clusters_of_two_vertices(outcome):
    clusters = outcome.arrays["clusters"].copy()
    first = 0
    second = int(np.flatnonzero(clusters != clusters[first])[0])
    clusters[[first, second]] = clusters[[second, first]]
    _set_clusters(outcome, clusters)


def _drop_a_vertex(outcome):
    for key in ("vertices", "clusters"):
        outcome.arrays[key] = outcome.arrays[key][1:]


def _drop_first_edge(outcome):
    for key in ("sources", "destinations", "hops"):
        outcome.arrays[key] = outcome.arrays[key][1:]


def _swap_endpoints(outcome):
    sources, destinations = outcome.arrays["sources"], outcome.arrays["destinations"]
    outcome.arrays["sources"], outcome.arrays["destinations"] = destinations, sources


CASES = [
    (BFS, None, lambda o, c: _bump(o, "distances", 3, 1), "bfs_distance_off_by_one"),
    (
        BFS,
        None,
        lambda o, c: _swap_first_two(o, "distances"),
        "bfs_distances_misaligned",
    ),
    (BFS, None, lambda o, c: _bump(o, "predecessors", 4, 7), "bfs_predecessor_wrong"),
    (
        BFS,
        None,
        lambda o, c: o.arrays.update(vertices=o.arrays["vertices"] + 1),
        "bfs_ids_shifted",
    ),
    (
        PAGERANK,
        None,
        lambda o, c: _swap_first_two(o, "scores"),
        "pagerank_scores_misaligned",
    ),
    (
        PAGERANK,
        None,
        lambda o, c: _bump(o, "scores", 5, 1e-3),
        "pagerank_one_score_perturbed",
    ),
    (
        PAGERANK,
        np.float64,
        lambda o, c: _ignore_weights(c)(o),
        "pagerank_weights_ignored",
    ),
    (
        LEIDEN,
        None,
        lambda o, c: _set_clusters(o, o.arrays["clusters"] + 1),
        "leiden_labels_not_dense",
    ),
    (LEIDEN, None, lambda o, c: _merge_two_clusters(o), "leiden_clusters_merged"),
    (
        LEIDEN,
        None,
        lambda o, c: _swap_clusters_of_two_vertices(o),
        "leiden_two_vertices_swapped",
    ),
    (
        LEIDEN,
        None,
        lambda o, c: o.extra.update(modularity=o.extra["modularity"] + 0.01),
        "leiden_modularity_misreported",
    ),
    (LEIDEN, None, lambda o, c: _drop_a_vertex(o), "leiden_vertex_dropped"),
    (
        LEIDEN,
        None,
        lambda o, c: o.extra.update(levels=0),
        "leiden_zero_levels",
    ),
    (
        LEIDEN,
        np.float64,
        lambda o, c: _set_clusters(o, np.zeros_like(o.arrays["clusters"])),
        "leiden_everything_in_one_cluster",
    ),
    (NEIGHBOR_SAMPLE, None, lambda o, c: _drop_first_edge(o), "sample_drops_an_edge"),
    (NEIGHBOR_SAMPLE, None, lambda o, c: _swap_endpoints(o), "sample_swaps_endpoints"),
    (
        NEIGHBOR_SAMPLE,
        np.float32,
        lambda o, c: o.arrays["sampled"].__setitem__(
            0, np.roll(o.arrays["sampled"][0], 1)
        ),
        "sample_property_misaligned",
    ),
]


@pytest.mark.parametrize(
    ("algo", "weight_dtype", "corrupt"),
    [pytest.param(a, w, c, id=name) for a, w, c, name in CASES],
)
def test_verifier_rejects_a_corrupted_outcome(ctx, algo, weight_dtype, corrupt):
    outcome = algo.run(ctx, GRAPH, np.int32, weight_dtype)
    algo.verify(outcome)  # the uncorrupted outcome passes
    corrupt(outcome, ctx)
    with pytest.raises(AssertionError):
        algo.verify(outcome)


def test_leiden_verifier_rejects_a_clustering_worse_than_singletons(ctx):
    """Two sides of K4,4 as clusters, with the modularity honestly reported as -0.5."""
    left, right = range(4), range(4, 8)
    host = HostGraph.from_edges(
        "k44", [(a, b) for a in left for b in right]
    ).symmetrized()
    outcome = LEIDEN.run(ctx, host, np.int32)
    LEIDEN.verify(outcome)
    sides = {v: int(v >= 4) for v in range(8)}
    honest = oracles.modularity(host, sides)
    assert honest == pytest.approx(-0.5)
    outcome.arrays["vertices"] = np.arange(8, dtype=np.int32)
    _set_clusters(outcome, [sides[v] for v in range(8)])
    outcome.extra["modularity"] = honest
    with pytest.raises(AssertionError, match="worse than putting every vertex alone"):
        LEIDEN.verify(outcome)


def test_the_disconnected_cluster_oracle_sees_a_disconnected_cluster():
    two_triangles = HostGraph.from_edges(
        "triangles", [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)]
    ).symmetrized()
    assert oracles.disconnected_clusters(two_triangles, dict.fromkeys(range(6), 0)) == [
        0
    ]
    assert (
        oracles.disconnected_clusters(
            two_triangles,
            {**dict.fromkeys(range(3), 0), **dict.fromkeys(range(3, 6), 1)},
        )
        == []
    )


@pytest.mark.parametrize("resolution", [1.0, 2.0])
def test_the_modularity_oracle_agrees_with_networkx(resolution):
    """networkx counts each undirected edge once with weight A_uv, which is our convention."""
    host = (
        HostGraph.from_edges(
            "weighted", [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 5), (5, 3), (0, 5)]
        )
        .with_weights()
        .symmetrized()
    )
    clusters = {0: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1}
    graph = nx.Graph()
    for u, v, w in zip(
        host.sources.tolist(), host.destinations.tolist(), host.weights.tolist()
    ):
        if u < v:
            graph.add_edge(u, v, weight=w)
    expected = nx.community.modularity(
        graph, [{0, 1, 2}, {3, 4, 5}], weight="weight", resolution=resolution
    )
    got = oracles.modularity(host, clusters, resolution, weighted=True)
    assert got == pytest.approx(expected, abs=1e-12)
