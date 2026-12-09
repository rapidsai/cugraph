# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Leiden semantics: structure it must find, invariances it must respect, parameters it exposes.

tests/contract runs Leiden through every binding check (types, IDs, shapes, lifetimes) and checks
that each result is a self-consistent clustering. These tests ask whether the clustering is a good
one, using graphs whose community structure is known, and pin the conventions: weights, parallel
edges, resolution, levels, and the random state.

Graphs here are symmetric edge lists, which is the form Leiden requires.
"""

import dataclasses

import pytest

import numpy as np

import oracles
from graphs import (
    HostGraph,
    family,
    planted_partition,
    power_law,
    ring_of_cliques,
)
from registry import _partition, build_graph
from testing_utils import to_host

cg = pytest.importorskip("cugraph_python")


def _leiden(
    ctx,
    host,
    weight_dtype=None,
    seed=0,
    vertex_dtype=np.int32,
    **options,
):
    """Run Leiden. Returns ({vertex: cluster}, levels, modularity)."""
    graph, properties = build_graph(
        ctx, host, vertex_dtype, weight_dtype, False, is_symmetric=True
    )
    weights = None if weight_dtype is None else properties[0]
    vertices, clusters, levels, modularity = cg.leiden(
        graph, cg.RngState(seed), weights, **options
    )
    return (
        dict(zip(to_host(vertices).tolist(), to_host(clusters).tolist())),
        levels,
        modularity,
    )


def _symmetric(edges, weights=None, name="g"):
    """A symmetric HostGraph from one listing of each undirected edge."""
    sources = np.array([s for s, _ in edges] + [d for _, d in edges if True])
    destinations = np.array([d for _, d in edges] + [s for s, _ in edges])
    both = None if weights is None else np.array(list(weights) * 2, dtype=np.float64)
    return HostGraph(name, sources, destinations, both)


def _clique(vertices):
    return [(a, b) for i, a in enumerate(vertices) for b in vertices[i + 1 :]]


def _groups(clusters):
    return _partition(clusters)


KARATE = family("karate")


# ---- Structure it must find ---------------------------------------------------------------


def test_two_disjoint_cliques_are_two_clusters(ctx):
    host = _symmetric(_clique(list(range(5))) + _clique(list(range(10, 15))))
    clusters, _, modularity = _leiden(ctx, host)
    assert _groups(clusters) == {frozenset(range(5)), frozenset(range(10, 15))}
    assert modularity == pytest.approx(
        0.5, abs=1e-6
    )  # two equal, fully separate halves


def test_a_complete_graph_is_one_cluster(ctx):
    clusters, _, modularity = _leiden(ctx, _symmetric(_clique(list(range(8)))))
    assert len(set(clusters.values())) == 1
    assert modularity == pytest.approx(0.0, abs=1e-6)


def test_each_clique_of_a_ring_is_a_cluster(ctx):
    host = ring_of_cliques(cliques=8, size=6)
    truth = {v: v // 6 for v in host.vertices.tolist()}
    clusters, _, modularity = _leiden(ctx, host)
    assert _groups(clusters) == _groups(truth)
    assert modularity == pytest.approx(oracles.modularity(host, truth), abs=1e-5)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a_planted_partition_is_recovered(ctx, seed):
    host = planted_partition(seed, blocks=4, size=40)
    truth = {v: v // 40 for v in host.vertices.tolist()}
    clusters, _, _ = _leiden(ctx, host)
    assert _groups(clusters) == _groups(truth)


def test_the_karate_club_has_the_known_community_structure(ctx):
    # The best modularity known for this network is 0.4198, with four communities.
    clusters, _, modularity = _leiden(ctx, KARATE)
    assert 3 <= len(set(clusters.values())) <= 5
    assert modularity >= 0.41


@pytest.mark.parametrize(
    "host",
    [
        pytest.param(KARATE, id="karate"),
        pytest.param(power_law(1), id="power_law_1"),
        pytest.param(power_law(2), id="power_law_2"),
        pytest.param(ring_of_cliques(), id="ring_of_cliques"),
    ],
)
def test_quality_is_competitive_with_networkx_louvain(ctx, host):
    _, _, modularity = _leiden(ctx, host)
    assert modularity >= oracles.louvain_modularity(host) - 0.02


def test_clusters_never_span_connected_components(ctx):
    first, second = power_law(1), family("grid")
    shift = 10_000
    host = HostGraph(
        "two_components",
        np.concatenate([first.sources, second.sources + shift]),
        np.concatenate([first.destinations, second.destinations + shift]),
    )
    clusters, _, _ = _leiden(ctx, host)
    for members in _groups(clusters):
        assert len({v >= shift for v in members}) == 1


def test_a_vertex_with_only_a_self_loop_is_its_own_cluster(ctx):
    clusters, levels, modularity = _leiden(ctx, HostGraph.from_edges("loop", [(7, 7)]))
    assert clusters == {7: 0}
    assert levels == 1
    assert modularity == pytest.approx(0.0, abs=1e-6)


# ---- Weights ------------------------------------------------------------------------------

CYCLE = [(0, 1), (1, 2), (2, 3), (3, 0)]


@pytest.mark.parametrize(
    "weight_dtype", [np.float32, np.float64], ids=lambda d: np.dtype(d).name
)
def test_weights_decide_which_neighbors_group_together(ctx, weight_dtype):
    # A 4-cycle is symmetric, so only the weights can break the tie between its two halvings.
    around_01_and_23 = _symmetric(CYCLE, [10, 1, 10, 1])
    around_12_and_30 = _symmetric(CYCLE, [1, 10, 1, 10])
    first, _, _ = _leiden(ctx, around_01_and_23, weight_dtype)
    second, _, _ = _leiden(ctx, around_12_and_30, weight_dtype)
    assert _groups(first) == {frozenset({0, 1}), frozenset({2, 3})}
    assert _groups(second) == {frozenset({1, 2}), frozenset({3, 0})}


def test_all_equal_weights_match_the_unweighted_result(ctx):
    ones = dataclasses.replace(KARATE, weights=np.ones(KARATE.num_edges))
    unweighted, _, q_unweighted = _leiden(ctx, KARATE)
    weighted, _, q_weighted = _leiden(ctx, ones, np.float32)
    assert _groups(weighted) == _groups(unweighted)
    assert q_weighted == pytest.approx(q_unweighted, abs=1e-6)


def test_scaling_every_weight_changes_nothing(ctx):
    base = KARATE.with_weights()
    scaled = dataclasses.replace(base, weights=base.weights * 1000)
    first, _, q_first = _leiden(ctx, base, np.float64)
    second, _, q_second = _leiden(ctx, scaled, np.float64)
    assert _groups(second) == _groups(first)
    assert q_second == pytest.approx(q_first, abs=1e-9)


@pytest.mark.parametrize(
    "weight_dtype", [np.float32, np.float64], ids=lambda d: np.dtype(d).name
)
def test_parallel_edges_add_their_weights(ctx, weight_dtype):
    # The edge 0-1 once with weight 2, or twice with weight 1.
    merged = _symmetric([(0, 1), (1, 2), (2, 3), (3, 0)], [2, 1, 5, 1])
    split = _symmetric([(0, 1), (0, 1), (1, 2), (2, 3), (3, 0)], [1, 1, 1, 5, 1])
    one, _, q_one = _leiden(ctx, merged, weight_dtype)
    two, _, q_two = _leiden(ctx, split, weight_dtype)
    assert _groups(one) == _groups(two)
    assert q_one == pytest.approx(q_two, abs=1e-6)


def test_float32_and_float64_weights_agree_on_a_clear_structure(ctx):
    host = ring_of_cliques().with_weights()
    narrow, _, _ = _leiden(ctx, host, np.float32)
    wide, _, _ = _leiden(ctx, host, np.float64)
    assert _groups(narrow) == _groups(wide)


# ---- Parameters ---------------------------------------------------------------------------


def test_higher_resolution_never_gives_fewer_clusters(ctx):
    counts = [
        len(set(_leiden(ctx, KARATE, resolution=r)[0].values()))
        for r in (0.1, 1.0, 5.0, 50.0)
    ]
    assert counts == sorted(counts)
    assert counts[0] == 1  # a low enough resolution merges everything
    assert counts[-1] == len(
        KARATE.vertices
    )  # a high enough one separates every vertex


@pytest.mark.parametrize("resolution", [0.1, 1.0, 5.0])
def test_modularity_is_reported_at_the_resolution_used(ctx, resolution):
    clusters, _, modularity = _leiden(ctx, KARATE, resolution=resolution)
    assert modularity == pytest.approx(
        oracles.modularity(KARATE, clusters, resolution), abs=1e-5
    )


def test_a_low_resolution_merges_a_ring_of_cliques_and_a_high_one_splits_it(ctx):
    host = ring_of_cliques(cliques=8, size=6)
    low, _, _ = _leiden(ctx, host, resolution=0.01)
    high, _, _ = _leiden(ctx, host, resolution=100.0)
    assert len(set(low.values())) == 1
    assert len(set(high.values())) == len(host.vertices)


def test_stopping_after_one_level_reports_one_level_and_a_coarser_result(ctx):
    full, levels, q_full = _leiden(ctx, KARATE)
    first, one_level, q_first = _leiden(ctx, KARATE, max_level=1)
    assert levels > 1
    assert one_level == 1
    assert len(set(first.values())) > len(set(full.values()))
    assert q_first <= q_full


def test_levels_never_exceed_the_limit(ctx):
    for limit in (1, 2, 3):
        _, levels, _ = _leiden(ctx, KARATE, max_level=limit)
        assert 1 <= levels <= limit


# ---- Random state -------------------------------------------------------------------------


def test_the_rng_state_advances_and_keeps_its_seed(ctx):
    graph, _ = build_graph(ctx, KARATE, np.int32, None, False, is_symmetric=True)
    rng = cg.RngState(5)
    cg.leiden(graph, rng)
    after_first = rng.base_subsequence
    cg.leiden(graph, rng)
    assert rng.seed == 5
    assert 0 < after_first < rng.base_subsequence


def test_one_seed_gives_one_clustering_and_a_replayed_state_repeats_a_sequence(ctx):
    host = power_law(1, vertices=1000).symmetrized()
    graph, _ = build_graph(ctx, host, np.int32, None, False, is_symmetric=True)

    def partition(result):
        return _groups(
            dict(zip(to_host(result[0]).tolist(), to_host(result[1]).tolist()))
        )

    first, second = cg.RngState(9), cg.RngState(9)
    assert [partition(cg.leiden(graph, first)) for _ in range(3)] == [
        partition(cg.leiden(graph, second)) for _ in range(3)
    ]


def test_different_seeds_can_give_different_clusterings_on_a_large_graph(ctx):
    host = power_law(1, vertices=3000)
    found = {frozenset(_groups(_leiden(ctx, host, seed=s)[0])) for s in range(6)}
    assert len(found) > 1
