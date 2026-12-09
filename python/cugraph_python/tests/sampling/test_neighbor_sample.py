# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Neighbor sampling semantics.

tests/contract checks the exhaustive case (fan-out above every degree) against an oracle. These
tests cover what the oracle cannot: sampling that actually chooses, multiple hops, labels,
temporal windows, and parameter handling.
"""

import collections

import pytest

import numpy as np

from graphs import HostGraph
from registry import build_graph
from testing_utils import device_array, to_host

cg = pytest.importorskip("cugraph_python")

# 0 fans out to 1..4; 1 and 2 both lead to 5; 5 leads to 6. Vertices 3, 4 and 6 are dead ends.
FAN = HostGraph.from_edges(
    "fan", [(0, 1), (0, 2), (0, 3), (0, 4), (1, 5), (2, 5), (5, 6)]
)
OUT_OF_ZERO = {(0, 1), (0, 2), (0, 3), (0, 4)}
WITHOUT = cg.SamplingOptions(return_hops=True, with_replacement=False)
WITH = cg.SamplingOptions(return_hops=True, with_replacement=True)


def _graph(ctx, host=FAN, weight_dtype=None):
    return build_graph(ctx, host, np.int32, weight_dtype, False)


def _sample(ctx, *, seed=1, graph=None, **options):
    graph, properties = graph or _graph(ctx)
    options.setdefault("sampling_options", WITHOUT)
    options.setdefault("starting_vertices", [0])
    result = cg.neighbor_sample(
        graph, cg.RngState(seed), edge_properties=properties, **options
    )
    sources, destinations, hops, sampled, offsets = result
    rows = list(
        zip(
            to_host(sources).tolist(),
            to_host(destinations).tolist(),
            to_host(hops).tolist(),
        )
    )
    return rows, sampled, None if offsets is None else to_host(offsets).tolist()


def test_a_two_hop_sample_labels_each_edge_with_its_hop(ctx):
    rows, _, offsets = _sample(ctx, fan_out=[10, 10])
    assert offsets is None
    assert collections.Counter(rows) == collections.Counter(
        [(0, 1, 0), (0, 2, 0), (0, 3, 0), (0, 4, 0), (1, 5, 1), (2, 5, 1)]
    )


def test_each_hop_starts_from_the_previous_hops_destinations(ctx):
    rows, _, _ = _sample(ctx, fan_out=[2, 2, 2], starting_vertices=[0], seed=3)
    reached = {0}
    for hop in range(3):
        sources = {s for s, _, h in rows if h == hop}
        assert sources <= reached
        reached = {d for _, d, h in rows if h == hop}


def test_a_hop_with_a_limit_below_the_degree_picks_distinct_edges(ctx):
    for fan_out in (1, 2, 3):
        rows, _, _ = _sample(ctx, fan_out=[fan_out])
        edges = [(s, d) for s, d, _ in rows]
        assert len(edges) == fan_out
        assert len(set(edges)) == fan_out
        assert set(edges) <= OUT_OF_ZERO


def test_sampling_with_replacement_returns_exactly_the_requested_number_of_edges(ctx):
    rows, _, _ = _sample(ctx, fan_out=[25], sampling_options=WITH)
    assert len(rows) == 25
    assert {(s, d) for s, d, _ in rows} <= OUT_OF_ZERO
    assert (
        len({d for _, d, _ in rows}) > 1
    )  # 4**-24 chance of drawing one neighbor every time


def test_a_vertex_without_out_edges_yields_an_empty_sample(ctx):
    rows, _, _ = _sample(ctx, starting_vertices=[6], fan_out=[5, 5])
    assert rows == []


def test_each_repeated_starting_vertex_is_sampled_independently(ctx):
    rows, _, _ = _sample(ctx, starting_vertices=[0, 0], fan_out=[10])
    assert collections.Counter((s, d) for s, d, _ in rows) == collections.Counter(
        {edge: 2 for edge in OUT_OF_ZERO}
    )


# ---- Labels ------------------------------------------------------------------------------


def test_labels_partition_the_result_by_offsets_indexed_by_label(ctx):
    rows, _, offsets = _sample(
        ctx, starting_vertices=[0, 1], starting_vertex_labels=[0, 1], fan_out=[10, 10]
    )
    assert offsets[0] == 0 and offsets[-1] == len(rows) and len(offsets) == 3
    for_label = {
        label: collections.Counter(rows[offsets[label] : offsets[label + 1]])
        for label in (0, 1)
    }
    assert for_label[0] == collections.Counter(
        [(0, 1, 0), (0, 2, 0), (0, 3, 0), (0, 4, 0), (1, 5, 1), (2, 5, 1)]
    )
    assert for_label[1] == collections.Counter([(1, 5, 0), (5, 6, 1)])


def test_starting_vertices_that_share_a_label_share_a_slice(ctx):
    rows, _, offsets = _sample(
        ctx, starting_vertices=[0, 1], starting_vertex_labels=[5, 5], fan_out=[10]
    )
    assert offsets[5] == 0 and offsets[6] == len(rows) == 5
    assert all(offsets[label] == offsets[label + 1] for label in range(5))


def test_labels_do_not_change_which_edges_are_sampled(ctx):
    plain, _, _ = _sample(ctx, starting_vertices=[0, 1], fan_out=[10, 10])
    labeled, _, _ = _sample(
        ctx, starting_vertices=[0, 1], starting_vertex_labels=[3, 4], fan_out=[10, 10]
    )
    assert collections.Counter(plain) == collections.Counter(labeled)


# ---- Edge properties ---------------------------------------------------------------------


def test_sampled_properties_travel_with_their_edges(ctx):
    host = HostGraph("w", FAN.sources, FAN.destinations, np.arange(1.0, 8.0))
    graph = _graph(ctx, host, np.float32)
    rows, sampled, _ = _sample(ctx, graph=graph, fan_out=[10, 10])
    values = dict(
        zip(zip(host.sources.tolist(), host.destinations.tolist()), host.weights)
    )
    assert len(sampled) == 1
    for (s, d, _), value in zip(rows, to_host(sampled[0]).tolist()):
        assert value == values[(s, d)]


def test_a_uniform_sample_with_properties_matches_the_documented_example(ctx):
    host = HostGraph(
        "w", np.array([10, 10, 20]), np.array([20, 30, 40]), np.array([1.0, 9, 4])
    )
    graph = _graph(ctx, host, np.float32)
    rng = cg.RngState(0)
    sources, destinations, hops, sampled, offsets = cg.neighbor_sample(
        graph[0],
        rng,
        starting_vertices=[10],
        fan_out=[2, 1],
        edge_properties=graph[1],
        sampling_options=WITHOUT,
    )
    assert rng.seed == 0 and rng.base_subsequence > 0
    assert offsets is None
    assert set(
        zip(
            to_host(sources).tolist(),
            to_host(destinations).tolist(),
            to_host(hops).tolist(),
            to_host(sampled[0]).tolist(),
        )
    ) == {(10, 20, 0, 1.0), (10, 30, 0, 9.0), (20, 40, 1, 4.0)}


# ---- Temporal sampling -------------------------------------------------------------------


def test_temporal_sampling_keeps_only_edges_later_than_the_walk_so_far(ctx):
    # 20 is reached at time 5, so 20 -> 40 (time 4) is too early and 20 -> 50 (time 9) remains.
    # 30 is reached at time 1, so 30 -> 60 (time 2) remains and 30 -> 70 (time 0) is too early.
    # properties[0] is the start time and properties[1] is a weight carried with the edge.
    coo = cg.copy_from_arrays(
        ctx,
        device_array([10, 10, 20, 20, 30, 30], np.int32),
        device_array([20, 30, 40, 50, 60, 70], np.int32),
        edge_properties=[
            device_array([5, 1, 4, 9, 2, 0], np.int32),
            device_array([10.0, 20, 30, 40, 50, 60], np.float32),
        ],
    )
    graph, properties = cg.create_graph(coo)
    sources, destinations, hops, sampled, offsets = cg.neighbor_sample(
        graph,
        cg.RngState(0),
        edge_start_times=properties[0],
        starting_vertices=[10],
        starting_vertex_start_times=[0],
        fan_out=[2, 2],
        edge_properties=properties,
        sampling_options=cg.SamplingOptions(
            return_hops=True,
            with_replacement=False,
            disjoint_sampling=True,
            temporal_sampling_comparison="strictly_increasing",
        ),
    )
    assert offsets is None and len(sampled) == 2
    assert set(
        zip(
            to_host(sources).tolist(),
            to_host(destinations).tolist(),
            to_host(hops).tolist(),
            to_host(sampled[0]).tolist(),
            to_host(sampled[1]).tolist(),
        )
    ) == {
        (10, 20, 0, 5, 10.0),
        (10, 30, 0, 1, 20.0),
        (20, 50, 1, 9, 40.0),
        (30, 60, 1, 2, 50.0),
    }


def test_temporal_sampling_requires_edge_start_times(ctx):
    graph, _ = _graph(ctx)
    with pytest.raises(ValueError, match="start_times"):
        cg.neighbor_sample(
            graph,
            cg.RngState(0),
            starting_vertices=[0],
            fan_out=[1],
            sampling_options=cg.SamplingOptions(
                temporal_sampling_comparison="strictly_increasing",
                disjoint_sampling=True,
            ),
        )


def _temporal_options(selection):
    return cg.SamplingOptions(
        with_replacement=False,
        disjoint_sampling=True,
        temporal_sampling_comparison="strictly_increasing",
        neighbor_selection=selection,
    )


def test_last_neighbor_selection_takes_the_latest_edges_whatever_the_seed(ctx):
    # Vertex 0 has five out-edges to 1..5 with times 10, 50, 30, 20, 40.
    coo = cg.copy_from_arrays(
        ctx,
        device_array([0] * 5, np.int32),
        device_array([1, 2, 3, 4, 5], np.int32),
        edge_properties=[device_array([10, 50, 30, 20, 40], np.int32)],
    )
    graph, properties = cg.create_graph(coo)
    for seed in (1, 2, 3):
        _, destinations, _, _, _ = cg.neighbor_sample(
            graph,
            cg.RngState(seed),
            edge_start_times=properties[0],
            starting_vertices=[0],
            starting_vertex_start_times=[0],
            fan_out=[2],
            sampling_options=_temporal_options("last"),
        )
        assert sorted(to_host(destinations).tolist()) == [2, 5]  # times 50 and 40
