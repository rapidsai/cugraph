# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reproducibility: same inputs and seed, same results; RngState carries state across calls."""

import pytest

import numpy as np

from graphs import HostGraph, erdos_renyi
from registry import ALGOS, build_graph
from testing_utils import to_host

cg = pytest.importorskip("cugraph_python")

# Vertex 0 has 60 out-edges, so a fan-out of 5 must choose.
HUB = HostGraph.from_edges(
    "hub", [(0, i) for i in range(1, 61)] + [(i, 0) for i in range(1, 61)]
)


def _sample(graph, properties, rng, **options):
    sources, destinations, *_ = cg.neighbor_sample(
        graph,
        rng,
        starting_vertices=[0],
        fan_out=[5],
        edge_properties=properties,
        sampling_options=cg.SamplingOptions(with_replacement=False),
        **options,
    )
    return to_host(sources).tolist(), to_host(destinations).tolist()


@pytest.fixture
def hub(ctx):
    return build_graph(ctx, HUB, np.int32, None, False)


@pytest.mark.parametrize("algo", ALGOS, ids=repr)
def test_repeated_runs_agree(ctx, algo):
    host = erdos_renyi(9)
    first = algo.canonical(algo.run(ctx, host, np.int32, np.float32))
    second = algo.canonical(algo.run(ctx, host, np.int32, np.float32))
    algo.same_result(first, second, np.float32)


def test_the_same_seed_gives_the_same_sample(hub):
    graph, properties = hub
    assert _sample(graph, properties, cg.RngState(42)) == _sample(
        graph, properties, cg.RngState(42)
    )


def test_different_seeds_give_different_samples(hub):
    graph, properties = hub
    samples = {
        tuple(_sample(graph, properties, cg.RngState(seed))[1]) for seed in range(10)
    }
    assert len(samples) > 1


def test_an_rng_state_continues_its_stream_across_calls(hub):
    graph, properties = hub
    rng = cg.RngState(7)
    first = _sample(graph, properties, rng)
    after_first = rng.base_subsequence
    second = _sample(graph, properties, rng)
    after_second = rng.base_subsequence

    assert rng.seed == 7
    assert 0 < after_first < after_second
    assert first != second  # 1 in C(60, 5) of being equal by chance

    replay = cg.RngState(7)
    assert _sample(graph, properties, replay) == first
    assert _sample(graph, properties, replay) == second
