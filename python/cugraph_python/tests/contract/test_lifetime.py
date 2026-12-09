# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ownership and lifetime.

The library moves ownership across the Python/C++ boundary: a COO is consumed by graph
construction, results are exported as DLPack arrays that own their buffers, edge properties keep
the context alive. These tests check that objects can be released in any order without
invalidating results, that consumed objects cannot be reused, and that nothing leaks.
"""

import gc
import itertools

import pytest

import numpy as np

from graphs import ZOO, erdos_renyi
from registry import ALGOS, BFS, bfs_outcome, build_graph
from testing_utils import device_array, to_host

cp = pytest.importorskip("cupy")
rmm = pytest.importorskip("rmm")
cg = pytest.importorskip("cugraph_python")


# ---- Consumption -------------------------------------------------------------------------


def test_a_consumed_coo_rejects_second_use(ctx):
    coo = cg.make_cycle_coo(ctx, size=8)
    cg.create_graph(coo)
    assert coo.consumed
    with pytest.raises(RuntimeError):
        cg.create_graph(coo)


def test_a_consumed_coo_is_consumed_for_every_alias(ctx):
    coo = cg.make_cycle_coo(ctx, size=8)
    alias = coo
    cg.create_graph(coo)
    assert alias.consumed


# ---- Release order -----------------------------------------------------------------------

ORDERS = list(itertools.permutations(["graph", "properties", "ctx"]))


@pytest.mark.parametrize("algo", ALGOS, ids=repr)
@pytest.mark.parametrize("order", ORDERS, ids=lambda o: "-".join(o))
def test_results_stay_valid_whatever_order_owners_are_released(algo, order):
    ctx = cg.Context()
    outcome = algo.run(ctx, erdos_renyi(3), np.int32, np.float32)
    held = {**outcome.extra.pop("owners"), "ctx": ctx}
    device = outcome.extra["device"]
    expected = [to_host(array) for array in device]
    del ctx

    for name in order:
        del held[name]
        gc.collect()

    for array, want in zip(device, expected):
        assert np.array_equal(to_host(array), want)


def test_results_can_be_exported_repeatedly(ctx):
    outcome = BFS.run(ctx, ZOO["path"], np.int32)
    device = outcome.extra["device"]
    first = [to_host(array) for array in device]
    second = [to_host(array) for array in device]
    assert all(np.array_equal(a, b) for a, b in zip(first, second))


def test_an_exported_array_outlives_the_library_object_that_produced_it():
    ctx = cg.Context()
    outcome = BFS.run(ctx, ZOO["path"], np.int32)
    exported = cp.from_dlpack(outcome.extra["device"][0])
    expected = sorted(outcome.arrays["vertices"].tolist())
    del outcome, ctx
    gc.collect()
    assert sorted(cp.asnumpy(exported).tolist()) == expected


def test_a_coo_outlives_the_context_variable():
    host = ZOO["path"]
    own = cg.Context()
    coo = cg.copy_from_arrays(
        own,
        device_array(host.sources, np.int32),
        device_array(host.destinations, np.int32),
    )
    del own
    gc.collect()
    graph, _ = cg.create_graph(coo)
    BFS.verify(bfs_outcome(graph, host))


def test_a_graph_outlives_the_context_variable():
    host = ZOO["path"]
    own = cg.Context()
    graph, _ = build_graph(own, host, np.int32, None, False)
    del own
    gc.collect()
    BFS.verify(bfs_outcome(graph, host))


def test_prepared_vertices_outlive_their_graph():
    own = cg.Context()
    graph, _ = build_graph(own, ZOO["path"], np.int32, None, False)
    starts = cg.prepare_vertices(graph, [0])
    del graph, own
    gc.collect()
    assert starts.number_of_vertices() == 1


def test_an_edge_property_keeps_the_context_and_buffers_alive():
    own = cg.Context()
    host = ZOO["cycle"].with_weights()
    graph, properties = build_graph(own, host, np.int32, np.float32, True)
    weights = properties[0]
    del properties, own
    gc.collect()
    _, _, _, converged = cg.pagerank(graph, weights)
    assert converged


# ---- Leaks -------------------------------------------------------------------------------


@pytest.fixture
def device_allocations():
    """Count RMM allocations made while the test runs. Restores the previous resource."""
    previous = rmm.mr.get_current_device_resource()
    statistics = rmm.mr.StatisticsResourceAdaptor(previous)
    rmm.mr.set_current_device_resource(statistics)
    yield statistics
    rmm.mr.set_current_device_resource(previous)


@pytest.mark.parametrize("algo", ALGOS, ids=repr)
def test_repeated_use_returns_all_device_memory(device_allocations, algo):
    host = erdos_renyi(3)

    def once():
        ctx = cg.Context()
        algo.run(ctx, host, np.int32, np.float32)

    once()
    gc.collect()
    baseline = device_allocations.allocation_counts
    seen_before = baseline.total_count

    for _ in range(25):
        once()
    gc.collect()
    after = device_allocations.allocation_counts

    assert after.total_count > seen_before, "the statistics adaptor saw no allocations"
    assert (after.current_bytes, after.current_count) == (
        baseline.current_bytes,
        baseline.current_count,
    )


def test_a_failing_call_returns_its_device_memory(device_allocations):
    host = ZOO["path"]
    ctx = cg.Context()
    baseline = device_allocations.allocation_counts
    before = (baseline.current_bytes, baseline.current_count)
    for _ in range(25):
        graph, _ = build_graph(ctx, host, np.int32, None, False)
        with pytest.raises(ValueError):
            cg.prepare_vertices(graph, [10**6])
        del graph
    gc.collect()
    after = device_allocations.allocation_counts
    assert (after.current_bytes, after.current_count) == before
