# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Graph construction: what the graph object reports about the data it was built from.

Rejection of bad input, consumption of COOs, and release order are covered by tests/contract.
"""

import pytest

import numpy as np

from graphs import ZOO, erdos_renyi
from registry import VERTEX_DTYPES, build_graph
from testing_utils import device_array

cp = pytest.importorskip("cupy")
cg = pytest.importorskip("cugraph_python")


@pytest.mark.parametrize("transposed", [False, True], ids=["csr", "csc"])
@pytest.mark.parametrize("vertex_dtype", VERTEX_DTYPES, ids=lambda d: np.dtype(d).name)
@pytest.mark.parametrize("name", list(ZOO) + ["erdos_renyi"])
def test_counts_match_the_edge_list(ctx, name, vertex_dtype, transposed):
    host = erdos_renyi(2) if name == "erdos_renyi" else ZOO[name]
    graph, _ = build_graph(ctx, host, vertex_dtype, None, transposed)
    # Self-loops and parallel edges are kept; vertices are the distinct endpoints.
    assert graph.number_of_edges() == host.num_edges
    assert graph.number_of_vertices() == len(host.vertices)


def test_a_cycle_built_in_native_code_is_consumed_by_the_graph(ctx):
    coo = cg.make_cycle_coo(ctx, size=100_000)
    graph, properties = cg.create_graph(coo)
    assert coo.consumed
    assert len(properties) == 0
    assert graph.number_of_vertices() == graph.number_of_edges() == 100_000


def test_copying_leaves_the_callers_arrays_unchanged(ctx):
    sources, destinations = (
        device_array([0, 1, 2], np.int32),
        device_array([1, 2, 0], np.int32),
    )
    graph, _ = cg.create_graph(cg.copy_from_arrays(ctx, sources, destinations))
    assert graph.number_of_edges() == 3
    assert cp.asnumpy(sources).tolist() == [0, 1, 2]
    assert cp.asnumpy(destinations).tolist() == [1, 2, 0]


def test_a_rejected_create_graph_does_not_consume_the_coo(ctx):
    coo = cg.copy_from_arrays(
        ctx, device_array([0], np.int32), device_array([1], np.int32)
    )
    with pytest.raises(ValueError):
        cg.create_graph(coo, multi_gpu=True)
    assert not coo.consumed

    graph, _ = cg.create_graph(coo, store_transposed=True)
    assert coo.consumed
    assert (graph.number_of_vertices(), graph.number_of_edges()) == (2, 1)
