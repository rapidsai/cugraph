# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Objects are bound to the graph that made them.

Prepared vertices and edge properties record the graph, numbering, and element type they came
from. Using one with a different graph must fail with a clear error, never run and return
results in the wrong ID space. Orientation is part of that binding: each algorithm needs the
graph stored in a specific orientation, and the library must not silently reorient it.
"""

import pytest

import numpy as np

from registry import ALGOS, assert_context_healthy, build_graph
from graphs import ZOO

cg = pytest.importorskip("cugraph_python")


@pytest.fixture
def host():
    return ZOO["cycle"].with_weights()


def _graph(
    ctx,
    host,
    vertex_dtype=np.int32,
    weight_dtype=None,
    transposed=False,
    symmetric=False,
):
    if symmetric:
        host = host.symmetrized()
    return build_graph(
        ctx, host, vertex_dtype, weight_dtype, transposed, is_symmetric=symmetric
    )


def test_prepared_vertices_cannot_cross_graphs(ctx, host):
    first, _ = _graph(ctx, host)
    second, _ = _graph(ctx, host)
    starts = cg.prepare_vertices(first, [0])
    with pytest.raises(ValueError):
        cg.bfs(second, starts)
    assert_context_healthy(ctx)


def test_prepared_vertices_cannot_cross_vertex_types(ctx, host):
    narrow, _ = _graph(ctx, host, np.int32)
    wide, _ = _graph(ctx, host, np.int64)
    with pytest.raises(ValueError):
        cg.bfs(narrow, cg.prepare_vertices(wide, [0]))
    assert_context_healthy(ctx)


def test_properties_cannot_cross_graphs(ctx, host):
    graph, _ = _graph(ctx, host, weight_dtype=np.float32, transposed=True)
    _, other = _graph(ctx, host, weight_dtype=np.float32, transposed=True)
    with pytest.raises(ValueError, match="different graph"):
        cg.pagerank(graph, other[0])
    assert_context_healthy(ctx)


def test_properties_cannot_cross_edge_types(ctx, host):
    graph, _ = _graph(ctx, host, np.int32, np.float32, transposed=True)
    _, wide = _graph(ctx, host, np.int64, np.float64, transposed=True)
    with pytest.raises(ValueError, match="does not match"):
        cg.pagerank(graph, wide[0])
    assert_context_healthy(ctx)


def test_leiden_rejects_properties_from_another_graph(ctx, host):
    graph, _ = _graph(ctx, host, weight_dtype=np.float32, symmetric=True)
    _, other = _graph(ctx, host, weight_dtype=np.float32, symmetric=True)
    with pytest.raises(ValueError, match="different graph"):
        cg.leiden(graph, cg.RngState(0), other[0])
    assert_context_healthy(ctx)


def test_leiden_rejects_properties_of_another_edge_type(ctx, host):
    graph, _ = _graph(ctx, host, np.int32, np.float32, symmetric=True)
    _, wide = _graph(ctx, host, np.int64, np.float64, symmetric=True)
    with pytest.raises(ValueError, match="does not match"):
        cg.leiden(graph, cg.RngState(0), wide[0])
    assert_context_healthy(ctx)


@pytest.mark.parametrize("algo", ALGOS, ids=repr)
def test_wrong_orientation_is_rejected_not_silently_reoriented(ctx, host, algo):
    with pytest.raises(ValueError, match="store_transposed"):
        algo.run(ctx, host, np.int32, store_transposed=not algo.store_transposed)
    assert_context_healthy(ctx)
