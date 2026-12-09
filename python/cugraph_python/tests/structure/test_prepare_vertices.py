# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Vertex preparation: accepted input forms. Rejections are in tests/contract."""

import pytest

import numpy as np

from graphs import HostGraph
from registry import build_graph
from testing_utils import device_array, to_host

cp = pytest.importorskip("cupy")
cg = pytest.importorskip("cugraph_python")

CHAIN = HostGraph.from_edges("chain", [(10, 20), (20, 30), (30, 40)])


@pytest.mark.parametrize(
    "make_ids",
    [
        pytest.param(lambda: [10, 20], id="list"),
        pytest.param(lambda: (10, 20), id="tuple"),
        pytest.param(lambda: np.array([10, 20]), id="numpy"),
        pytest.param(lambda: device_array([10, 20], np.int32), id="device_int32"),
        pytest.param(lambda: device_array([10, 20], np.int64), id="device_int64"),
    ],
)
def test_ids_may_be_given_in_any_array_like_form(ctx, make_ids):
    graph, _ = build_graph(ctx, CHAIN, np.int32, None, False)
    vertices, distances, _ = cg.bfs(graph, cg.prepare_vertices(graph, make_ids()))
    reached = dict(zip(to_host(vertices).tolist(), to_host(distances).tolist()))
    assert reached[10] == reached[20] == 0
    assert reached[30] == 1 and reached[40] == 2
